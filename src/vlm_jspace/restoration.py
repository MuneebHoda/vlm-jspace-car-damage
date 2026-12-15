"""Clean-reference J-Space restoration experiment on the frozen CarDD protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
import tomllib
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor, nn

from .artifacts import (
    ExecutionProvenance,
    LensFitProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    atomic_write_json,
    collect_code_provenance,
    redact_sensitive,
    sha256_file,
    stable_hash,
)
from .checkpoints import PINNED_QWEN_3B
from .data.cardd import EXPECTED_DAMAGE_CLASSES, CardDImage, load_cardd_split
from .jspace import (
    JSpaceError,
    SparseDecomposition,
    actual_additive_norm,
    build_token_dictionary,
    decoded_tokens,
    degrade_image,
    eligible_token_ids,
    match_actual_norm,
    nonnegative_gradient_pursuit,
    seeded_random_matched_delta,
)
from .models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from .models.qwen_vl import (
    PreparedQwenInput,
    QwenArchitecture,
    inference_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)
from .steering import AppliedAddition, _continuation_log_likelihood, _generate
from .steering_demo import parse_canonical_label

RESTORATION_SCHEMA_VERSION = 1
HOOK_LOCATION = "zero-indexed post-decoder-block residual at one pre-generation token"
CONDITIONS = (
    "clean",
    "degraded",
    "no_op",
    "full_delta",
    "jspace",
    "ordinary_logit_lens",
    "remainder",
)


class RestorationError(ValueError):
    """Raised when the frozen restoration protocol cannot be executed faithfully."""


@dataclass(frozen=True)
class RestorationConfig:
    calibration_ids: tuple[int, ...]
    evaluation_ids: tuple[int, ...]
    training_smoke_ids: tuple[int, ...]
    image_min_pixels: int
    image_max_pixels: int
    degradation_factors: tuple[int, ...]
    source_layers: tuple[int, ...]
    sparsities: tuple[int, ...]
    selection_rule: str
    reference_revision: str
    corpus_path: Path
    target_layer: int
    dim_batch: int
    skip_first: int
    max_seq_len: int
    cumulative_checkpoints: tuple[int, ...]
    dictionary_chunk_size: int
    pursuit_chunk_size: int
    random_seeds: tuple[int, ...]
    max_new_tokens: int
    prompt: str
    run_seed: int
    artifact_root: Path

    def public_dict(self) -> dict[str, object]:
        return {
            "restoration_schema_version": RESTORATION_SCHEMA_VERSION,
            "synthetic": False,
            "title": "Recovering car-damage recognition with sparse J-Space interventions",
            "evidence_scope": (
                "exploratory clean-reference restoration with a fitted Qwen Jacobian lens"
            ),
            "model": {
                "id": PINNED_QWEN_3B.model_id,
                "revision": PINNED_QWEN_3B.model_revision,
                "device": "cuda",
                "dtype": "bfloat16",
            },
            "dataset": {
                "calibration_ids": list(self.calibration_ids),
                "evaluation_ids": list(self.evaluation_ids),
                "training_smoke_ids": list(self.training_smoke_ids),
                "test_split_used": False,
                "selection": "lowest single-label IDs per canonical class before model outcomes",
            },
            "preprocessing": {
                "image_min_pixels": self.image_min_pixels,
                "image_max_pixels": self.image_max_pixels,
                "degradation_factors": list(self.degradation_factors),
                "degradation": "BOX downsample then BICUBIC restore to exact original geometry",
            },
            "calibration": {
                "source_layers": list(self.source_layers),
                "sparsities": list(self.sparsities),
                "selection_rule": self.selection_rule,
            },
            "lens": {
                "reference_revision": self.reference_revision,
                "target_layer": self.target_layer,
                "dim_batch": self.dim_batch,
                "skip_first": self.skip_first,
                "max_seq_len": self.max_seq_len,
                "cumulative_checkpoints": list(self.cumulative_checkpoints),
                "dictionary": (
                    "unit rows of (W_U * learned RMSNorm gain) @ J over full eligible vocabulary"
                ),
                "ordinary_control": "same dictionary with J=identity",
                "sparse_solver": "fully-corrective nonnegative gradient pursuit",
            },
            "experiment": {
                "position": "pre_generation",
                "random_seeds": list(self.random_seeds),
                "max_new_tokens": self.max_new_tokens,
                "prompt": self.prompt,
                "cache": False,
                "clean_reference_disclosure": (
                    "the clean image supplies extra information; this is not autonomous robustness"
                ),
            },
            "run": {"seed": self.run_seed},
        }


@dataclass(frozen=True)
class Protocol:
    calibration: tuple[CardDImage, ...]
    evaluation: tuple[CardDImage, ...]
    training_smoke: tuple[CardDImage, ...]
    image_hashes: dict[str, str]
    train_annotation_hash: str
    validation_annotation_hash: str

    def to_dict(self) -> dict[str, object]:
        def rows(images: Sequence[CardDImage]) -> list[dict[str, object]]:
            return [
                {
                    "identity": image.identity,
                    "relative_path": image.relative_path.as_posix(),
                    "label": image.labels[0],
                    "content_sha256": self.image_hashes[image.identity],
                    "width": image.width,
                    "height": image.height,
                }
                for image in images
            ]

        return {
            "schema_version": 1,
            "selection_rule": "lowest single-label image IDs in canonical class order",
            "calibration": rows(self.calibration),
            "evaluation": rows(self.evaluation),
            "training_smoke": rows(self.training_smoke),
            "train_annotation_sha256": self.train_annotation_hash,
            "validation_annotation_sha256": self.validation_annotation_hash,
            "test_split_loaded": False,
            "duplicate_content_hashes": [],
        }


def load_restoration_config(path: str | Path) -> RestorationConfig:
    try:
        with Path(path).open("rb") as file:
            raw = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RestorationError(f"cannot read restoration config: {exc}") from exc
    model = _table(raw, "model")
    dataset = _table(raw, "dataset")
    preprocessing = _table(raw, "preprocessing")
    calibration = _table(raw, "calibration")
    lens = _table(raw, "lens")
    experiment = _table(raw, "experiment")
    run = _table(raw, "run")
    if (model.get("id"), model.get("revision"), model.get("device"), model.get("dtype")) != (
        PINNED_QWEN_3B.model_id,
        PINNED_QWEN_3B.model_revision,
        "cuda",
        "bfloat16",
    ):
        raise RestorationError("restoration requires the pinned Qwen checkpoint on CUDA bfloat16")
    config = RestorationConfig(
        calibration_ids=_ints(dataset, "calibration_ids"),
        evaluation_ids=_ints(dataset, "evaluation_ids"),
        training_smoke_ids=_ints(dataset, "training_smoke_ids"),
        image_min_pixels=_positive(preprocessing, "image_min_pixels"),
        image_max_pixels=_positive(preprocessing, "image_max_pixels"),
        degradation_factors=_ints(preprocessing, "degradation_factors"),
        source_layers=_ints(calibration, "source_layers"),
        sparsities=_ints(calibration, "sparsities"),
        selection_rule=_string(calibration, "selection_rule"),
        reference_revision=_string(lens, "reference_revision"),
        corpus_path=Path(_string(lens, "corpus")),
        target_layer=_nonnegative(lens, "target_layer"),
        dim_batch=_positive(lens, "dim_batch"),
        skip_first=_nonnegative(lens, "skip_first"),
        max_seq_len=_positive(lens, "max_seq_len"),
        cumulative_checkpoints=_ints(lens, "cumulative_checkpoints"),
        dictionary_chunk_size=_positive(lens, "dictionary_chunk_size"),
        pursuit_chunk_size=_positive(lens, "pursuit_chunk_size"),
        random_seeds=_ints(experiment, "random_seeds"),
        max_new_tokens=_positive(experiment, "max_new_tokens"),
        prompt=_string(experiment, "prompt"),
        run_seed=_nonnegative(run, "seed"),
        artifact_root=Path(_string(run, "artifact_root")).expanduser(),
    )
    if (
        len(config.calibration_ids) != 12
        or len(config.evaluation_ids) != 24
        or len(config.training_smoke_ids) != 6
    ):
        raise RestorationError("protocol requires 12 calibration, 24 evaluation, and 6 smoke IDs")
    arrays = (
        config.calibration_ids,
        config.evaluation_ids,
        config.training_smoke_ids,
        config.degradation_factors,
        config.source_layers,
        config.sparsities,
        config.random_seeds,
        config.cumulative_checkpoints,
    )
    if any(
        not values or len(values) != len(set(values)) or any(value < 0 for value in values)
        for values in arrays
    ):
        raise RestorationError(
            "configured integer arrays must be non-empty, unique, and non-negative"
        )
    if set(config.calibration_ids) & set(config.evaluation_ids):
        raise RestorationError("calibration and evaluation IDs must be disjoint")
    if config.image_min_pixels > config.image_max_pixels:
        raise RestorationError("image pixel limits must be ordered")
    if any(value <= 1 for value in config.degradation_factors) or any(
        value <= 0 for value in config.sparsities
    ):
        raise RestorationError(
            "degradation factors must exceed one and sparsities must be positive"
        )
    if len(config.random_seeds) != 3 or config.cumulative_checkpoints != (1, 4, 8, 16, 25):
        raise RestorationError("protocol requires three random seeds and checkpoints 1,4,8,16,25")
    if config.reference_revision != "581d398613e5602a5af361e1c34d3a92ea82ba8e":
        raise RestorationError("J-Lens reference revision is not the audited repository pin")
    return config


def freeze_protocol(cardd_root: str | Path, config: RestorationConfig) -> Protocol:
    """Validate the exact balanced, disjoint, hash-unique development protocol."""
    root = Path(cardd_root)
    train = load_cardd_split(root, "train")
    validation = load_cardd_split(root, "validation")
    train_by_id = {image.image_id: image for image in train.images}
    validation_by_id = {image.image_id: image for image in validation.images}
    try:
        calibration = tuple(validation_by_id[value] for value in config.calibration_ids)
        evaluation = tuple(validation_by_id[value] for value in config.evaluation_ids)
        smoke = tuple(train_by_id[value] for value in config.training_smoke_ids)
    except KeyError as exc:
        raise RestorationError(f"configured image ID is missing: {exc.args[0]}") from exc

    def lowest(images: Sequence[CardDImage], count: int) -> tuple[int, ...]:
        return tuple(
            image.image_id
            for label in EXPECTED_DAMAGE_CLASSES
            for image in sorted(
                (item for item in images if item.labels == (label,)), key=lambda item: item.image_id
            )[:count]
        )

    expected_calibration = tuple(
        image_id
        for label in EXPECTED_DAMAGE_CLASSES
        for image_id in [
            image.image_id
            for image in sorted(
                (item for item in validation.images if item.labels == (label,)),
                key=lambda item: item.image_id,
            )[:2]
        ]
    )
    expected_evaluation = tuple(
        image_id
        for label in EXPECTED_DAMAGE_CLASSES
        for image_id in [
            image.image_id
            for image in sorted(
                (item for item in validation.images if item.labels == (label,)),
                key=lambda item: item.image_id,
            )[2:6]
        ]
    )
    if (
        config.calibration_ids != expected_calibration
        or config.evaluation_ids != expected_evaluation
    ):
        raise RestorationError(
            "validation IDs are not the frozen lowest 2+4 single-label IDs per class"
        )
    if config.training_smoke_ids != lowest(train.images, 1):
        raise RestorationError("training smoke IDs are not the lowest single-label ID per class")
    for name, images, per_class in (
        ("calibration", calibration, 2),
        ("evaluation", evaluation, 4),
        ("training smoke", smoke, 1),
    ):
        if any(len(image.labels) != 1 for image in images):
            raise RestorationError(f"{name} contains a multi-label image")
        counts = Counter(image.labels[0] for image in images)
        if any(counts[label] != per_class for label in EXPECTED_DAMAGE_CLASSES):
            raise RestorationError(f"{name} is not balanced across canonical classes")

    hashes = {
        image.identity: sha256_file(root / image.relative_path)
        for image in (*calibration, *evaluation, *smoke)
    }
    if len(set(hashes.values())) != len(hashes):
        raise RestorationError("selected protocol contains duplicate image content hashes")
    return Protocol(
        calibration,
        evaluation,
        smoke,
        hashes,
        train.annotation_sha256,
        validation.annotation_sha256,
    )


def run_restoration(
    config: RestorationConfig,
    *,
    resume_run: str | None = None,
    command: Sequence[str] = ("python", "-m", "vlm_jspace.restoration", "run"),
) -> str:
    if not torch.cuda.is_available():
        raise RestorationError("the genuine Qwen J-Space experiment requires CUDA")
    cardd_value = os.environ.get("CARDD_ROOT")
    if not cardd_value:
        raise RestorationError("set CARDD_ROOT to the authorized local CarDD copy")
    protocol = freeze_protocol(cardd_value, config)
    protocol_payload = protocol.to_dict()
    public_config = config.public_dict()
    store = RunStore(config.artifact_root)
    records: list[dict[str, object]] = []
    if resume_run is None:
        run_id = f"restoration-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
        now = datetime.now(UTC).isoformat()
        manifest = RunManifest(
            schema_version=1,
            run_id=run_id,
            parent_run_ids=(),
            run_kind="exploratory",
            created_at_utc=now,
            updated_at_utc=now,
            command=tuple(redact_sensitive(part) for part in command),
            config=public_config,
            config_hash=stable_hash(public_config),
            code=collect_code_provenance(Path.cwd()),
            resources=ResourceProvenance(
                model_id=PINNED_QWEN_3B.model_id,
                model_revision=PINNED_QWEN_3B.model_revision,
                tokenizer_revision=PINNED_QWEN_3B.processor_revision,
                processor_revision=PINNED_QWEN_3B.processor_revision,
                lens_id=None,
                lens_hash=None,
                jspace_dictionary_id=None,
                jspace_dictionary_hash=None,
                dataset_manifest_hash=stable_hash(protocol_payload),
                dataset_annotation_hash=stable_hash(
                    [protocol.train_annotation_hash, protocol.validation_annotation_hash]
                ),
            ),
            execution=ExecutionProvenance(
                seed=config.run_seed,
                dtype="bfloat16",
                backend=f"pytorch-{torch.__version__}",
                device="cuda",
                source_layers=config.source_layers,
                target_layer=config.target_layer,
                positions=("pre_generation",),
            ),
            lens_fit=None,
            compatibility_override=None,
            status="running",
            diagnostic=None,
        )
        context = store.track(manifest)
    else:
        run_id = resume_run
        existing = store.load(run_id)
        if existing.config_hash != stable_hash(public_config):
            raise RestorationError("resume config does not match the selected run")
        records = _read_records(config.artifact_root / run_id / "predictions.jsonl")
        context = store.track_existing(run_id)

    started = time.perf_counter()
    selection: dict[str, int] = {}
    device = torch.device("cuda")
    with context as run_dir:
        atomic_write_json(run_dir / "dataset-protocol.json", protocol_payload)
        torch.manual_seed(config.run_seed)
        torch.cuda.manual_seed_all(config.run_seed)
        torch.cuda.reset_peak_memory_stats()
        processor = load_qwen_processor(
            min_pixels=config.image_min_pixels, max_pixels=config.image_max_pixels
        )
        model = load_qwen_model(device=device, dtype=torch.bfloat16)
        architecture = inspect_qwen_architecture(model)
        if config.target_layer != architecture.num_layers - 1 or any(
            layer >= config.target_layer for layer in config.source_layers
        ):
            raise RestorationError("configured source/target layers do not match Qwen architecture")
        tokenizer = cast(Any, processor).tokenizer

        def emit(record: dict[str, object]) -> None:
            records.append(record)
            store.write_jsonl(run_id, "predictions", records)
            _write_metrics(
                store,
                run_id,
                records,
                protocol,
                config,
                selection,
                started,
                execution_status="running",
            )

        _run_full_delta_calibration(
            model,
            processor,
            tokenizer,
            architecture,
            Path(cardd_value),
            protocol,
            config,
            records,
            emit,
            device,
        )
        factor, layer = _select_full_delta(protocol, config, records)
        selection.update({"degradation_factor": factor, "source_layer": layer})
        atomic_write_json(run_dir / "selection.json", selection)

        corpus = _load_corpus(config.corpus_path)
        lens, lens_path, checkpoint_hashes = _fit_lens(
            model, tokenizer, corpus, layer, config, run_dir
        )
        lens_hash = sha256_file(lens_path)
        dictionary_hash = stable_hash(
            {
                "lens_sha256": lens_hash,
                "formula": "unit_rows((W_U * final_rmsnorm_weight) @ J)",
                "eligible_vocabulary": "tokenizer length excluding all_special_ids",
                "source_layer": layer,
                "target_layer": config.target_layer,
            }
        )
        manifest = store.load(run_id)
        store.update_provenance(
            run_id,
            resources=replace(
                manifest.resources,
                lens_id=f"qwen-jlens-layer-{layer}-n{len(corpus)}",
                lens_hash=lens_hash,
                jspace_dictionary_id=f"qwen-full-vocabulary-layer-{layer}",
                jspace_dictionary_hash=dictionary_hash,
            ),
            lens_fit=LensFitProvenance(
                corpus_ids=("project-authored-generic-text-v1",),
                sample_ids=tuple(item["id"] for item in corpus),
                source_reduction="mean valid source positions per prompt, then equal prompt mean",
                target_reduction="sum current-and-future valid target positions",
                checkpoint_hashes=checkpoint_hashes,
            ),
        )

        token_ids = eligible_token_ids(
            int(cast(Any, model).lm_head.weight.shape[0]),
            len(tokenizer),
            set(int(value) for value in tokenizer.all_special_ids),
        )
        jacobian = cast(Any, lens).jacobians[layer]
        _assert_dictionary_orientation(model, architecture, jacobian, token_ids, device)
        j_dictionary = build_token_dictionary(
            cast(Any, model).lm_head.weight,
            cast(Any, architecture.final_norm).weight,
            token_ids,
            jacobian=jacobian,
            device=device,
            chunk_size=config.dictionary_chunk_size,
        )
        ordinary_dictionary = build_token_dictionary(
            cast(Any, model).lm_head.weight,
            cast(Any, architecture.final_norm).weight,
            token_ids,
            jacobian=None,
            device=device,
            chunk_size=config.dictionary_chunk_size,
        )
        _run_k_calibration(
            model,
            processor,
            tokenizer,
            architecture,
            Path(cardd_value),
            protocol,
            config,
            factor,
            layer,
            jacobian,
            token_ids,
            j_dictionary,
            records,
            emit,
            device,
        )
        sparsity = _select_sparsity(protocol, config, records, factor, layer)
        selection["sparsity"] = sparsity
        atomic_write_json(run_dir / "selection.json", selection)

        _run_evaluation(
            model,
            processor,
            tokenizer,
            architecture,
            Path(cardd_value),
            protocol,
            config,
            factor,
            layer,
            sparsity,
            jacobian,
            token_ids,
            j_dictionary,
            ordinary_dictionary,
            records,
            emit,
            device,
        )
        metrics = _write_metrics(
            store,
            run_id,
            records,
            protocol,
            config,
            selection,
            started,
            execution_status="completed",
        )
        _write_figures(run_dir, metrics, records)
    return run_id


def _run_full_delta_calibration(
    model: nn.Module,
    processor: object,
    tokenizer: object,
    architecture: QwenArchitecture,
    root: Path,
    protocol: Protocol,
    config: RestorationConfig,
    records: Sequence[Mapping[str, object]],
    emit: Any,
    device: torch.device,
) -> None:
    for image_record in protocol.calibration:
        for factor in config.degradation_factors:
            try:
                clean, degraded, _clean_score, degraded_score, position = _prepare_pair(
                    model, processor, root, image_record, factor, config
                )
                sources_clean = _capture_sources(
                    model, architecture, clean, config.source_layers, position, device
                )
                sources_degraded = _capture_sources(
                    model, architecture, degraded, config.source_layers, position, device
                )
            except Exception as exc:
                if not _has(
                    records,
                    "calibration_full",
                    image_record.identity,
                    factor,
                    None,
                    None,
                    "degraded",
                    None,
                ):
                    emit(
                        _failed_record(
                            "calibration_full",
                            image_record,
                            protocol,
                            factor,
                            None,
                            None,
                            "degraded",
                            None,
                            exc,
                        )
                    )
                for layer in config.source_layers:
                    if not _has(
                        records,
                        "calibration_full",
                        image_record.identity,
                        factor,
                        layer,
                        None,
                        "full_delta",
                        None,
                    ):
                        emit(
                            _failed_record(
                                "calibration_full",
                                image_record,
                                protocol,
                                factor,
                                layer,
                                None,
                                "full_delta",
                                None,
                                exc,
                            )
                        )
                continue
            if not _has(
                records,
                "calibration_full",
                image_record.identity,
                factor,
                None,
                None,
                "degraded",
                None,
            ):
                emit(
                    _evaluate_condition(
                        model,
                        tokenizer,
                        architecture,
                        degraded,
                        degraded_score,
                        image_record,
                        protocol,
                        config,
                        stage="calibration_full",
                        condition="degraded",
                        factor=factor,
                        layer=None,
                        sparsity=None,
                        position=position,
                        delta=None,
                        random_seed=None,
                        device=device,
                    )
                )
            for layer in config.source_layers:
                if _has(
                    records,
                    "calibration_full",
                    image_record.identity,
                    factor,
                    layer,
                    None,
                    "full_delta",
                    None,
                ):
                    continue
                delta = sources_clean[layer] - sources_degraded[layer]
                emit(
                    _evaluate_condition(
                        model,
                        tokenizer,
                        architecture,
                        degraded,
                        degraded_score,
                        image_record,
                        protocol,
                        config,
                        stage="calibration_full",
                        condition="full_delta",
                        factor=factor,
                        layer=layer,
                        sparsity=None,
                        position=position,
                        delta=delta,
                        random_seed=None,
                        device=device,
                    )
                )


def _run_k_calibration(
    model: nn.Module,
    processor: object,
    tokenizer: object,
    architecture: QwenArchitecture,
    root: Path,
    protocol: Protocol,
    config: RestorationConfig,
    factor: int,
    layer: int,
    jacobian: Tensor,
    token_ids: Tensor,
    dictionary: Tensor,
    records: Sequence[Mapping[str, object]],
    emit: Any,
    device: torch.device,
) -> None:
    for image_record in protocol.calibration:
        try:
            clean, degraded, _clean_score, degraded_score, position = _prepare_pair(
                model, processor, root, image_record, factor, config
            )
            clean_source = _capture_sources(model, architecture, clean, (layer,), position, device)[
                layer
            ]
            degraded_source = _capture_sources(
                model, architecture, degraded, (layer,), position, device
            )[layer]
            full_delta = clean_source - degraded_source
        except Exception as exc:
            for sparsity in config.sparsities:
                if not _has(
                    records,
                    "calibration_k",
                    image_record.identity,
                    factor,
                    layer,
                    sparsity,
                    "jspace",
                    None,
                ):
                    emit(
                        _failed_record(
                            "calibration_k",
                            image_record,
                            protocol,
                            factor,
                            layer,
                            sparsity,
                            "jspace",
                            None,
                            exc,
                        )
                    )
            continue
        for sparsity in config.sparsities:
            if _has(
                records,
                "calibration_k",
                image_record.identity,
                factor,
                layer,
                sparsity,
                "jspace",
                None,
            ):
                continue
            try:
                decomposition = nonnegative_gradient_pursuit(
                    full_delta,
                    dictionary,
                    token_ids,
                    k=sparsity,
                    scan_chunk_size=config.pursuit_chunk_size,
                )
                metadata = _decomposition_metadata(
                    decomposition, tokenizer, jacobian, model, architecture, device
                )
                record = _evaluate_condition(
                    model,
                    tokenizer,
                    architecture,
                    degraded,
                    degraded_score,
                    image_record,
                    protocol,
                    config,
                    stage="calibration_k",
                    condition="jspace",
                    factor=factor,
                    layer=layer,
                    sparsity=sparsity,
                    position=position,
                    delta=decomposition.component.reshape(1, -1),
                    random_seed=None,
                    device=device,
                )
                record.update(metadata)
                emit(record)
            except Exception as exc:
                emit(
                    _failed_record(
                        "calibration_k",
                        image_record,
                        protocol,
                        factor,
                        layer,
                        sparsity,
                        "jspace",
                        None,
                        exc,
                    )
                )


def _run_evaluation(
    model: nn.Module,
    processor: object,
    tokenizer: object,
    architecture: QwenArchitecture,
    root: Path,
    protocol: Protocol,
    config: RestorationConfig,
    factor: int,
    layer: int,
    sparsity: int,
    jacobian: Tensor,
    token_ids: Tensor,
    j_dictionary: Tensor,
    ordinary_dictionary: Tensor,
    records: Sequence[Mapping[str, object]],
    emit: Any,
    device: torch.device,
) -> None:
    for image_record in protocol.evaluation:
        try:
            clean, degraded, clean_score, degraded_score, position = _prepare_pair(
                model, processor, root, image_record, factor, config
            )
            clean_source = _capture_sources(model, architecture, clean, (layer,), position, device)[
                layer
            ]
            degraded_source = _capture_sources(
                model, architecture, degraded, (layer,), position, device
            )[layer]
            full_delta = clean_source - degraded_source
        except Exception as exc:
            for condition in CONDITIONS:
                if not _has(
                    records,
                    "evaluation",
                    image_record.identity,
                    factor,
                    layer,
                    sparsity,
                    condition,
                    None,
                ):
                    emit(
                        _failed_record(
                            "evaluation",
                            image_record,
                            protocol,
                            factor,
                            layer,
                            sparsity,
                            condition,
                            None,
                            exc,
                        )
                    )
            for seed in config.random_seeds:
                if not _has(
                    records,
                    "evaluation",
                    image_record.identity,
                    factor,
                    layer,
                    sparsity,
                    "random",
                    seed,
                ):
                    emit(
                        _failed_record(
                            "evaluation",
                            image_record,
                            protocol,
                            factor,
                            layer,
                            sparsity,
                            "random",
                            seed,
                            exc,
                        )
                    )
            continue

        basics = (
            ("clean", clean, clean_score, None),
            ("degraded", degraded, degraded_score, None),
            ("no_op", degraded, degraded_score, torch.zeros_like(full_delta)),
            ("full_delta", degraded, degraded_score, full_delta),
        )
        evaluated: dict[str, dict[str, object]] = {}
        for condition, prepared, scoring, delta in basics:
            if _has(
                records,
                "evaluation",
                image_record.identity,
                factor,
                layer,
                sparsity,
                condition,
                None,
            ):
                continue
            record = _evaluate_condition(
                model,
                tokenizer,
                architecture,
                prepared,
                scoring,
                image_record,
                protocol,
                config,
                stage="evaluation",
                condition=condition,
                factor=factor,
                layer=layer,
                sparsity=sparsity,
                position=position,
                delta=delta,
                random_seed=None,
                device=device,
            )
            if condition == "no_op":
                degraded_record = evaluated.get("degraded") or _find_record(
                    records,
                    "evaluation",
                    image_record.identity,
                    factor,
                    layer,
                    sparsity,
                    "degraded",
                    None,
                )
                if degraded_record and not _noop_equal(degraded_record, record):
                    record["status"] = "failed"
                    record["error"] = (
                        "RestorationError: no-op did not exactly reproduce degraded baseline"
                    )
            emit(record)
            evaluated[condition] = record

        try:
            j_decomposition = nonnegative_gradient_pursuit(
                full_delta,
                j_dictionary,
                token_ids,
                k=sparsity,
                scan_chunk_size=config.pursuit_chunk_size,
            )
            j_delta = j_decomposition.component.reshape(1, -1).to(degraded_source.dtype)
            j_actual_norm = actual_additive_norm(degraded_source, j_delta)
            if j_actual_norm <= 0:
                raise JSpaceError("J-Space patch rounded to zero at model dtype")
            j_metadata = _decomposition_metadata(
                j_decomposition, tokenizer, jacobian, model, architecture, device
            )
        except Exception as exc:
            for condition in ("jspace", "ordinary_logit_lens", "remainder"):
                if not _has(
                    records,
                    "evaluation",
                    image_record.identity,
                    factor,
                    layer,
                    sparsity,
                    condition,
                    None,
                ):
                    emit(
                        _failed_record(
                            "evaluation",
                            image_record,
                            protocol,
                            factor,
                            layer,
                            sparsity,
                            condition,
                            None,
                            exc,
                        )
                    )
            for seed in config.random_seeds:
                if not _has(
                    records,
                    "evaluation",
                    image_record.identity,
                    factor,
                    layer,
                    sparsity,
                    "random",
                    seed,
                ):
                    emit(
                        _failed_record(
                            "evaluation",
                            image_record,
                            protocol,
                            factor,
                            layer,
                            sparsity,
                            "random",
                            seed,
                            exc,
                        )
                    )
            continue

        if not _has(
            records, "evaluation", image_record.identity, factor, layer, sparsity, "jspace", None
        ):
            record = _evaluate_condition(
                model,
                tokenizer,
                architecture,
                degraded,
                degraded_score,
                image_record,
                protocol,
                config,
                stage="evaluation",
                condition="jspace",
                factor=factor,
                layer=layer,
                sparsity=sparsity,
                position=position,
                delta=j_delta,
                random_seed=None,
                device=device,
            )
            record.update(j_metadata)
            emit(record)
        try:
            ordinary = nonnegative_gradient_pursuit(
                full_delta,
                ordinary_dictionary,
                token_ids,
                k=sparsity,
                scan_chunk_size=config.pursuit_chunk_size,
            )
            ordinary_delta, ordinary_norm = match_actual_norm(
                degraded_source, ordinary.component, j_actual_norm
            )
            ordinary_meta = {
                "ordinary_token_ids": list(ordinary.token_ids),
                "ordinary_decoded_tokens": list(decoded_tokens(tokenizer, ordinary.token_ids)),
                "ordinary_coefficients": list(ordinary.coefficients),
                "ordinary_relative_error": ordinary.relative_error,
                "matched_target_actual_l2": j_actual_norm,
                "precomputed_actual_l2": ordinary_norm,
            }
            if not _has(
                records,
                "evaluation",
                image_record.identity,
                factor,
                layer,
                sparsity,
                "ordinary_logit_lens",
                None,
            ):
                record = _evaluate_condition(
                    model,
                    tokenizer,
                    architecture,
                    degraded,
                    degraded_score,
                    image_record,
                    protocol,
                    config,
                    stage="evaluation",
                    condition="ordinary_logit_lens",
                    factor=factor,
                    layer=layer,
                    sparsity=sparsity,
                    position=position,
                    delta=ordinary_delta,
                    random_seed=None,
                    device=device,
                )
                record.update(ordinary_meta)
                emit(record)
        except Exception as exc:
            if not _has(
                records,
                "evaluation",
                image_record.identity,
                factor,
                layer,
                sparsity,
                "ordinary_logit_lens",
                None,
            ):
                emit(
                    _failed_record(
                        "evaluation",
                        image_record,
                        protocol,
                        factor,
                        layer,
                        sparsity,
                        "ordinary_logit_lens",
                        None,
                        exc,
                    )
                )

        try:
            remainder_delta, remainder_norm = match_actual_norm(
                degraded_source, j_decomposition.remainder, j_actual_norm
            )
            if not _has(
                records,
                "evaluation",
                image_record.identity,
                factor,
                layer,
                sparsity,
                "remainder",
                None,
            ):
                record = _evaluate_condition(
                    model,
                    tokenizer,
                    architecture,
                    degraded,
                    degraded_score,
                    image_record,
                    protocol,
                    config,
                    stage="evaluation",
                    condition="remainder",
                    factor=factor,
                    layer=layer,
                    sparsity=sparsity,
                    position=position,
                    delta=remainder_delta,
                    random_seed=None,
                    device=device,
                )
                record.update(
                    {
                        "matched_target_actual_l2": j_actual_norm,
                        "precomputed_actual_l2": remainder_norm,
                    }
                )
                emit(record)
        except Exception as exc:
            if not _has(
                records,
                "evaluation",
                image_record.identity,
                factor,
                layer,
                sparsity,
                "remainder",
                None,
            ):
                emit(
                    _failed_record(
                        "evaluation",
                        image_record,
                        protocol,
                        factor,
                        layer,
                        sparsity,
                        "remainder",
                        None,
                        exc,
                    )
                )

        for seed in config.random_seeds:
            if _has(
                records,
                "evaluation",
                image_record.identity,
                factor,
                layer,
                sparsity,
                "random",
                seed,
            ):
                continue
            try:
                random_delta, random_norm = seeded_random_matched_delta(
                    degraded_source, j_actual_norm, seed
                )
                record = _evaluate_condition(
                    model,
                    tokenizer,
                    architecture,
                    degraded,
                    degraded_score,
                    image_record,
                    protocol,
                    config,
                    stage="evaluation",
                    condition="random",
                    factor=factor,
                    layer=layer,
                    sparsity=sparsity,
                    position=position,
                    delta=random_delta,
                    random_seed=seed,
                    device=device,
                )
                record.update(
                    {
                        "matched_target_actual_l2": j_actual_norm,
                        "precomputed_actual_l2": random_norm,
                    }
                )
                emit(record)
            except Exception as exc:
                emit(
                    _failed_record(
                        "evaluation",
                        image_record,
                        protocol,
                        factor,
                        layer,
                        sparsity,
                        "random",
                        seed,
                        exc,
                    )
                )


def _prepare_pair(
    model: nn.Module,
    processor: object,
    root: Path,
    image_record: CardDImage,
    factor: int,
    config: RestorationConfig,
) -> tuple[PreparedQwenInput, PreparedQwenInput, PreparedQwenInput, PreparedQwenInput, int]:
    with Image.open(root / image_record.relative_path) as opened:
        clean_image = opened.convert("RGB")
    degraded_image = degrade_image(clean_image, factor)
    label = image_record.labels[0]
    model_config = cast(Any, model).config
    clean = prepare_qwen_input(processor, model_config, config.prompt, image=clean_image)
    degraded = prepare_qwen_input(processor, model_config, config.prompt, image=degraded_image)
    clean_score = prepare_qwen_input(
        processor, model_config, config.prompt, image=clean_image, teacher_response=label
    )
    degraded_score = prepare_qwen_input(
        processor, model_config, config.prompt, image=degraded_image, teacher_response=label
    )
    _assert_geometry(clean, degraded)
    position = int(clean.positions.pre_generation.item())
    if position != int(degraded.positions.pre_generation.item()):
        raise RestorationError("clean and degraded pre-generation positions differ")
    if position != int(clean_score.positions.pre_generation.item()) or position != int(
        degraded_score.positions.pre_generation.item()
    ):
        raise RestorationError("teacher forcing changed the fixed intervention position")
    return clean, degraded, clean_score, degraded_score, position


def _assert_geometry(clean: PreparedQwenInput, degraded: PreparedQwenInput) -> None:
    for name in ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw"):
        left, right = clean.model_inputs.get(name), degraded.model_inputs.get(name)
        if (
            not isinstance(left, Tensor)
            or not isinstance(right, Tensor)
            or not torch.equal(left, right)
        ):
            raise RestorationError(f"clean/degraded processor geometry differs in {name}")
    clean_pixels = clean.model_inputs.get("pixel_values")
    degraded_pixels = degraded.model_inputs.get("pixel_values")
    if not isinstance(clean_pixels, Tensor) or not isinstance(degraded_pixels, Tensor):
        raise RestorationError("processor omitted image pixels")
    if clean_pixels.shape != degraded_pixels.shape or torch.equal(clean_pixels, degraded_pixels):
        raise RestorationError("degradation must change pixels without changing tensor geometry")


def _capture_sources(
    model: nn.Module,
    architecture: QwenArchitecture,
    prepared: PreparedQwenInput,
    layers: Sequence[int],
    position: int,
    device: torch.device,
) -> dict[int, Tensor]:
    mask = torch.zeros_like(prepared.model_inputs["attention_mask"], dtype=torch.bool)
    mask[0, position] = True
    specs = [ResidualHookSpec(f"layer-{layer}", layer, mask) for layer in layers]
    with scoped_decoder_residual_hooks(architecture.decoder_blocks, specs) as trace:
        inference_logits(model, prepared, device=device)
    return {layer: trace.activations[f"layer-{layer}"] for layer in layers}


def _evaluate_condition(
    model: nn.Module,
    tokenizer: object,
    architecture: QwenArchitecture,
    prepared: PreparedQwenInput,
    scoring: PreparedQwenInput,
    image_record: CardDImage,
    protocol: Protocol,
    config: RestorationConfig,
    *,
    stage: str,
    condition: str,
    factor: int,
    layer: int | None,
    sparsity: int | None,
    position: int,
    delta: Tensor | None,
    random_seed: int | None,
    device: torch.device,
) -> dict[str, object]:
    started = time.perf_counter()
    tracker = AppliedAddition(position, delta, []) if delta is not None else None
    try:
        context = (
            scoped_decoder_residual_hooks(
                architecture.decoder_blocks,
                [
                    ResidualHookSpec(
                        condition,
                        cast(int, layer),
                        replacement=tracker,
                        capture=False,
                    )
                ],
            )
            if tracker is not None
            else nullcontext()
        )
        with context:
            generated, generation_seconds = _generate(
                model, prepared, config.max_new_tokens, device
            )
            log_likelihood, score_seconds, token_count = _continuation_log_likelihood(
                model, scoring, device
            )
        raw = str(cast(Any, tokenizer).decode(generated, skip_special_tokens=True)).strip()
        parsed = parse_canonical_label(raw)
        norms = tracker.actual_norms if tracker is not None else [0.0]
        if tracker is not None and not norms:
            raise RestorationError("intervention hook was never applied")
        return {
            **_record_base(
                stage, image_record, protocol, factor, layer, sparsity, condition, random_seed
            ),
            "status": "completed",
            "generated_token_ids": generated,
            "raw_response": raw,
            "parsed_label": parsed,
            "output_valid": parsed is not None,
            "correct": parsed == image_record.labels[0],
            "ground_truth_log_likelihood": log_likelihood,
            "ground_truth_token_count": token_count,
            "actual_delta_l2": norms[0],
            "actual_delta_l2_min": min(norms),
            "actual_delta_l2_max": max(norms),
            "intervention_applications": len(norms),
            "generation_seconds": generation_seconds,
            "score_seconds": score_seconds,
            "total_seconds": time.perf_counter() - started,
            "error": None,
        }
    except Exception as exc:
        return _failed_record(
            stage, image_record, protocol, factor, layer, sparsity, condition, random_seed, exc
        )


def _failed_record(
    stage: str,
    image_record: CardDImage,
    protocol: Protocol,
    factor: int,
    layer: int | None,
    sparsity: int | None,
    condition: str,
    random_seed: int | None,
    exc: Exception,
) -> dict[str, object]:
    return {
        **_record_base(
            stage, image_record, protocol, factor, layer, sparsity, condition, random_seed
        ),
        "status": "failed",
        "generated_token_ids": [],
        "raw_response": None,
        "parsed_label": None,
        "output_valid": False,
        "correct": False,
        "ground_truth_log_likelihood": None,
        "ground_truth_token_count": None,
        "actual_delta_l2": None,
        "actual_delta_l2_min": None,
        "actual_delta_l2_max": None,
        "intervention_applications": 0,
        "generation_seconds": None,
        "score_seconds": None,
        "total_seconds": None,
        "error": redact_sensitive(f"{type(exc).__name__}: {exc}"),
    }


def _record_base(
    stage: str,
    image_record: CardDImage,
    protocol: Protocol,
    factor: int,
    layer: int | None,
    sparsity: int | None,
    condition: str,
    random_seed: int | None,
) -> dict[str, object]:
    return {
        "schema_version": RESTORATION_SCHEMA_VERSION,
        "stage": stage,
        "image_identity": image_record.identity,
        "image_relative_path": image_record.relative_path.as_posix(),
        "image_sha256": protocol.image_hashes[image_record.identity],
        "ground_truth_label": image_record.labels[0],
        "condition": condition,
        "degradation_factor": factor,
        "layer": layer,
        "sparsity": sparsity,
        "random_seed": random_seed,
        "position": "pre_generation",
        "hook_location": HOOK_LOCATION,
    }


def _select_full_delta(
    protocol: Protocol, config: RestorationConfig, records: Sequence[Mapping[str, object]]
) -> tuple[int, int]:
    candidates = []
    for factor in config.degradation_factors:
        degraded = {
            image.identity: _find_record(
                records, "calibration_full", image.identity, factor, None, None, "degraded", None
            )
            for image in protocol.calibration
        }
        for layer in config.source_layers:
            full = {
                image.identity: _find_record(
                    records,
                    "calibration_full",
                    image.identity,
                    factor,
                    layer,
                    None,
                    "full_delta",
                    None,
                )
                for image in protocol.calibration
            }
            corrected, broken, correct = _paired_counts(protocol.calibration, degraded, full)
            candidates.append((corrected - broken, correct, -factor, -layer, factor, layer))
    if not candidates:
        raise RestorationError("full-delta calibration produced no candidates")
    winner = max(candidates)
    return winner[-2], winner[-1]


def _select_sparsity(
    protocol: Protocol,
    config: RestorationConfig,
    records: Sequence[Mapping[str, object]],
    factor: int,
    layer: int,
) -> int:
    degraded = {
        image.identity: _find_record(
            records, "calibration_full", image.identity, factor, None, None, "degraded", None
        )
        for image in protocol.calibration
    }
    candidates = []
    for sparsity in config.sparsities:
        repaired = {
            image.identity: _find_record(
                records, "calibration_k", image.identity, factor, layer, sparsity, "jspace", None
            )
            for image in protocol.calibration
        }
        corrected, broken, correct = _paired_counts(protocol.calibration, degraded, repaired)
        candidates.append((corrected - broken, correct, -sparsity, sparsity))
    return max(candidates)[-1]


def summarize_evaluation(
    records: Sequence[Mapping[str, object]],
    evaluation: Sequence[CardDImage],
    random_seeds: Sequence[int],
) -> dict[str, object]:
    rows = [record for record in records if record.get("stage") == "evaluation"]
    by_key = {
        (
            str(record.get("image_identity")),
            str(record.get("condition")),
            record.get("random_seed"),
        ): record
        for record in rows
    }
    degraded = {
        image.identity: by_key.get((image.identity, "degraded", None)) for image in evaluation
    }
    clean = {image.identity: by_key.get((image.identity, "clean", None)) for image in evaluation}
    recovery_ids = {
        image.identity
        for image in evaluation
        if _correct(clean[image.identity]) and not _correct(degraded[image.identity])
    }

    def metric(condition: str, seed: int | None = None) -> dict[str, object]:
        selected = {
            image.identity: by_key.get((image.identity, condition, seed)) for image in evaluation
        }
        correct = sum(_correct(selected[image.identity]) for image in evaluation)
        degraded_correct = sum(_correct(degraded[image.identity]) for image in evaluation)
        corrected, broken, _ = _paired_counts(evaluation, degraded, selected)
        selected_rows = tuple(selected.values())
        failed = sum(
            record.get("status") == "failed" for record in selected_rows if record is not None
        )
        invalid = sum(
            record.get("status") == "completed" and record.get("output_valid") is not True
            for record in selected_rows
            if record is not None
        )
        missing = sum(selected[image.identity] is None for image in evaluation)
        likelihood_deltas = []
        for image in evaluation:
            value = selected[image.identity]
            base = degraded[image.identity]
            current_ll = value.get("ground_truth_log_likelihood") if value else None
            base_ll = base.get("ground_truth_log_likelihood") if base else None
            if isinstance(current_ll, (int, float)) and isinstance(base_ll, (int, float)):
                likelihood_deltas.append(float(current_ll) - float(base_ll))
        per_class = {}
        for label in EXPECTED_DAMAGE_CLASSES:
            members = [image for image in evaluation if image.labels == (label,)]
            per_class[label] = {
                "correct": sum(_correct(selected[image.identity]) for image in members),
                "denominator": len(members),
            }
        return {
            "correct": correct,
            "denominator": len(evaluation),
            "accuracy": correct / len(evaluation),
            "accuracy_percentage_points_vs_degraded": 100
            * (correct - degraded_correct)
            / len(evaluation),
            "corrected": corrected,
            "broken": broken,
            "net": corrected - broken,
            "invalid": invalid,
            "failed": failed,
            "missing": missing,
            "per_class": per_class,
            "recovery_subset": {
                "recovered": sum(_correct(selected[identity]) for identity in recovery_ids),
                "denominator": len(recovery_ids),
            },
            "mean_ground_truth_log_likelihood_delta_vs_degraded": (
                sum(likelihood_deltas) / len(likelihood_deltas) if likelihood_deltas else None
            ),
            "log_likelihood_pairs": len(likelihood_deltas),
        }

    conditions = {condition: metric(condition) for condition in CONDITIONS}
    random_by_seed = {str(seed): metric("random", seed) for seed in random_seeds}
    random_metrics = tuple(random_by_seed.values())
    conditions["random_mean"] = {
        "accuracy": sum(_number(item, "accuracy") for item in random_metrics) / len(random_metrics),
        "accuracy_percentage_points_vs_degraded": sum(
            _number(item, "accuracy_percentage_points_vs_degraded") for item in random_metrics
        )
        / len(random_metrics),
        "corrected": sum(_number(item, "corrected") for item in random_metrics)
        / len(random_metrics),
        "broken": sum(_number(item, "broken") for item in random_metrics) / len(random_metrics),
        "net": sum(_number(item, "net") for item in random_metrics) / len(random_metrics),
        "note": "mean across seeds; the three repetitions are not independent images",
    }
    return {
        "image_count": len(evaluation),
        "planned_record_count": len(evaluation) * (len(CONDITIONS) + len(random_seeds)),
        "observed_record_count": len(rows),
        "conditions": conditions,
        "random_by_seed": random_by_seed,
        "recovery_subset_size": len(recovery_ids),
    }


def _write_metrics(
    store: RunStore,
    run_id: str,
    records: Sequence[Mapping[str, object]],
    protocol: Protocol,
    config: RestorationConfig,
    selection: Mapping[str, int],
    started: float,
    *,
    execution_status: str,
) -> dict[str, object]:
    metrics = {
        "execution_status": execution_status,
        "selection": dict(selection),
        "evaluation": summarize_evaluation(records, protocol.evaluation, config.random_seeds),
        "stage_record_counts": dict(
            sorted(Counter(str(row.get("stage")) for row in records).items())
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_process_rss_bytes": _peak_rss(),
        "cuda_device_name": torch.cuda.get_device_name(),
        "cuda_peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    store.write_metrics(run_id, metrics)
    return metrics


def _fit_lens(
    model: nn.Module,
    tokenizer: object,
    corpus: Sequence[dict[str, str]],
    source_layer: int,
    config: RestorationConfig,
    run_dir: Path,
) -> tuple[object, Path, tuple[str, ...]]:
    import jlens  # type: ignore[import-untyped]

    lens_dir = run_dir / "lens"
    lens_dir.mkdir(exist_ok=True)
    contract = {
        "reference_revision": config.reference_revision,
        "model_id": PINNED_QWEN_3B.model_id,
        "model_revision": PINNED_QWEN_3B.model_revision,
        "source_layers": [source_layer],
        "target_layer": config.target_layer,
        "dim_batch": config.dim_batch,
        "skip_first": config.skip_first,
        "max_seq_len": config.max_seq_len,
        "samples": [
            {"id": item["id"], "sha256": hashlib.sha256(item["text"].encode()).hexdigest()}
            for item in corpus
        ],
    }
    contract_path = lens_dir / "fit-contract.json"
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            raise RestorationError("existing lens checkpoint contract does not match this run")
    else:
        atomic_write_json(contract_path, contract)
    wrapped = jlens.from_hf(model, tokenizer, force_bos=False)
    current = None
    current_count = 0
    timings: list[dict[str, object]] = []
    for count in config.cumulative_checkpoints:
        cumulative_path = lens_dir / f"lens-n{count}.pt"
        if cumulative_path.exists():
            current = jlens.JacobianLens.load(str(cumulative_path))
            current_count = count
            continue
        shard_start = current_count
        shard_checkpoint = lens_dir / f"fit-{shard_start + 1}-{count}.checkpoint.pt"
        fit_started = time.perf_counter()
        shard = jlens.fit(
            wrapped,
            [item["text"] for item in corpus[shard_start:count]],
            source_layers=[source_layer],
            target_layer=config.target_layer,
            dim_batch=config.dim_batch,
            max_seq_len=config.max_seq_len,
            skip_first=config.skip_first,
            checkpoint_path=str(shard_checkpoint),
            checkpoint_every=1,
            resume=True,
        )
        current = shard if current is None else jlens.JacobianLens.merge([current, shard])
        current.save(str(cumulative_path))
        timings.append(
            {
                "cumulative_prompts": count,
                "added_prompts": count - shard_start,
                "seconds": time.perf_counter() - fit_started,
                "sha256": sha256_file(cumulative_path),
            }
        )
        atomic_write_json(lens_dir / "fit-progress.json", {"checkpoints": timings})
        current_count = count
    if current is None or current_count != len(corpus):
        raise RestorationError("lens fit did not reach the full corpus")
    final_path = lens_dir / f"lens-n{len(corpus)}.pt"
    hashes = tuple(
        sha256_file(lens_dir / f"lens-n{count}.pt") for count in config.cumulative_checkpoints
    )
    return current, final_path, hashes


def _load_corpus(path: Path) -> tuple[dict[str, str], ...]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RestorationError(f"cannot read J-Lens corpus: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("origin") != "project-authored"
        or payload.get("license") != "Apache-2.0"
    ):
        raise RestorationError("J-Lens corpus must be project-authored Apache-2.0 text")
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != 25:
        raise RestorationError("J-Lens corpus must contain exactly 25 samples")
    result = []
    for item in samples:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("text"), str)
        ):
            raise RestorationError("J-Lens corpus samples require string id and text")
        result.append({"id": item["id"], "text": item["text"]})
    if len({item["id"] for item in result}) != len(result):
        raise RestorationError("J-Lens corpus sample IDs must be unique")
    return tuple(result)


def _assert_dictionary_orientation(
    model: nn.Module,
    architecture: QwenArchitecture,
    jacobian: Tensor,
    token_ids: Tensor,
    device: torch.device,
) -> None:
    probe = torch.linspace(-1, 1, architecture.hidden_size, device=device)
    selected = token_ids[:8].to(device)
    weight = cast(Any, model).lm_head.weight.index_select(0, selected).float()
    gain = cast(Any, architecture.final_norm).weight.float()
    matrix = jacobian.to(device)
    via_rows = ((weight * gain) @ matrix) @ probe
    via_endpoint = (weight * gain) @ (matrix @ probe)
    torch.testing.assert_close(via_rows, via_endpoint, rtol=1e-5, atol=1e-4)


def _decomposition_metadata(
    decomposition: SparseDecomposition,
    tokenizer: object,
    jacobian: Tensor,
    model: nn.Module,
    architecture: QwenArchitecture,
    device: torch.device,
) -> dict[str, object]:
    transported = decomposition.component.to(device) @ jacobian.to(device).T
    with torch.no_grad():
        normalized = architecture.final_norm(transported.to(cast(Any, model).lm_head.weight.dtype))
        logits = cast(Any, model).lm_head(normalized).float().reshape(-1)
        values, ids = logits.topk(5)
    top_ids = tuple(int(value) for value in ids.cpu().tolist())
    return {
        "jspace_token_ids": list(decomposition.token_ids),
        "jspace_decoded_tokens": list(decoded_tokens(tokenizer, decomposition.token_ids)),
        "jspace_coefficients": list(decomposition.coefficients),
        "jspace_support_size": len(decomposition.token_ids),
        "jspace_reconstruction_error_l2": decomposition.reconstruction_error_l2,
        "jspace_relative_error": decomposition.relative_error,
        "decomposition_remainder_note": (
            "difference delta - delta_J; not claimed globally orthogonal"
        ),
        "exact_nonlinear_readout": {
            "token_ids": list(top_ids),
            "decoded_tokens": list(decoded_tokens(tokenizer, top_ids)),
            "logits": [float(value) for value in values.cpu().tolist()],
            "note": "Qwen learned RMSNorm plus LM head; separate from sparse coefficients",
        },
    }


def _write_figures(
    run_dir: Path,
    metrics: Mapping[str, object],
    records: Sequence[Mapping[str, object]],
) -> None:
    evaluation = cast(Mapping[str, object], metrics["evaluation"])
    conditions = cast(Mapping[str, Mapping[str, object]], evaluation["conditions"])
    order = (
        "clean",
        "degraded",
        "no_op",
        "full_delta",
        "jspace",
        "ordinary_logit_lens",
        "remainder",
        "random_mean",
    )
    image = Image.new("RGB", (1600, 900), "#f7f4ed")
    draw = ImageDraw.Draw(image)
    title_font = _font(44)
    body_font = _font(24)
    small_font = _font(19)
    draw.text(
        (70, 45), "Sparse J-Space clean-reference restoration", fill="#17252a", font=title_font
    )
    draw.text(
        (70, 108),
        "Held-out evaluation accuracy and paired transitions",
        fill="#52666d",
        font=body_font,
    )
    max_width = 720
    for index, condition in enumerate(order):
        y = 180 + index * 72
        value = _number(conditions[condition], "accuracy")
        draw.text((70, y), condition.replace("_", " "), fill="#17252a", font=small_font)
        draw.rounded_rectangle((340, y, 340 + max_width, y + 34), 8, fill="#d9e0dc")
        color = "#1f7a6d" if condition == "jspace" else "#577590"
        draw.rounded_rectangle((340, y, 340 + max_width * value, y + 34), 8, fill=color)
        draw.text((1080, y), f"{100 * value:5.1f}%", fill="#17252a", font=small_font)
        if condition not in {"clean", "degraded", "random_mean"}:
            draw.text(
                (1220, y),
                f"+{conditions[condition]['corrected']} / -{conditions[condition]['broken']}",
                fill="#52666d",
                font=small_font,
            )
    draw.text(
        (70, 790),
        (
            "Accuracy denominators include invalid, failed, and missing conditions. "
            "Random is a mean across three fixed seeds."
        ),
        fill="#52666d",
        font=small_font,
    )
    image.save(run_dir / "accuracy-and-transitions.png")

    totals: dict[str, float] = {}
    counts: Counter[str] = Counter()
    for record in records:
        if record.get("stage") != "evaluation" or record.get("condition") != "jspace":
            continue
        tokens = record.get("jspace_decoded_tokens")
        coefficients = record.get("jspace_coefficients")
        if not isinstance(tokens, list) or not isinstance(coefficients, list):
            continue
        for token, coefficient in zip(tokens, coefficients, strict=True):
            if isinstance(token, str) and isinstance(coefficient, (int, float)):
                label = repr(token)
                totals[label] = totals.get(label, 0.0) + float(coefficient)
                counts[label] += 1
    ranked = sorted(totals, key=lambda token: totals[token] / counts[token], reverse=True)[:12]
    coefficient_image = Image.new("RGB", (1600, 900), "#f7f4ed")
    coefficient_draw = ImageDraw.Draw(coefficient_image)
    coefficient_draw.text((70, 45), "Sparse J-Space coefficients", fill="#17252a", font=title_font)
    coefficient_draw.text(
        (70, 108),
        "Largest mean positive coefficients among held-out repairs (not probabilities)",
        fill="#52666d",
        font=body_font,
    )
    maximum = max((totals[token] / counts[token] for token in ranked), default=1.0)
    for index, token in enumerate(ranked):
        y = 180 + index * 52
        mean = totals[token] / counts[token]
        coefficient_draw.text((70, y), token[:24], fill="#17252a", font=small_font)
        coefficient_draw.rounded_rectangle((420, y, 1180, y + 28), 7, fill="#d9e0dc")
        coefficient_draw.rounded_rectangle(
            (420, y, 420 + 760 * mean / maximum, y + 28), 7, fill="#d05a47"
        )
        coefficient_draw.text(
            (1210, y), f"{mean:.3f} · n={counts[token]}", fill="#52666d", font=small_font
        )
    coefficient_image.save(run_dir / "sparse-coefficients.png")


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _paired_counts(
    images: Sequence[CardDImage],
    baseline: Mapping[str, Mapping[str, object] | None],
    repaired: Mapping[str, Mapping[str, object] | None],
) -> tuple[int, int, int]:
    corrected = sum(
        not _correct(baseline.get(image.identity)) and _correct(repaired.get(image.identity))
        for image in images
    )
    broken = sum(
        _correct(baseline.get(image.identity)) and not _correct(repaired.get(image.identity))
        for image in images
    )
    correct = sum(_correct(repaired.get(image.identity)) for image in images)
    return corrected, broken, correct


def _number(values: Mapping[str, object], key: str) -> float:
    value = values[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RestorationError(f"metric {key!r} is not numeric")
    return float(value)


def _correct(record: Mapping[str, object] | None) -> bool:
    return bool(record and record.get("status") == "completed" and record.get("correct") is True)


def _noop_equal(degraded: Mapping[str, object], no_op: Mapping[str, object]) -> bool:
    return (
        degraded.get("status") == "completed"
        and no_op.get("status") == "completed"
        and degraded.get("generated_token_ids") == no_op.get("generated_token_ids")
        and degraded.get("ground_truth_log_likelihood") == no_op.get("ground_truth_log_likelihood")
        and no_op.get("actual_delta_l2") == 0.0
    )


def _has(
    records: Sequence[Mapping[str, object]],
    stage: str,
    image: str,
    factor: int,
    layer: int | None,
    sparsity: int | None,
    condition: str,
    seed: int | None,
) -> bool:
    return _find_record(records, stage, image, factor, layer, sparsity, condition, seed) is not None


def _find_record(
    records: Sequence[Mapping[str, object]],
    stage: str,
    image: str,
    factor: int,
    layer: int | None,
    sparsity: int | None,
    condition: str,
    seed: int | None,
) -> dict[str, object] | None:
    return next(
        (
            cast(dict[str, object], record)
            for record in records
            if record.get("stage") == stage
            and record.get("image_identity") == image
            and record.get("degradation_factor") == factor
            and record.get("layer") == layer
            and record.get("sparsity") == sparsity
            and record.get("condition") == condition
            and record.get("random_seed") == seed
        ),
        None,
    )


def _read_records(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    result = []
    with path.open() as file:
        for line in file:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RestorationError("saved prediction record is not an object")
            result.append(cast(dict[str, object], value))
    return result


def _peak_rss() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _table(root: Mapping[str, object], key: str) -> dict[str, object]:
    value = root.get(key)
    if not isinstance(value, dict):
        raise RestorationError(f"{key} must be a TOML table")
    return cast(dict[str, object], value)


def _string(table: Mapping[str, object], key: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RestorationError(f"{key} must be a non-empty string")
    return value


def _ints(table: Mapping[str, object], key: str) -> tuple[int, ...]:
    value = table.get(key)
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise RestorationError(f"{key} must be an integer array")
    return tuple(value)


def _positive(table: Mapping[str, object], key: str) -> int:
    value = _nonnegative(table, key)
    if value == 0:
        raise RestorationError(f"{key} must be positive")
    return value


def _nonnegative(table: Mapping[str, object], key: str) -> int:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RestorationError(f"{key} must be a non-negative integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the genuine Qwen J-Space restoration experiment"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--config", type=Path, default=Path("configs/jspace-restoration.toml"))
    run.add_argument("--resume-run")
    replay = commands.add_parser("replay")
    replay.add_argument("--artifacts", type=Path, default=Path("runs/jspace-restoration"))
    replay.add_argument("--cardd-root", type=Path)
    replay.add_argument("--port", type=int, default=7862)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            config = load_restoration_config(args.config)
            command = [
                "python",
                "-m",
                "vlm_jspace.restoration",
                "run",
                "--config",
                str(args.config),
            ]
            if args.resume_run:
                command.extend(("--resume-run", args.resume_run))
            run_id = run_restoration(config, resume_run=args.resume_run, command=command)
            print(json.dumps({"run_id": run_id, "artifact_root": str(config.artifact_root)}))
            return 0
        from .restoration_view import build_restoration_app

        app = build_restoration_app(
            args.artifacts, cardd_root=args.cardd_root or os.environ.get("CARDD_ROOT")
        )
        app.launch(
            server_name="127.0.0.1",
            server_port=args.port,
            share=False,
            show_error=True,
            enable_monitoring=False,
        )
        return 0
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
