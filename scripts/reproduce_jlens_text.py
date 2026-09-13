#!/usr/bin/env python3
"""Fit and verify the pinned J-Lens on one small open text model."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import re
import resource
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
from jlens.fitting import fit
from jlens.hf import from_hf
from jlens.lens import JacobianLens
from transformers import AutoModelForCausalLM, AutoTokenizer

from vlm_jspace.artifacts import (
    SCHEMA_VERSION,
    CodeProvenance,
    ExecutionProvenance,
    LensFitProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    collect_code_provenance,
    sha256_file,
    stable_hash,
)
from vlm_jspace.lens import capture_activations, reference_readouts

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "configs" / "jlens-text-reference.json"
REVISION = re.compile(r"[0-9a-f]{40}\Z")


def load_spec(path: Path) -> dict[str, Any]:
    """Load the small-model run contract and reject ambiguous prompt splits."""
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read reproduction spec: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("reproduction spec must be a schema-version-1 JSON object")
    model = _mapping(value.get("model"), "model")
    execution = _mapping(value.get("execution"), "execution")
    prompts = value.get("prompts")
    if not isinstance(prompts, list) or len(prompts) < 2:
        raise ValueError("prompts must contain fit and evaluation records")
    if not REVISION.fullmatch(_string(value.get("reference_revision"), "reference_revision")):
        raise ValueError("reference_revision must be an immutable 40-character Git SHA")
    if not REVISION.fullmatch(_string(model.get("revision"), "model.revision")):
        raise ValueError("model.revision must be an immutable 40-character Git SHA")
    if execution.get("device") != "cpu" or execution.get("dtype") != "float32":
        raise ValueError("this bounded reference run requires CPU float32")

    ids: set[str] = set()
    splits: set[str] = set()
    for index, item in enumerate(prompts):
        prompt = _mapping(item, f"prompts[{index}]")
        prompt_id = _string(prompt.get("id"), f"prompts[{index}].id")
        split = _string(prompt.get("split"), f"prompts[{index}].split")
        _string(prompt.get("text"), f"prompts[{index}].text")
        _string(prompt.get("origin"), f"prompts[{index}].origin")
        _string(prompt.get("license"), f"prompts[{index}].license")
        if prompt_id in ids:
            raise ValueError(f"duplicate prompt ID: {prompt_id}")
        if split not in {"fit", "evaluation"}:
            raise ValueError(f"invalid prompt split: {split}")
        ids.add(prompt_id)
        splits.add(split)
    if splits != {"fit", "evaluation"}:
        raise ValueError("both fit and evaluation prompt splits are required")
    return cast(dict[str, Any], value)


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return cast(dict[str, Any], value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def _installed_jlens_revision() -> str:
    raw = importlib.metadata.distribution("jlens").read_text("direct_url.json")
    if raw is None:
        raise RuntimeError("installed jlens has no direct_url.json provenance")
    value = json.loads(raw)
    revision = value.get("vcs_info", {}).get("commit_id")
    if not isinstance(revision, str):
        raise RuntimeError("installed jlens has no resolved VCS commit")
    return revision


def _top_tokens(logits: torch.Tensor, tokenizer: Any, top_k: int) -> list[dict[str, object]]:
    values, token_ids = torch.topk(logits[0], k=min(top_k, logits.shape[-1]))
    return [
        {
            "rank": rank,
            "token_id": int(token_id),
            "token": tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False),
            "logit": float(score),
        }
        for rank, (token_id, score) in enumerate(zip(token_ids, values, strict=True), start=1)
    ]


def _max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.shape != right.shape:
        raise RuntimeError(f"tensor shape mismatch: {tuple(left.shape)} != {tuple(right.shape)}")
    return float((left - right).abs().max())


def _peak_process_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _prompt_records(spec: Mapping[str, Any], split: str) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], prompt)
        for prompt in cast(list[dict[str, Any]], spec["prompts"])
        if prompt["split"] == split
    ]


def run(spec_path: Path, artifact_root: Path) -> RunManifest:
    total_started = time.perf_counter()
    spec = load_spec(spec_path)
    model_spec = _mapping(spec["model"], "model")
    execution = _mapping(spec["execution"], "execution")
    reference_revision = _string(spec["reference_revision"], "reference_revision")
    model_id = _string(model_spec["id"], "model.id")
    model_revision = _string(model_spec["revision"], "model.revision")
    source_layer = _integer(execution["source_layer"], "execution.source_layer")
    target_layer = _integer(execution["target_layer"], "execution.target_layer")
    position = _integer(execution["position"], "execution.position")
    dim_batch = _integer(execution["dim_batch"], "execution.dim_batch")
    skip_first = _integer(execution["skip_first"], "execution.skip_first")
    max_seq_len = _integer(execution["max_seq_len"], "execution.max_seq_len")
    top_k = _integer(execution["top_k"], "execution.top_k")
    seed = _integer(execution["seed"], "execution.seed")
    tolerance = _number(execution["comparison_atol"], "execution.comparison_atol")
    torch_threads = _integer(execution["torch_threads"], "execution.torch_threads")
    if min(dim_batch, max_seq_len, top_k, torch_threads) <= 0 or skip_first < 0:
        raise ValueError("batch, sequence, top-k, and thread sizes must be positive")
    if tolerance <= 0:
        raise ValueError("comparison tolerance must be positive")
    installed_revision = _installed_jlens_revision()
    if installed_revision != reference_revision:
        raise RuntimeError(
            f"installed jlens revision {installed_revision} != requested {reference_revision}"
        )

    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=model_revision,
        dtype=torch.float32,
    )
    resolved_revision = getattr(hf_model.config, "_commit_hash", None)
    if resolved_revision != model_revision:
        raise RuntimeError(f"resolved model revision {resolved_revision!r} != {model_revision}")
    model = from_hf(hf_model, tokenizer, compile=False, force_bos=True)
    model_load_seconds = time.perf_counter() - total_started
    if (model.n_layers, model.d_model) != (30, 576):
        raise RuntimeError(
            f"unexpected model geometry: layers={model.n_layers}, width={model.d_model}"
        )
    if not 0 <= source_layer < target_layer < model.n_layers:
        raise ValueError("configured layers must satisfy 0 <= source < target < n_layers")
    if target_layer != model.n_layers - 1:
        raise ValueError("this reproduction requires the final pre-normalization target block")

    fit_records = _prompt_records(spec, "fit")
    evaluation_records = _prompt_records(spec, "evaluation")
    fit_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vlm-jspace-jlens-") as temporary:
        temporary_root = Path(temporary)
        fit_checkpoint = temporary_root / "fit-checkpoint.pt"
        lens_path = temporary_root / "lens.pt"
        lens = fit(
            model,
            [str(prompt["text"]) for prompt in fit_records],
            source_layers=[source_layer],
            target_layer=target_layer,
            dim_batch=dim_batch,
            max_seq_len=max_seq_len,
            skip_first=skip_first,
            checkpoint_path=str(fit_checkpoint),
            checkpoint_every=1,
            resume=False,
        )
        lens.save(str(lens_path), dtype=torch.float32)
        loaded_lens = JacobianLens.load(str(lens_path))
        checkpoint_error = _max_abs(
            lens.jacobians[source_layer], loaded_lens.jacobians[source_layer]
        )
        if checkpoint_error > tolerance:
            raise RuntimeError(f"lens checkpoint round trip error {checkpoint_error} > {tolerance}")

        lens_hash = sha256_file(lens_path)
        checkpoint_hash = sha256_file(fit_checkpoint)
        created_at = datetime.now(UTC).isoformat()
        run_id = f"jlens-text-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
        config_hash = stable_hash(spec)
        code: CodeProvenance = collect_code_provenance(ROOT)
        manifest = RunManifest(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            parent_run_ids=(),
            run_kind="engineering_smoke",
            created_at_utc=created_at,
            updated_at_utc=created_at,
            command=(
                "venv/bin/python",
                "scripts/reproduce_jlens_text.py",
                "--spec",
                f"configs/{spec_path.name}",
            ),
            config=spec,
            config_hash=config_hash,
            code=code,
            resources=ResourceProvenance(
                model_id=model_id,
                model_revision=model_revision,
                tokenizer_revision=model_revision,
                processor_revision=None,
                lens_id=f"jlens@{reference_revision}:L{source_layer}-to-L{target_layer}",
                lens_hash=lens_hash,
                jspace_dictionary_id=None,
                jspace_dictionary_hash=None,
                dataset_manifest_hash=sha256_file(spec_path),
                dataset_annotation_hash=None,
            ),
            execution=ExecutionProvenance(
                seed=seed,
                dtype="float32",
                backend=f"pytorch-{torch.__version__}",
                device="cpu",
                source_layers=(source_layer,),
                target_layer=target_layer,
                positions=("last_input_token" if position == -1 else f"token_index:{position}",),
            ),
            lens_fit=LensFitProvenance(
                corpus_ids=(f"configs/{spec_path.name}",),
                sample_ids=tuple(str(prompt["id"]) for prompt in fit_records),
                source_reduction="mean valid source positions per prompt, then mean prompts",
                target_reduction="sum current and causally reachable future target VJPs",
                checkpoint_hashes=(checkpoint_hash, lens_hash),
            ),
            compatibility_override=None,
            status="running",
            diagnostic=None,
        )

        readouts: list[dict[str, object]] = []
        maxima = {"logit_lens": 0.0, "jacobian_lens": 0.0, "model_logits": 0.0}
        observer_max_error = 0.0
        store = RunStore(artifact_root)
        with store.track(manifest) as run_directory:
            shutil.copy2(fit_checkpoint, run_directory / fit_checkpoint.name)
            shutil.copy2(lens_path, run_directory / lens_path.name)
            for prompt in evaluation_records:
                text = str(prompt["text"])
                ours = reference_readouts(
                    loaded_lens,
                    model,
                    text,
                    layer=source_layer,
                    target_layer=target_layer,
                    position=position,
                    max_seq_len=max_seq_len,
                )
                upstream_jacobian, upstream_model, upstream_ids = loaded_lens.apply(
                    model,
                    text,
                    layers=[source_layer],
                    positions=[position],
                    max_seq_len=max_seq_len,
                )
                upstream_logit, upstream_model_again, upstream_ids_again = loaded_lens.apply(
                    model,
                    text,
                    layers=[source_layer],
                    positions=[position],
                    max_seq_len=max_seq_len,
                    use_jacobian=False,
                )
                if not torch.equal(ours.input_ids, upstream_ids) or not torch.equal(
                    ours.input_ids, upstream_ids_again
                ):
                    raise RuntimeError("wrapper and upstream token IDs differ")
                errors = {
                    "logit_lens": _max_abs(ours.logit_lens, upstream_logit[source_layer]),
                    "jacobian_lens": _max_abs(ours.jacobian_lens, upstream_jacobian[source_layer]),
                    "model_logits": max(
                        _max_abs(ours.model_logits, upstream_model),
                        _max_abs(ours.model_logits, upstream_model_again),
                    ),
                }
                if any(error > tolerance for error in errors.values()):
                    raise RuntimeError(f"wrapper/upstream error exceeds {tolerance}: {errors}")
                maxima = {name: max(maxima[name], error) for name, error in errors.items()}
                native_input = ours.input_ids.to(model.input_device)
                with torch.no_grad():
                    native_logits = (
                        hf_model(input_ids=native_input, use_cache=False)
                        .logits[:, position, :]
                        .float()
                        .cpu()
                    )
                    with capture_activations(model.layers, [source_layer, target_layer]):
                        observed_native_logits = (
                            hf_model(input_ids=native_input, use_cache=False)
                            .logits[:, position, :]
                            .float()
                            .cpu()
                        )
                observer_error = _max_abs(native_logits, observed_native_logits)
                if observer_error > tolerance:
                    raise RuntimeError(
                        f"observer changed native model logits by {observer_error} > {tolerance}"
                    )
                observer_max_error = max(observer_max_error, observer_error)
                resolved_position = ours.input_ids.shape[1] + position if position < 0 else position
                input_token_id = int(ours.input_ids[0, resolved_position])
                readouts.append(
                    {
                        "prompt_id": prompt["id"],
                        "split": "evaluation",
                        "source_layer": source_layer,
                        "target_layer": target_layer,
                        "token_position": resolved_position,
                        "input_token_id": input_token_id,
                        "input_token": tokenizer.decode(
                            [input_token_id], clean_up_tokenization_spaces=False
                        ),
                        "ordinary_logit_lens": _top_tokens(ours.logit_lens, tokenizer, top_k),
                        "jacobian_lens": _top_tokens(ours.jacobian_lens, tokenizer, top_k),
                        "model_final": _top_tokens(ours.model_logits, tokenizer, top_k),
                        "upstream_max_abs_error": errors,
                        "observer_noop_model_logits_max_abs_error": observer_error,
                    }
                )

            fit_and_readout_seconds = time.perf_counter() - fit_started
            store.write_jsonl(manifest.run_id, "readouts", readouts)
            store.write_metrics(
                manifest.run_id,
                {
                    "evidence_scope": "engineering reproduction; no semantic claim",
                    "fit_prompt_count": len(fit_records),
                    "evaluation_prompt_count": len(evaluation_records),
                    "hidden_size": model.d_model,
                    "layer_count": model.n_layers,
                    "model_load_seconds": model_load_seconds,
                    "fit_and_readout_seconds": fit_and_readout_seconds,
                    "total_elapsed_seconds": time.perf_counter() - total_started,
                    "peak_process_rss_bytes": _peak_process_rss_bytes(),
                    "gpu_memory_bytes": None,
                    "comparison_atol": tolerance,
                    "wrapper_upstream_max_abs_error": maxima,
                    "observer_noop_model_logits_max_abs_error": observer_max_error,
                    "checkpoint_roundtrip_max_abs_error": checkpoint_error,
                    "checkpoint_sha256": checkpoint_hash,
                    "lens_sha256": lens_hash,
                },
            )

    completed = store.load(manifest.run_id)
    print(
        json.dumps(
            {
                "run_id": completed.run_id,
                "status": completed.status,
                "artifact_directory": str(artifact_root / completed.run_id),
                "wrapper_upstream_max_abs_error": maxima,
                "observer_noop_model_logits_max_abs_error": observer_max_error,
                "checkpoint_roundtrip_max_abs_error": checkpoint_error,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return completed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--verbose", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO if arguments.verbose else logging.WARNING)
    run(arguments.spec, arguments.artifact_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
