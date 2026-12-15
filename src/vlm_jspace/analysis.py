"""Matched ordinary/Jacobian readouts of stored real-image compact activations."""

from __future__ import annotations

import argparse
import gzip
import json
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .artifacts import (
    ExecutionProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    atomic_write_json,
    collect_code_provenance,
    sha256_file,
    stable_hash,
)
from .concepts import concept_scores, validate_spec

ROOT = Path(__file__).resolve().parents[2]
GROUP_FIELDS = ("split", "protocol", "prompt_id", "condition", "layer", "position", "class_name")


def auc(labels: Any, scores: Any) -> float | None:
    """Tie-correct Mann-Whitney AUROC, without sklearn/scipy."""
    target = np.asarray(labels, dtype=bool)
    values = np.asarray(scores, dtype=float)
    if not target.any() or target.all():
        return None
    negative = np.sort(values[~target])
    positive = values[target]
    wins = (
        np.searchsorted(negative, positive, side="left")
        + np.searchsorted(negative, positive, side="right")
    ) / 2
    return float(wins.mean() / len(negative))


def _bootstrap_counts(size: int, repetitions: int, seed: int) -> Any:
    if size == 0 or repetitions == 0:
        return np.empty((0, size), dtype=np.int32)
    indices = np.random.default_rng(seed).integers(size, size=(repetitions, size))
    counts = np.zeros((repetitions, size), dtype=np.int32)
    np.add.at(counts, (np.arange(repetitions)[:, None], indices), 1)
    return counts


def _bootstrap_auc(labels: Any, scores: Any, counts: Any) -> Any:
    order = np.argsort(scores, kind="stable")
    values = np.asarray(scores)[order]
    target = np.asarray(labels, dtype=bool)[order]
    starts = np.r_[0, np.flatnonzero(np.diff(values)) + 1]
    positive = np.add.reduceat(counts[:, order] * target[None, :], starts, axis=1)
    negative = np.add.reduceat(counts[:, order] * (~target)[None, :], starts, axis=1)
    before = negative.cumsum(axis=1) - negative
    numerator = (positive * (before + negative / 2)).sum(axis=1)
    denominator = positive.sum(axis=1) * negative.sum(axis=1)
    return np.divide(
        numerator, denominator, out=np.full(len(counts), np.nan), where=denominator != 0
    )


def _interval(values: Any) -> list[float] | None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return [float(x) for x in np.quantile(values, [0.025, 0.975])] if len(values) else None


def _rank_metrics(rows: list[tuple[Any, ...]]) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "mean_rank": None,
            "median_rank": None,
            "recall_at_1": None,
            "recall_at_5": None,
            "recall_at_10": None,
            "mean_score": None,
        }
    ranks = np.asarray([row[1] for row in rows], dtype=float)
    return {
        "n": len(rows),
        "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
        **{f"recall_at_{k}": float((ranks <= k).mean()) for k in (1, 5, 10)},
        "mean_score": float(np.mean([row[0] for row in rows])),
    }


def _positive_interval(values: Any, labels: Any, counts: Any) -> list[float] | None:
    positive_counts = counts[:, labels]
    totals = positive_counts.sum(axis=1)
    numerator = positive_counts @ values[labels]
    return _interval(
        np.divide(numerator, totals, out=np.full(len(counts), np.nan), where=totals != 0)
    )


def summarize(records: Any, *, bootstrap: int = 2000, seed: int = 17) -> dict[str, Any]:
    """Aggregate by base image, retaining paired ordinary/Jacobian observations."""
    groups: dict[tuple[Any, ...], dict[str, tuple[Any, ...]]] = defaultdict(dict)
    multilabel: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        key = tuple(row.get(field) for field in GROUP_FIELDS) + (
            row["method"],
            row.get("lens_prompts", 0),
            row.get("lens_hash"),
        )
        identity = str(row["base_image_id"])
        item = (
            row["score"],
            row["rank"],
            bool(row["is_positive"]),
            bool(row["class_predicted"]),
            int(row["label_count"]),
        )
        if identity in groups[key] and groups[key][identity] != item:
            raise ValueError("conflicting repeated cells for one base image/analysis group")
        groups[key][identity] = item
        multi_key = key[:6] + key[7:]
        image = multilabel[multi_key].setdefault(
            identity, {"label_count": item[4], "ranks": {}, "extra": {}}
        )
        image["ranks" if item[2] else "extra"][row["class_name"]] = item[1]
    summaries = []
    paired = []
    for key, images in groups.items():
        rows = list(images.values())
        positive = [row for row in rows if row[2]]
        negative = [row for row in rows if not row[2]]
        entry = dict(zip(GROUP_FIELDS, key[:7], strict=True))
        entry.update(
            {
                "method": key[7],
                "lens_prompts": key[8],
                "lens_hash": key[9],
                "n_base_images": len(rows),
                "positive": _rank_metrics(positive),
                "negative": _rank_metrics(negative),
                "correct_true_class": _rank_metrics([row for row in positive if row[3]]),
                "incorrect_true_class": _rank_metrics([row for row in positive if not row[3]]),
                "auroc": auc([row[2] for row in rows], [row[0] for row in rows]),
            }
        )
        summaries.append(entry)
        if key[7] != "jacobian":
            continue
        ordinary = groups.get(key[:7] + ("ordinary", 0, None))
        if ordinary is None:
            continue
        common = sorted(set(images) & set(ordinary))
        left = [ordinary[identity] for identity in common]
        right = [images[identity] for identity in common]
        if any(a[2:] != b[2:] for a, b in zip(left, right, strict=True)):
            raise ValueError("ordinary/Jacobian target or behavioral linkage mismatch")
        labels = np.asarray([row[2] for row in left], dtype=bool)
        scores_left = np.asarray([row[0] for row in left], dtype=float)
        scores_right = np.asarray([row[0] for row in right], dtype=float)
        ranks_left = np.asarray([row[1] for row in left], dtype=float)
        ranks_right = np.asarray([row[1] for row in right], dtype=float)
        point_left, point_right = auc(labels, scores_left), auc(labels, scores_right)
        counts = _bootstrap_counts(
            len(common), bootstrap, seed + int(stable_hash(list(key))[:8], 16)
        )
        difference = {
            **dict(zip(GROUP_FIELDS, key[:7], strict=True)),
            "lens_prompts": key[8],
            "lens_hash": key[9],
            "n_base_images": len(common),
            "n_positive": int(labels.sum()),
            "difference_direction": "jacobian minus ordinary",
            "auroc_difference": point_right - point_left
            if point_left is not None and point_right is not None
            else None,
            "auroc_difference_ci95": _interval(
                _bootstrap_auc(labels, scores_right, counts)
                - _bootstrap_auc(labels, scores_left, counts)
            )
            if len(common) and bootstrap
            else None,
            "positive_score_difference": float((scores_right - scores_left)[labels].mean())
            if labels.any()
            else None,
            "positive_score_difference_ci95": _positive_interval(
                scores_right - scores_left, labels, counts
            ),
            "positive_rank_difference": float((ranks_right - ranks_left)[labels].mean())
            if labels.any()
            else None,
            "positive_rank_difference_ci95": _positive_interval(
                ranks_right - ranks_left, labels, counts
            ),
        }
        for k in (1, 5, 10):
            delta = (ranks_right <= k).astype(float) - (ranks_left <= k).astype(float)
            difference[f"recall_at_{k}_difference"] = (
                float(delta[labels].mean()) if labels.any() else None
            )
            difference[f"recall_at_{k}_difference_ci95"] = _positive_interval(delta, labels, counts)
        paired.append(difference)
    multilabel_summary = []
    for key, image_groups in multilabel.items():
        entry = dict(zip(GROUP_FIELDS[:6], key[:6], strict=True))
        entry.update({"method": key[6], "lens_prompts": key[7], "lens_hash": key[8]})
        for label_bin in ("one", "two", "three_plus"):
            selected = [
                row
                for row in image_groups.values()
                if len(row["ranks"]) == row["label_count"]
                and (
                    (label_bin == "one" and row["label_count"] == 1)
                    or (label_bin == "two" and row["label_count"] == 2)
                    or (label_bin == "three_plus" and row["label_count"] >= 3)
                )
            ]
            entry[label_bin] = {
                "n_base_images": len(selected),
                "mean_true_label_recall_at_10": float(
                    np.mean(
                        [
                            np.mean([rank <= 10 for rank in row["ranks"].values()])
                            for row in selected
                        ]
                    )
                )
                if selected
                else None,
                "all_true_labels_recovered_at_10": float(
                    np.mean([all(rank <= 10 for rank in row["ranks"].values()) for row in selected])
                )
                if selected
                else None,
                "false_extra_concepts_at_10_mean": float(
                    np.mean([sum(rank <= 10 for rank in row["extra"].values()) for row in selected])
                )
                if selected
                else None,
            }
            recovered = np.asarray(
                [sum(rank <= 10 for rank in row["ranks"].values()) for row in selected]
            )
            targets = np.asarray([row["label_count"] for row in selected])
            # Partial includes exactly-one recovery when the image has multiple true labels.
            for name, mask in (
                ("zero", recovered == 0),
                ("exactly_one", recovered == 1),
                ("partial", (recovered > 0) & (recovered < targets)),
            ):
                entry[label_bin][f"{name}_true_labels_recovered_at_10"] = (
                    float(mask.mean()) if selected else None
                )
        multilabel_summary.append(entry)
    visual_pairs = []
    for key, control_images in groups.items():
        if key[3] not in ("blank", "shuffled"):
            continue
        original = groups.get(key[:3] + ("original",) + key[4:])
        if original is None:
            continue
        common = sorted(set(original) & set(control_images))
        if not common:
            continue
        original_positive = np.asarray([original[identity][2] for identity in common], dtype=bool)
        score_change = np.asarray(
            [control_images[identity][0] - original[identity][0] for identity in common]
        )
        rank_change = np.asarray(
            [control_images[identity][1] - original[identity][1] for identity in common],
            dtype=float,
        )
        counts = _bootstrap_counts(
            len(common), bootstrap, seed + int(stable_hash(["visual", *key])[:8], 16)
        )
        all_counts = counts.sum(axis=1)
        entry = {
            **dict(zip(GROUP_FIELDS, key[:7], strict=True)),
            "method": key[7],
            "lens_prompts": key[8],
            "lens_hash": key[9],
            "n_pairs": len(common),
            "n_original_positive": int(original_positive.sum()),
            "change_direction": "control minus original",
            "target_interpretation": "original-image concept; not control-image accuracy",
            "pairing": "same base image, protocol, prompt, layer, position and checkpoint",
        }
        for name, values in (("score", score_change), ("rank", rank_change)):
            entry[f"all_{name}_change_mean"] = float(values.mean())
            entry[f"all_{name}_change_ci95"] = _interval(
                np.divide(
                    counts @ values,
                    all_counts,
                    out=np.full(len(counts), np.nan),
                    where=all_counts != 0,
                )
            )
            entry[f"original_positive_{name}_change_mean"] = (
                float(values[original_positive].mean()) if original_positive.any() else None
            )
            entry[f"original_positive_{name}_change_ci95"] = _positive_interval(
                values, original_positive, counts
            )
        visual_pairs.append(entry)
    return {
        "groups": summaries,
        "paired_ordinary_jacobian": paired,
        "multilabel": multilabel_summary,
        "visual_control_pairs": visual_pairs,
        "bootstrap": {
            "unit": "base image",
            "resamples": bootstrap,
            "seed": seed,
            "confidence": 0.95,
            "method": "paired percentile",
        },
        "interpretation": "Frozen vocabulary readout proxies; not phrase probabilities",
        "closed_set_caveat": (
            "Closed-set prompts contain all taxonomy labels. Absolute token rank/Recall "
            "does not establish label-free pre-verbal discovery. Use positive/negative "
            "AUROC, visual controls, and separately identified label-free captures."
        ),
        "layer_caveat": "Eight sampled source layers do not establish adjacent-layer emergence",
    }


def unembedding_keys(weights: dict[str, str]) -> tuple[str, str]:
    """Original safetensors and Transformers runtime use different decoder prefixes."""
    norms = [
        key for key in ("model.norm.weight", "model.language_model.norm.weight") if key in weights
    ]
    if len(norms) != 1 or "lm_head.weight" not in weights:
        raise ValueError("checkpoint lacks an unambiguous Qwen final norm/unembedding")
    return norms[0], "lm_head.weight"


def load_unembedding(model_id: str, revision: str, device: str) -> tuple[Any, Any, float, int]:
    """Load only the pinned final RMSNorm and head, not another full VLM."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, revision=revision).text_config
    index_path = hf_hub_download(model_id, "model.safetensors.index.json", revision=revision)
    weights = json.loads(Path(index_path).read_text())["weight_map"]
    keys = unembedding_keys(weights)
    tensors = []
    for key in keys:
        if key not in weights:
            raise ValueError("checkpoint lacks expected Qwen final norm/unembedding")
        filename = hf_hub_download(model_id, weights[key], revision=revision)
        with safe_open(filename, framework="pt", device="cpu") as stream:
            tensors.append(stream.get_tensor(key).to(device=device, dtype=torch.float32))
    return tensors[0], tensors[1], float(config.rms_norm_eps), int(config.num_hidden_layers)


def production_logits(
    residual: Any, norm: Any, head: Any, epsilon: float, jacobian: Any = None
) -> Any:
    """The frozen FP32 readout path, shared with its numerical reference audit."""
    values = residual.float()
    if jacobian is not None:
        values = values @ jacobian.float().T
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + epsilon)
    return (normalized * norm.float()) @ head.float().T


def _load_cells(run_dirs: list[Path], revision: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    cells = []
    seen = set()
    for directory in run_dirs:
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["status"] != "completed":
            raise ValueError("analysis requires completed immutable source runs")
        if manifest["resources"]["model_revision"] != revision:
            raise ValueError("activation run model revision mismatch")
        local_spec = json.loads((directory / "concept-spec.json").read_text())
        validate_spec(local_spec, revision)
        if local_spec["spec_sha256"] != spec["spec_sha256"]:
            raise ValueError("source runs use different frozen concept mappings")
        with (directory / "predictions.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("split") not in ("train", "validation") or str(
                    row.get("image_id", "")
                ).startswith("test:"):
                    raise ValueError("test/unknown split is forbidden before methodology freeze")
                for field in ("activation_file", "label_free_activation_file"):
                    if not row.get(field):
                        continue
                    relative = Path(row[field])
                    path = (directory / relative).resolve()
                    if relative.is_absolute() or not path.is_relative_to(directory.resolve()):
                        raise ValueError("activation reference escapes its run")
                    compact = torch.load(path, map_location="cpu", weights_only=True)
                    if compact.get("model_revision") != revision:
                        raise ValueError("compact activation model revision mismatch")
                    if compact.get("processor_revision") != revision:
                        raise ValueError("compact activation processor revision mismatch")
                    if compact.get("hook_location") != "post_decoder_block_pre_rmsnorm":
                        raise ValueError("compact residual hook location mismatch")
                    prompt = compact.get("prompt_id", row["prompt_id"])
                    # Reused donor tensors describe the original forward, not this shuffled cell.
                    condition = row.get("condition", "original")
                    base = str(row.get("base_image_id", row["image_id"]))
                    identity = (base, prompt, condition)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    cells.append(
                        {
                            "row": row,
                            "compact": compact,
                            "base_image_id": base,
                            "prompt_id": prompt,
                            "condition": condition,
                            "source_run_id": manifest["run_id"],
                            "source_stage": manifest.get("config", {}).get("stage", "unknown"),
                            "source_subset": manifest.get("config", {}).get("subset", "unknown"),
                        }
                    )
    return cells


def _records(directory: Path) -> Any:
    compressed = directory / "readouts.jsonl.gz"
    reader = (
        gzip.open(compressed, "rt", encoding="utf-8")
        if compressed.exists()
        else (directory / "readouts.jsonl").open()
    )
    with reader as stream:
        for line in stream:
            yield json.loads(line)


def run(args: argparse.Namespace) -> Path:
    from jlens.lens import JacobianLens  # type: ignore[import-untyped]

    overall_started = time.perf_counter()
    if args.bootstrap < 0 or args.batch_size < 1:
        raise ValueError("bootstrap must be nonnegative and batch size must be positive")
    torch.set_num_threads(args.torch_threads)
    spec_path = args.concept_spec or args.runs[0] / "concept-spec.json"
    spec = json.loads(spec_path.read_text())
    validate_spec(spec, args.revision)
    cells = _load_cells(args.runs, args.revision, spec)
    if not cells:
        raise ValueError("source runs contain no compact activations")
    norm, head, epsilon, n_layers = load_unembedding(args.model_id, args.revision, args.device)
    setup_seconds = time.perf_counter() - overall_started
    from .lens.runner import source_layers

    layers = source_layers(n_layers)
    target = n_layers - 1
    lenses = []
    for path in args.lens:
        metadata = json.loads(path.with_suffix(".json").read_text())
        protocol = metadata["protocol"]
        if (
            metadata["sha256"] != sha256_file(path)
            or metadata["protocol_sha256"] != stable_hash(protocol)
            or protocol["model_revision"] != args.revision
            or protocol["source_layers"] != layers
            or protocol["target_layer"] != target
            or protocol["concept_spec_sha256"] != spec["spec_sha256"]
        ):
            raise ValueError("incompatible or modified lens checkpoint")
        lenses.append((path, metadata))
    timestamp = datetime.now(UTC).isoformat()
    run_id = f"readouts-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    config = {
        "model_id": args.model_id,
        "model_revision": args.revision,
        "concept_spec_sha256": spec["spec_sha256"],
        "source_layers": layers,
        "target_layer": target,
        "readout_dtype": "float32",
        "bootstrap": args.bootstrap,
        "seed": 17,
        "lens_hashes": [metadata["sha256"] for _, metadata in lenses],
    }
    parents = tuple(dict.fromkeys(cell["source_run_id"] for cell in cells))
    manifest = RunManifest(
        schema_version=1,
        run_id=run_id,
        parent_run_ids=parents,
        run_kind="exploratory",
        created_at_utc=timestamp,
        updated_at_utc=timestamp,
        command=("python", "-m", "vlm_jspace.analysis"),
        config=config,
        config_hash=stable_hash(config),
        code=collect_code_provenance(ROOT),
        resources=ResourceProvenance(
            args.model_id,
            args.revision,
            args.revision,
            args.revision,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
        execution=ExecutionProvenance(
            17,
            "float32",
            "pytorch",
            args.device,
            tuple(layers),
            target,
            tuple(cells[0]["compact"]["positions"]),
        ),
        lens_fit=None,
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )
    store = RunStore(args.artifact_root)
    with store.track(manifest) as directory:
        atomic_write_json(directory / "concept-spec.json", spec)
        readout_started = time.perf_counter()
        with (
            gzip.open(
                directory / "readouts.jsonl.gz", "wt", encoding="utf-8", compresslevel=1
            ) as stream,
            torch.inference_mode(),
        ):
            for method, lens_path, lens_metadata in [("ordinary", None, {})] + [
                ("jacobian", path, metadata) for path, metadata in lenses
            ]:
                lens = JacobianLens.load(str(lens_path)) if lens_path is not None else None
                jacobians = (
                    {layer: matrix.to(args.device) for layer, matrix in lens.jacobians.items()}
                    if lens is not None
                    else {}
                )
                for cell in cells:
                    compact, row = cell["compact"], cell["row"]
                    residuals = compact["residuals"].float().to(args.device)
                    captured = compact["layers"]
                    positions = compact["positions"]
                    if residuals.shape != (len(captured), len(positions), head.shape[1]):
                        raise ValueError("invalid compact residual shape")
                    if any(layer not in captured for layer in [*layers, target]):
                        raise ValueError("compact activations lack requested sources/final target")
                    selected = torch.stack([residuals[captured.index(layer)] for layer in layers])
                    if lens is not None:
                        selected = torch.stack(
                            [
                                selected[index] @ jacobians[layer].T
                                for index, layer in enumerate(layers)
                            ]
                        )
                    flattened = selected.flatten(0, 1)
                    actual_labels = row.get("true_labels", row.get("labels", []))
                    labels = (
                        row.get("reference_labels", row.get("replaced_true_labels", []))
                        if cell["condition"] == "blank"
                        else actual_labels
                    )
                    prediction = row.get("predicted_labels", row.get("parsed_prediction", []))
                    if isinstance(prediction, dict):
                        prediction = prediction.get("labels", [])
                    if prediction is None or not row.get("parse_success", False):
                        prediction = []
                    for start in range(0, len(flattened), args.batch_size):
                        residual = flattened[start : start + args.batch_size]
                        logits = production_logits(residual, norm, head, epsilon)
                        scored = concept_scores(logits, spec)
                        for offset in range(len(residual)):
                            index = start + offset
                            layer = layers[index // len(positions)]
                            position = positions[index % len(positions)]
                            for label, values in scored.items():
                                record = {
                                    "run_id": run_id,
                                    "source_run_id": cell["source_run_id"],
                                    "source_stage": cell["source_stage"],
                                    "image_id": row["image_id"],
                                    "base_image_id": cell["base_image_id"],
                                    "split": row["split"],
                                    "prompt_id": cell["prompt_id"],
                                    "behavior_prompt_id": row["prompt_id"],
                                    "condition": cell["condition"],
                                    "protocol": "label_free"
                                    if cell["prompt_id"].startswith("label_free")
                                    else "closed_set",
                                    "class_name": label,
                                    "layer": layer,
                                    "position": position,
                                    "method": method,
                                    "score": float(values["score"][offset]),
                                    "rank": int(values["rank"][offset]),
                                    "is_positive": label in labels,
                                    "class_predicted": label in prediction,
                                    "correct": set(actual_labels) == set(prediction)
                                    and bool(row.get("parse_success", False))
                                    if cell["condition"] != "blank"
                                    else None,
                                    "true_labels": actual_labels,
                                    "reference_labels": row.get("reference_labels", actual_labels),
                                    "analysis_target_labels": labels,
                                    "analysis_target_role": "blank reference labels; no accuracy"
                                    if cell["condition"] == "blank"
                                    else "displayed-image labels",
                                    "predicted_labels": prediction,
                                    "label_count": len(labels),
                                    "model_revision": args.revision,
                                    "lens_prompts": lens_metadata.get("n_prompts", 0),
                                    "lens_hash": lens_metadata.get("sha256"),
                                    "residual_norm": float(
                                        residuals[
                                            captured.index(layer), index % len(positions)
                                        ].norm()
                                    ),
                                }
                                stream.write(json.dumps(record, allow_nan=False) + "\n")
                    print(
                        json.dumps(
                            {
                                "run_id": run_id,
                                "method": method,
                                "image_id": row["image_id"],
                                "lens_prompts": lens_metadata.get("n_prompts", 0),
                            }
                        ),
                        flush=True,
                    )
        readout_seconds = time.perf_counter() - readout_started
        metrics = summarize(_records(directory), bootstrap=args.bootstrap, seed=17)
        metrics.update(
            {
                "run_id": run_id,
                "model_revision": args.revision,
                "n_activation_cells": len(cells),
                "readouts_file": "readouts.jsonl.gz",
                "source_stages": sorted({cell["source_stage"] for cell in cells}),
                "source_subsets": sorted({cell["source_subset"] for cell in cells}),
                "evidence_scope": "engineering throughput/debugging; not primary research result"
                if any(cell["source_stage"] in ("benchmark", "smoke") for cell in cells)
                else "exploratory train discovery / preliminary validation; test untouched",
                "setup_seconds": setup_seconds,
                "readout_elapsed_seconds": readout_seconds,
                "elapsed_seconds": time.perf_counter() - overall_started,
                "activation_cells_per_second": len(cells) / readout_seconds,
                "n_base_images": len({cell["base_image_id"] for cell in cells}),
                "lens_checkpoints": [
                    {"n_prompts": metadata["n_prompts"], "sha256": metadata["sha256"]}
                    for _, metadata in lenses
                ],
            }
        )
        store.write_metrics(run_id, metrics)
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--lens", type=Path, nargs="*", default=[])
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--concept-spec", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    directory = run(args)
    print(json.dumps({"run_id": directory.name, "status": "completed"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
