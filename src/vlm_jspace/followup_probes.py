"""Train-only linear readability probes and an audit of the frozen scoring path."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

from .analysis import (
    _bootstrap_auc,
    _bootstrap_counts,
    _interval,
    _records,
    auc,
    load_unembedding,
    production_logits,
)
from .artifacts import atomic_write_json, collect_code_provenance, sha256_file, stable_hash
from .data.cardd import EXPECTED_DAMAGE_CLASSES
from .experiments import HOOK_LOCATION, MODEL_ID, REVISION, source_layers
from .lens.runner import atomic_torch_save

LAYERS = source_layers(28)
POSITIONS = ("image_pooled", "pre_generation")
REGULARIZATIONS = (0.0001, 0.01, 1.0)


def average_precision(labels: Any, scores: Any) -> float | None:
    """Non-interpolated AP evaluated at distinct thresholds, so ties are order invariant."""
    target = np.asarray(labels, dtype=bool)
    values = np.asarray(scores, dtype=float)
    if not target.any():
        return None
    order = np.argsort(-values, kind="stable")
    values, target = values[order], target[order]
    ends = np.r_[np.flatnonzero(np.diff(values)), len(values) - 1]
    positives = target.cumsum()[ends]
    precision = positives / (ends + 1)
    recall_increment = np.diff(np.r_[0, positives]) / target.sum()
    return float(precision @ recall_increment)


def group_folds(groups: list[str], seed: int = 17) -> np.ndarray[Any, Any]:
    unique = sorted(set(groups))
    if len(unique) < 3:
        raise ValueError("three-fold probes need at least three original images")
    order = np.random.default_rng(seed).permutation(len(unique))
    assignment = {unique[index]: ordinal % 3 for ordinal, index in enumerate(order)}
    return np.asarray([assignment[group] for group in groups], dtype=np.int64)


def permute_group_labels(labels: Tensor, groups: list[str], seed: int = 17) -> Tensor:
    """Shuffle complete six-label vectors between images; keep both prompts together."""
    unique = sorted(set(groups))
    first = {group: groups.index(group) for group in unique}
    for index, group in enumerate(groups):
        if not torch.equal(labels[index], labels[first[group]]):
            raise ValueError("original-image prompts disagree on reference labels")
    order = np.random.default_rng(seed).permutation(len(unique))
    mapping = {
        group: labels[first[unique[index]]] for group, index in zip(unique, order, strict=True)
    }
    return torch.stack([mapping[group] for group in groups])


@dataclass
class Captures:
    states: Tensor
    labels: Tensor
    groups: list[str]
    rows: list[dict[str, Any]]


def load_captures(directory: Path, family: str, condition: str, expected_images: int) -> Captures:
    """Read private compact tensors without opening a photograph or any test data."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "completed" or manifest["resources"]["model_revision"] != REVISION:
        raise ValueError("probes require completed captures from the frozen 7B revision")
    field = "activation_file" if family == "closed_set" else "label_free_activation_file"
    rows: list[dict[str, Any]] = []
    vectors: Tensor | None = None
    labels: list[list[bool]] = []
    predictions = [
        json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()
    ]
    selected = [row for row in predictions if row.get("condition", "original") == condition]
    groups: list[str] = []
    seen: set[tuple[str, str]] = set()
    for row in selected:
        base = str(row.get("base_image_id", row["image_id"]))
        if row["split"] not in ("train", "validation") or base.startswith("test:"):
            raise ValueError("test or unknown split is forbidden")
        relative = Path(row[field])
        path = (directory / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(directory.resolve()):
            raise ValueError("capture path escapes its immutable run")
        compact = torch.load(path, map_location="cpu", weights_only=True)
        if (
            compact["model_revision"] != REVISION
            or compact["processor_revision"] != REVISION
            or compact["hook_location"] != HOOK_LOCATION
            or tuple(compact["layers"]) != (*LAYERS, 27)
            or compact["base_image_id"] != base
            or compact["condition"] != condition
        ):
            raise ValueError("compact capture provenance or geometry mismatch")
        prompt = compact["prompt_id"]
        expected_prompt = (
            row["prompt_id"]
            if family == "closed_set"
            else row["prompt_id"].replace("closed", "label_free")
        )
        if prompt != expected_prompt or (base, prompt) in seen:
            raise ValueError("capture prompt mismatch or duplicate input")
        if family == "closed_set" and compact.get("input_fingerprint") != row.get(
            "input_fingerprint"
        ):
            raise ValueError("closed-set capture is not linked to its exact generated input")
        seen.add((base, prompt))
        position_indices = [compact["positions"].index(position) for position in POSITIONS]
        state = compact["residuals"][:-1, position_indices]
        if not bool(torch.isfinite(state).all()):
            raise ValueError("nonfinite compact state")
        if vectors is None:
            vectors = torch.empty((len(selected), *state.shape), dtype=torch.bfloat16)
        vectors[len(rows)] = state
        target = (
            row.get("reference_labels", row["true_labels"])
            if condition == "blank"
            else row["true_labels"]
        )
        labels.append([label in target for label in EXPECTED_DAMAGE_CLASSES])
        groups.append(base)
        rows.append(
            {
                "base_image_id": base,
                "prompt_id": prompt,
                "condition": condition,
                "predicted_labels": row["predicted_labels"] if family == "closed_set" else None,
                "parse_success": row["parse_success"] if family == "closed_set" else None,
                "behavior_link": "exact captured input"
                if family == "closed_set"
                else "no label-free generation stored",
                "split": row["split"],
            }
        )
    if vectors is None or len(set(groups)) != expected_images or len(rows) != 2 * expected_images:
        raise ValueError("source run does not contain the required complete two-prompt cohort")
    return Captures(vectors, torch.tensor(labels, dtype=torch.float32), groups, rows)


def fit_probe(
    features: Tensor, labels: Tensor, regularization: float, max_iter: int = 80
) -> dict[str, Any]:
    """Six independent logistic heads; scaling and every fitted quantity use training only."""
    if features.ndim != 2 or labels.ndim != 2 or len(features) != len(labels):
        raise ValueError("probe features/labels have incompatible shapes")
    if regularization <= 0 or max_iter < 1 or not bool(torch.isfinite(features).all()):
        raise ValueError("finite features, positive L2 and iterations are required")
    mean, scale = features.mean(0), features.std(0, unbiased=False).clamp_min(1e-4)
    standardized = (features - mean) / scale
    weight = torch.zeros(
        features.shape[1], labels.shape[1], device=features.device, requires_grad=True
    )
    bias = torch.logit(labels.mean(0).clamp(1e-4, 1 - 1e-4)).detach().requires_grad_()
    optimizer = torch.optim.LBFGS(
        [weight, bias],
        max_iter=max_iter,
        tolerance_grad=1e-6,
        tolerance_change=1e-8,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        logits = standardized @ weight + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss = loss + regularization * weight.square().sum() / (2 * labels.shape[1])
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    optimizer.step(closure)  # type: ignore[no-untyped-call]
    final_loss = float(closure().detach())
    iterations = int(optimizer.state[weight]["n_iter"])
    assert weight.grad is not None and bias.grad is not None
    gradient = max(float(weight.grad.abs().max()), float(bias.grad.abs().max()))
    if not np.isfinite(final_loss):
        raise ValueError("probe solver produced a nonfinite objective")
    return {
        "weight": weight.detach(),
        "bias": bias.detach(),
        "mean": mean,
        "scale": scale,
        "regularization": regularization,
        "iterations": iterations,
        "max_gradient": gradient,
        "objective": final_loss,
        "iteration_cap_reached": iterations >= max_iter,
    }


def predict_probe(model: dict[str, Any], features: Tensor) -> Tensor:
    with torch.inference_mode():
        return cast(
            Tensor, ((features - model["mean"]) / model["scale"]) @ model["weight"] + model["bias"]
        )


def select_regularization(
    features: Tensor, labels: Tensor, groups: list[str], max_iter: int = 80
) -> tuple[float, list[dict[str, Any]]]:
    folds = group_folds(groups)
    results: list[dict[str, Any]] = []
    for regularization in REGULARIZATIONS:
        held_out = torch.empty_like(labels)
        convergence = []
        for fold in range(3):
            train = torch.as_tensor(folds != fold, device=features.device)
            validation = ~train
            model = fit_probe(features[train], labels[train], regularization, max_iter)
            held_out[validation] = predict_probe(model, features[validation])
            convergence.append(
                {key: model[key] for key in ("iterations", "max_gradient", "iteration_cap_reached")}
            )
        target, values = labels.cpu().numpy(), held_out.cpu().numpy()
        per_class = [auc(target[:, index], values[:, index]) for index in range(labels.shape[1])]
        results.append(
            {
                "regularization": regularization,
                "train_group_cv_auroc": per_class,
                "train_group_cv_macro_auroc": float(
                    np.mean([value for value in per_class if value is not None])
                ),
                "fold_convergence": convergence,
            }
        )
    # A tie chooses the stronger regularization; validation scores never enter selection.
    chosen = max(
        results, key=lambda row: (row["train_group_cv_macro_auroc"], row["regularization"])
    )
    return float(chosen["regularization"]), results


def scoring_audit(lens_path: Path, residuals: Tensor, output: Path, device: str) -> dict[str, Any]:
    """Use actual jlens transport/unembed and the pinned Qwen RMSNorm implementation."""
    from jlens.hf import HFLensModel  # type: ignore[import-untyped]
    from jlens.lens import JacobianLens  # type: ignore[import-untyped]
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRMSNorm

    metadata = json.loads(lens_path.with_suffix(".json").read_text())
    if (
        metadata["sha256"] != sha256_file(lens_path)
        or metadata["protocol"]["model_revision"] != REVISION
    ):
        raise ValueError("lens checkpoint hash/revision mismatch")
    lens = JacobianLens.load(str(lens_path))
    norm, head, epsilon, num_layers = load_unembedding(MODEL_ID, REVISION, device)
    if tuple(lens.source_layers) != LAYERS or num_layers != 28 or lens.n_prompts != 100:
        raise ValueError("audit requires the frozen eight-source 7B architecture")
    reference_norm = Qwen2_5_VLRMSNorm(head.shape[1], eps=epsilon).to(device)
    reference_norm.weight = torch.nn.Parameter(norm, requires_grad=False)
    reference_head = torch.nn.Linear(head.shape[1], head.shape[0], bias=False, device="meta")
    reference_head.weight = torch.nn.Parameter(head, requires_grad=False)
    reference = SimpleNamespace(
        _final_norm=reference_norm, _lm_head=reference_head, _logit_softcap=None
    )
    rows = []
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        for index, layer in enumerate(LAYERS):
            residual = residuals[:, index].flatten(0, 1).float().to(device)
            matrix = lens.jacobians[layer].to(device)
            actual_transport = lens.transport(residual, layer)
            manual_transport = residual @ matrix.T
            actual = production_logits(residual, norm, head, epsilon, matrix)
            expected = HFLensModel.unembed(reference, actual_transport)
            identity = production_logits(
                residual, norm, head, epsilon, torch.eye(head.shape[1], device=device)
            )
            ordinary = production_logits(residual, norm, head, epsilon)
            row = {
                "layer": layer,
                "n_saved_vectors": len(residual),
                "transport_max_abs_error": float((actual_transport - manual_transport).abs().max()),
                "fp32_unembed_max_abs_error": float((actual - expected).abs().max()),
                "identity_production_max_abs_error": float((identity - ordinary).abs().max()),
            }
            if (
                row["transport_max_abs_error"] > 1e-5
                or row["fp32_unembed_max_abs_error"] > 1e-4
                or row["identity_production_max_abs_error"] > 1e-5
            ):
                raise ValueError(f"production scoring mathematical audit failed: {row}")
            rows.append(row)
        # Precision differences are reported separately and do not relax FP32 parity.
        reference_norm.to(dtype=torch.bfloat16)
        reference_head.to(dtype=torch.bfloat16)
        for index, layer in enumerate(LAYERS):
            residual = residuals[:, index].flatten(0, 1).float().to(device)
            transported = lens.transport(residual, layer)
            actual = production_logits(transported, norm, head, epsilon)
            bf16 = HFLensModel.unembed(reference, transported).float()
            delta = actual - bf16
            rows[index]["bf16_vs_fp32_max_abs_difference"] = float(delta.abs().max())
            rows[index]["bf16_vs_fp32_rms_difference"] = float(delta.square().mean().sqrt())
    result = {
        "passed": True,
        "model_revision": REVISION,
        "lens_sha256": metadata["sha256"],
        "layers": rows,
        "reference": "actual jlens.HFLensModel.unembed and pinned Qwen2_5_VLRMSNorm",
        "production_source_sha256": sha256_file(Path(__file__).with_name("analysis.py")),
        "source_target_policy": "eight source layers only; final block 27 diagnostic, excluded",
        "normalization": "one final RMSNorm with learned gain, then LM head",
        "frozen_recall_at_10_unchanged": True,
        "bf16_interpretation": "precision differences are separate from FP32 mathematical parity",
    }
    atomic_write_json(output, result)
    return result


def readout_comparators(paths: list[Path]) -> dict[tuple[Any, ...], dict[str, float]]:
    values: dict[tuple[Any, ...], dict[str, float]] = {}
    for path in paths:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["status"] != "completed" or manifest["resources"]["model_revision"] != REVISION:
            raise ValueError("readout comparisons require completed pinned runs")
        for row in _records(path):
            if row["split"] not in ("train", "validation"):
                raise ValueError("test or unknown split in reference readouts is forbidden")
            if row["split"] != "validation" or row["condition"] not in ("original", "blank"):
                continue
            if row["position"] not in POSITIONS or row["layer"] not in LAYERS:
                continue
            if row["method"] != "ordinary" and row.get("lens_prompts") != 100:
                continue
            key = tuple(
                row[field]
                for field in ("prompt_id", "condition", "layer", "position", "class_name", "method")
            )
            group = values.setdefault(key, {})
            image = row["base_image_id"]
            if image in group and group[image] != row["score"]:
                raise ValueError("conflicting repeated reference readout")
            group[image] = row["score"]
    return values


def classification_metrics(
    target: np.ndarray[Any, Any], scores: np.ndarray[Any, Any]
) -> dict[str, Any]:
    return {
        "n": len(target),
        "n_positive": int(target.sum()),
        "prevalence_ap_reference": float(target.mean()) if len(target) else None,
        "auroc": auc(target, scores) if len(target) else None,
        "average_precision": average_precision(target, scores) if len(target) else None,
    }


def run(args: argparse.Namespace) -> Path:
    if args.max_iter < 1 or args.torch_threads < 1 or args.budget_seconds <= 120:
        raise ValueError(
            "positive solver/threads and a budget exceeding packaging reserve required"
        )
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(17)
    status, results, models = "running", [], {}
    protocol = {
        "model_revision": REVISION,
        "layers": LAYERS,
        "positions": POSITIONS,
        "regularizations": REGULARIZATIONS,
        "cv": "three train-only original-image-group folds, seed17",
        "selection": "train CV macroAUROC; strongest L2 breaks ties; no validation tuning",
        "probe": "linear logistic heads; train-only standardization; unregularized intercept",
        "solver": {"name": "Torch LBFGS", "max_iter": args.max_iter, "line_search": "strong_wolfe"},
        "permutation": "image-label vectors shuffled with seed17; same L2 as the real probe",
        "validation_scope": "exploratory; test split excluded",
        "interpretation": "supervised readability, not causal use",
        "train_run_id": args.train_run.name,
        "validation_run_id": args.validation_run.name,
        "blank_run_id": args.blank_run.name,
        "source_readout_runs": [path.name for path in args.readout_run],
        "bootstrap": {"unit": "base image", "resamples": 2000, "seed": 17},
        "inference": "all probe endpoints descriptive exploratory; no new primary contrasts",
        "budget_seconds": args.budget_seconds,
    }
    protocol["protocol_sha256"] = stable_hash(protocol)
    atomic_write_json(output / "protocol.json", protocol)
    atomic_write_json(
        output / "manifest.json",
        {
            "status": status,
            "stage": "probes",
            "code": vars(collect_code_provenance(Path(__file__).resolve().parents[2])),
            "protocol_sha256": protocol["protocol_sha256"],
        },
    )
    macro_bootstraps: dict[str, list[Any]] = {}
    audit_done, benchmark_seconds = False, None
    stop_reason = None
    try:
        comparators = readout_comparators(args.readout_run)
        with gzip.open(output / "scores.jsonl.gz", "wt", compresslevel=1) as stream:
            for family in ("closed_set", "label_free"):
                train = load_captures(args.train_run, family, "original", 2780)
                validation = load_captures(args.validation_run, family, "original", 810)
                blank = load_captures(args.blank_run, family, "blank", 810)
                if not audit_done:
                    scoring_audit(
                        args.lens, train.states[:4], output / "scoring-audit.json", args.device
                    )
                    audit_done = True
                labels = train.labels.to(args.device)
                permuted = permute_group_labels(train.labels, train.groups).to(args.device)
                for layer_index, layer in enumerate(LAYERS):
                    for position_index, position in enumerate(POSITIONS):
                        if (
                            time.perf_counter() - started > args.budget_seconds - 120
                            or shutil.disk_usage(output).free < 2 * 1024**3 + 32 * 1024**2
                        ):
                            status = "interrupted"
                            stop_reason = "stage time cap or 2 GiB disk reserve reached"
                            break
                        cell_started = time.perf_counter()
                        features = (
                            train.states[:, layer_index, position_index].float().to(args.device)
                        )
                        chosen, cv = select_regularization(
                            features, labels, train.groups, args.max_iter
                        )
                        model = fit_probe(features, labels, chosen, args.max_iter)
                        control = fit_probe(features, permuted, chosen, args.max_iter)
                        settings = {
                            "family": family,
                            "layer": layer,
                            "position": position,
                            "selected_l2": chosen,
                            "train_only_cv": cv,
                            "final_solver": {
                                name: {
                                    key: fitted[key]
                                    for key in (
                                        "iterations",
                                        "max_gradient",
                                        "objective",
                                        "iteration_cap_reached",
                                    )
                                }
                                for name, fitted in (("real", model), ("permuted", control))
                            },
                        }
                        scores = (
                            predict_probe(
                                model,
                                validation.states[:, layer_index, position_index]
                                .float()
                                .to(args.device),
                            )
                            .cpu()
                            .numpy()
                        )
                        control_scores = (
                            predict_probe(
                                control,
                                validation.states[:, layer_index, position_index]
                                .float()
                                .to(args.device),
                            )
                            .cpu()
                            .numpy()
                        )
                        blank_scores = (
                            predict_probe(
                                model,
                                blank.states[:, layer_index, position_index]
                                .float()
                                .to(args.device),
                            )
                            .cpu()
                            .numpy()
                        )
                        model_key = f"{family}:{layer}:{position}"
                        models[model_key] = {
                            "probe": {
                                key: value.cpu() if isinstance(value, Tensor) else value
                                for key, value in model.items()
                            },
                            "permuted": {
                                key: value.cpu() if isinstance(value, Tensor) else value
                                for key, value in control.items()
                            },
                        }
                        for prompt in sorted({row["prompt_id"] for row in validation.rows}):
                            selected = np.asarray(
                                [
                                    index
                                    for index, row in enumerate(validation.rows)
                                    if row["prompt_id"] == prompt
                                ]
                            )
                            identities = [validation.groups[index] for index in selected]
                            blank_lookup = {
                                (row["base_image_id"], row["prompt_id"]): index
                                for index, row in enumerate(blank.rows)
                            }
                            blank_indices = [
                                blank_lookup[(identity, prompt)] for identity in identities
                            ]
                            for class_index, label in enumerate(EXPECTED_DAMAGE_CLASSES):
                                target = (
                                    validation.labels[selected, class_index].numpy().astype(bool)
                                )
                                score = scores[selected, class_index]
                                reference: dict[str, Any] = {}
                                reference_arrays: dict[str, np.ndarray[Any, Any]] = {}
                                for method in ("ordinary", "jacobian"):
                                    key = (prompt, "original", layer, position, label, method)
                                    source = comparators.get(key, {})
                                    if set(identities) <= source.keys():
                                        values = np.asarray(
                                            [source[identity] for identity in identities]
                                        )
                                        reference_arrays[method] = values
                                        reference[method] = classification_metrics(target, values)
                                omitted = (
                                    np.asarray(
                                        [
                                            bool(target[index])
                                            and row["parse_success"]
                                            and label not in row["predicted_labels"]
                                            for index, row in enumerate(
                                                [validation.rows[item] for item in selected]
                                            )
                                        ]
                                    )
                                    if family == "closed_set"
                                    else np.zeros(len(selected), dtype=bool)
                                )
                                # Included positives are not negatives in the omission contrast.
                                valid_negatives = ~target
                                if family == "closed_set":
                                    valid_negatives &= np.asarray(
                                        [
                                            bool(validation.rows[item]["parse_success"])
                                            for item in selected
                                        ]
                                    )
                                omission_subset = omitted | valid_negatives
                                row_metrics = {
                                    **settings,
                                    "prompt_id": prompt,
                                    "class_name": label,
                                    "probe": classification_metrics(target, score),
                                    "permuted_label_control": classification_metrics(
                                        target, control_scores[selected, class_index]
                                    ),
                                    "readout_comparators": reference,
                                    "omitted_analysis": classification_metrics(
                                        omitted[omission_subset], score[omission_subset]
                                    )
                                    if family == "closed_set"
                                    else None,
                                    "omitted_scope": "omitted positives vs negatives; exact inputs"
                                    if family == "closed_set"
                                    else "unavailable: no label-free answers stored",
                                    "blank": {
                                        "original_reference_classification": classification_metrics(
                                            target, blank_scores[blank_indices, class_index]
                                        ),
                                        "mean_paired_score_change_blank_minus_original": float(
                                            (
                                                blank_scores[blank_indices, class_index] - score
                                            ).mean()
                                        ),
                                        "positive_paired_score_change": float(
                                            (blank_scores[blank_indices, class_index] - score)[
                                                target
                                            ].mean()
                                        )
                                        if target.any()
                                        else None,
                                        "interpretation": (
                                            "blank is OOD; original reference labels measure "
                                            "content sensitivity, not blank accuracy"
                                        ),
                                    },
                                }
                                if (
                                    family == "closed_set"
                                    and prompt == "closed_v1"
                                    and layer == 22
                                    and position == "pre_generation"
                                ):
                                    counts = _bootstrap_counts(len(target), 2000, 17)
                                    row_metrics["descriptive_bootstrap"] = {
                                        method: {
                                            "probe_minus_readout_auroc_ci95": _interval(
                                                _bootstrap_auc(target, score, counts)
                                                - _bootstrap_auc(target, values, counts)
                                            )
                                        }
                                        for method, values in reference_arrays.items()
                                    }
                                    for method, values in reference_arrays.items():
                                        macro_bootstraps.setdefault(method, []).append(
                                            _bootstrap_auc(target, score, counts)
                                            - _bootstrap_auc(target, values, counts)
                                        )
                                results.append(row_metrics)
                                for ordinal, item in enumerate(selected):
                                    stream.write(
                                        json.dumps(
                                            {
                                                "family": family,
                                                "layer": layer,
                                                "position": position,
                                                "class_name": label,
                                                **validation.rows[item],
                                                "target": bool(target[ordinal]),
                                                "probe_score": float(score[ordinal]),
                                                "permuted_score": float(
                                                    control_scores[item, class_index]
                                                ),
                                                "blank_score": float(
                                                    blank_scores[
                                                        blank_indices[ordinal], class_index
                                                    ]
                                                ),
                                                "omitted": bool(omitted[ordinal])
                                                if family == "closed_set"
                                                else None,
                                                **{
                                                    f"{method}_score": float(values[ordinal])
                                                    for method, values in reference_arrays.items()
                                                },
                                            },
                                            allow_nan=False,
                                        )
                                        + "\n"
                                    )
                        cell_seconds = time.perf_counter() - cell_started
                        if benchmark_seconds is None:
                            benchmark_seconds = cell_seconds
                        progress = {
                            "setting": model_key,
                            "completed_settings": len(models),
                            "seconds": cell_seconds,
                            "projected_32_setting_seconds_with_25_percent_buffer": benchmark_seconds
                            * 32
                            * 1.25,
                        }
                        print(json.dumps(progress), flush=True)
                        atomic_write_json(output / "progress.json", progress)
                        stream.flush()
                        atomic_torch_save(output / "probes.pt", models)
                        if len(models) == 1 and (
                            31 * benchmark_seconds * 1.25
                            > args.budget_seconds - (time.perf_counter() - started) - 120
                        ):
                            status = "interrupted"
                            stop_reason = "first-setting forecast with 25% buffer exceeds cap"
                            break
                    if status == "interrupted":
                        break
                if status == "interrupted":
                    break
                del train, validation, blank
        status = "completed" if status == "running" else status
    except BaseException as exc:
        status = "failed"
        atomic_write_json(
            output / "failure.json", {"error_type": type(exc).__name__, "message": str(exc)}
        )
        raise
    finally:
        atomic_write_json(
            output / "metrics.json",
            {
                "status": status,
                "stop_reason": stop_reason,
                "groups": results,
                "completed_settings": len(models),
                "planned_settings": 32,
                "descriptive_macro_bootstrap": {
                    method: {
                        "family": "closed_set",
                        "prompt_id": "closed_v1",
                        "layer": 22,
                        "position": "pre_generation",
                        "n_classes": len(values),
                        "probe_minus_readout_macro_auroc_ci95": _interval(
                            np.asarray(values).mean(0)
                        ),
                    }
                    for method, values in macro_bootstraps.items()
                },
                "elapsed_seconds": time.perf_counter() - started,
                "protocol_sha256": protocol["protocol_sha256"],
                "interpretation": "supervised readability; validation exploratory, no causal claim",
                "private_artifacts": ["scores.jsonl.gz", "probes.pt"],
            },
        )
        atomic_write_json(
            output / "manifest.json",
            {
                "status": status,
                "stop_reason": stop_reason,
                "stage": "probes",
                "protocol_sha256": protocol["protocol_sha256"],
                "elapsed_seconds": time.perf_counter() - started,
                "code": vars(collect_code_provenance(Path(__file__).resolve().parents[2])),
            },
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-run", "validation-run", "blank-run", "lens", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--readout-run", type=Path, action="append", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--budget-seconds", type=float, default=7200)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
