"""Frozen omission eligibility, calibration, and matched A12 policy metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .analysis import _bootstrap_counts, _interval
from .data.cardd import EXPECTED_DAMAGE_CLASSES
from .experiments import SEED
from .followup_probes import classification_metrics

LAMP = "lamp broken"
LAMP_INDEX = EXPECTED_DAMAGE_CLASSES.index(LAMP)
MIN_FIRED = 20
PRECISION_FLOOR = 0.80
RESAMPLES = 2000
Prediction = list[str] | None
Array = np.ndarray[Any, Any]


def eligible_omissions(baseline: Sequence[Prediction]) -> Array:
    # None is an invalid decode. An empty parsed list is a valid omission.
    return np.array([labels is not None and LAMP not in labels for labels in baseline], dtype=bool)


def calibrate(target: Array, scores: Array) -> tuple[float | None, list[dict[str, Any]]]:
    """Sweep tied logits as one block. Maximize recall, then use the higher threshold."""
    if target.ndim != 1 or target.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("calibration needs one finite logit per eligible omission")
    positives = int(target.sum())
    curve = []
    best, threshold = -1, None
    for level in sorted(set(scores.tolist()), reverse=True):
        fired = scores >= level
        n = int(fired.sum())
        tp = int((fired & target).sum())
        qualifies = n >= MIN_FIRED and tp / n >= PRECISION_FLOOR
        curve.append(
            {
                "threshold": level,
                "fired": n,
                "fired_annotated": tp,
                "precision": tp / n,
                "recall": tp / positives if positives else None,
                "coverage": n / len(scores),
                "qualifies": qualifies,
            }
        )
        if qualifies and tp > best:
            best, threshold = tp, level
    return threshold, curve


def direct_add(
    baseline: Sequence[Prediction], scores: Array, threshold: float | None
) -> tuple[list[Prediction], Array]:
    """Apply the frozen gate without access to annotations."""
    if scores.shape != (len(baseline),) or not np.isfinite(scores).all():
        raise ValueError("one finite logit per baseline is required")
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError("gate threshold must be finite")
    eligible = eligible_omissions(baseline)
    fired = eligible & (scores >= threshold) if threshold is not None else np.zeros_like(eligible)
    return [
        labels + [LAMP] if fire and labels is not None else labels
        for labels, fire in zip(baseline, fired, strict=True)
    ], fired


def label_matrix(labels: Sequence[Prediction]) -> Array:
    return np.array(
        [[label in (row or ()) for label in EXPECTED_DAMAGE_CLASSES] for row in labels],
        dtype=bool,
    ).reshape(len(labels), len(EXPECTED_DAMAGE_CLASSES))


def _ratio(num: Array, denom: Array, *, empty: float = np.nan) -> Array:
    values: Array = np.divide(
        num, denom, out=np.full(num.shape, empty, dtype=float), where=denom != 0
    )
    return values


def _estimate(values: Array) -> dict[str, Any]:
    if not np.isfinite(values[0]):
        return {"value": None, "ci95": None}
    return {"value": float(values[0]), "ci95": _interval(values[1:])}


def paired_report(
    truth: Array,
    baseline: Sequence[Prediction],
    scores: Array,
    groups: list[str],
    threshold: float | None,
    pilot: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compare both policies on every photo using the same bootstrap group draws."""
    changed, fired = direct_add(baseline, scores, threshold)
    if truth.shape != (len(baseline), len(EXPECTED_DAMAGE_CLASSES)) or len(groups) != len(baseline):
        raise ValueError("paired policies require the same photo inventory and annotation matrix")
    unique, group_index = np.unique(groups, return_inverse=True)
    counts = _bootstrap_counts(len(unique), RESAMPLES, SEED)[:, group_index]
    weights = np.vstack((np.ones(len(baseline)), counts))
    valid = np.array([row is not None for row in baseline], dtype=bool)
    eligible = eligible_omissions(baseline)
    annotated = truth[:, LAMP_INDEX]
    positive, negative = eligible & annotated, eligible & ~annotated
    base_labels, add_labels = label_matrix(baseline), label_matrix(changed)

    def policy(predicted: Array) -> dict[str, Array]:
        tp = weights @ (truth & predicted)
        actual, reported = weights @ truth, weights @ predicted
        return {
            "lamp_precision": _ratio(tp[:, LAMP_INDEX], reported[:, LAMP_INDEX]),
            "lamp_recall": _ratio(tp[:, LAMP_INDEX], actual[:, LAMP_INDEX]),
            "micro_f1": _ratio(2 * tp.sum(axis=1), (actual + reported).sum(axis=1)),
            "macro_f1": _ratio(2 * tp, actual + reported, empty=0).mean(axis=1),
            "exact_match": _ratio(
                weights @ (valid & (truth == predicted).all(axis=1)), weights.sum(axis=1)
            ),
        }

    original, corrected = policy(base_labels), policy(add_labels)
    nonlamp = np.arange(len(EXPECTED_DAMAGE_CLASSES)) != LAMP_INDEX
    recovered, introduced = fired & annotated, fired & ~annotated
    by_policy = {
        "baseline": base_labels[:, LAMP_INDEX],
        "direct_add": add_labels[:, LAMP_INDEX],
    }
    report = {
        "n_photos": len(baseline),
        "n_photo_byte_groups": len(unique),
        "invalid_outputs": int((~valid).sum()),
        "baseline_reports_lamp": int(base_labels[:, LAMP_INDEX].sum()),
        "valid_omissions": int(eligible.sum()),
        "annotated_positive_photos": int(annotated.sum()),
        "annotation_negative_photos": int((~annotated).sum()),
        "annotated_positive_omissions": int(positive.sum()),
        "annotation_negative_omissions": int(negative.sum()),
        "eligible_discrimination": classification_metrics(annotated[eligible], scores[eligible]),
        "gate": {
            "threshold": threshold,
            "fired": int(fired.sum()),
            "annotated_recoveries": int(recovered.sum()),
            "annotation_negative_additions": int(introduced.sum()),
            "precision": _estimate(_ratio(weights @ recovered, weights @ fired)),
            "omission_recall": _estimate(_ratio(weights @ recovered, weights @ positive)),
            "annotation_negative_addition_rate": _estimate(
                _ratio(weights @ introduced, weights @ negative)
            ),
            "eligible_coverage": _estimate(_ratio(weights @ fired, weights @ eligible)),
            "intervention_frequency": _estimate(_ratio(weights @ fired, weights.sum(axis=1))),
        },
        "lamp_reports_by_policy": {
            arm: {
                "annotated": int((mask & annotated).sum()),
                "unannotated": int((mask & ~annotated).sum()),
            }
            for arm, mask in by_policy.items()
        },
        "correct_nonlamp_labels_lost": int((base_labels & truth & ~add_labels)[:, nonlamp].sum()),
        "new_unannotated_nonlamp_labels": int(
            (add_labels & ~base_labels & ~truth)[:, nonlamp].sum()
        ),
        "paired_metrics": {
            metric: {
                "baseline": _estimate(values),
                "direct_add": _estimate(corrected[metric]),
                "direct_add_minus_baseline": _estimate(corrected[metric] - values),
            }
            for metric, values in original.items()
        },
    }
    if pilot is not None:
        subset = np.asarray(pilot, dtype=bool)
        n_positive, n_negative = int((subset & recovered).sum()), int((subset & introduced).sum())
        report["frozen_steering_subset"] = {
            "photos": int(subset.sum()),
            "annotated_positive_photos": int((subset & annotated).sum()),
            "annotation_negative_photos": int((subset & ~annotated).sum()),
            "valid_omissions": int((subset & eligible).sum()),
            "invalid_outputs": int((subset & ~valid).sum()),
            "gated_annotated_omissions": n_positive,
            "gated_annotation_negative_suggestions": n_negative,
            "meets_support_minima": n_positive >= 10 and n_negative >= 5,
        }
    return report
