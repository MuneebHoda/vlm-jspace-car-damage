"""Recon spike (not a project stage, no TDD needed): does closing the
neuron-9379-crack-dent-fix set (web_application/neuron_sets/neuron-9379-crack-dent-fix.json
-- closing neuron 9379 alone fixed 20/23 and 21/23 wrongly-dent-classified
crack images, 2026-11-19) cost accuracy anywhere else? The Batch Validation
tab answers this live, but at a scale big enough to compare directly
against the established 390-image confusion-matrix baseline
(confusion_matrix_results.json: 65 images/class, overall 68.5%, crack
44.6%, dent 83.1%, glass shatter 100%, lamp broken 10.8%, scratch 78.5%,
tire flat 93.8%) it would run for hours in one blocking HTTP request.

Reuses the EXACT 390 identities from that baseline file -- not a fresh
random sample -- so "before" and "after" are directly comparable to
numbers already in the report, and the before side doesn't need
recomputing at all (it's already on disk): this run only has to do ONE
model call per image (closing the neuron set), not five. No random-neuron
control this pass -- the point of this run is the real-world effect size
at full scale, not re-establishing causal specificity, which the smaller
fix-probe spike and the Batch Validation tab's random control already did
for this exact neuron set.

Writes the full per-image record (true class, baseline predicted class,
all 6 classes' after-closure logprobs, after predicted class, whether the
prediction flipped) for every one of the 390 images, not just the
aggregate accuracy, and writes partial results after every class so a
Colab disconnect loses at most the class in progress.

Reuses web_application/model_backend.py's LocalQwenBackend, web_application/datasets.py's
CarDDDataset, and web_application/neuron_sets.py's library (loads the real
neuron-9379-crack-dent-fix set instead of hardcoding its neuron IDs a
second time) -- the same already-reviewed primitives the Batch Validation
tab itself calls, not a reimplementation.

Usage:
    uv run python -m alex_other_research.private.scratch_batch_accuracy_overnight
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from web_application.datasets import DEFAULT_DATASET
from web_application.model_backend import CLASSES, DEFAULT_LAYER, LocalQwenBackend
from web_application.neuron_sets import list_neuron_sets

SET_SLUG = "neuron-9379-crack-dent-fix"

BASELINE_RESULTS_PATH = (
    Path(__file__).parent.parent / "experiments" / "results" / "confusion_matrix_results.json"
)
RESULTS_PATH = (
    Path(__file__).parent.parent
    / "experiments"
    / "results"
    / "batch_accuracy_overnight_results.json"
)


def load_baseline_by_class() -> dict[str, list[dict]]:
    """Groups confusion_matrix_results.json's 390 records by true_class.
    This IS the baseline -- predicted_class there already tells us
    before_correct, no model call needed to reproduce it.
    """
    data = json.loads(BASELINE_RESULTS_PATH.read_text())
    by_class: dict[str, list[dict]] = {c: [] for c in CLASSES}
    for record in data["records"]:
        by_class[record["true_class"]].append(record)
    return by_class


def main() -> int:
    t_start = time.time()

    sets = {s.slug: s for s in list_neuron_sets()}
    if SET_SLUG not in sets:
        print(
            f"no neuron set named {SET_SLUG!r} found in web_application/neuron_sets/ -- run the tab or re-pull the branch"
        )
        return 1
    neuron_set = sets[SET_SLUG]
    neuron_ids = neuron_set.neuron_ids
    print(f"using set {neuron_set.name!r}: neuron_ids={neuron_ids}, layer={neuron_set.layer}")

    baseline_by_class = load_baseline_by_class()
    closed = {DEFAULT_LAYER: neuron_ids}

    backend = LocalQwenBackend()

    classes: dict[str, dict] = {}
    total_n = total_before = total_after = 0

    for cls_idx, cls in enumerate(CLASSES, start=1):
        records = baseline_by_class[cls]
        n = len(records)
        n_before = n_after = 0
        per_image = []

        for img_idx, record in enumerate(records, start=1):
            identity = record["identity"]
            before_predicted = record["predicted_class"]
            before_correct = before_predicted == cls
            n_before += int(before_correct)

            image = DEFAULT_DATASET.load_image(identity)
            prepared = backend.prepare(image)
            after_logprobs = backend.predict_prepared(prepared, closed_neurons=closed)
            after_top = max(after_logprobs, key=lambda c: after_logprobs[c])
            after_correct = after_top == cls
            n_after += int(after_correct)

            per_image.append(
                {
                    "identity": identity,
                    "before_predicted_class": before_predicted,
                    "before_correct": before_correct,
                    "after_logprobs": after_logprobs,
                    "after_predicted_class": after_top,
                    "after_correct": after_correct,
                    "flipped": before_predicted != after_top,
                }
            )

            print(
                f"[{cls} {img_idx}/{n}] {identity}: before={'correct' if before_correct else before_predicted}, after={'correct' if after_correct else after_top}"
            )

        classes[cls] = {
            "sample_size": n,
            "accuracy_before": n_before / n if n else None,
            "accuracy_after": n_after / n if n else None,
            "per_image": per_image,
        }
        total_n += n
        total_before += n_before
        total_after += n_after

        print(
            f"[{cls_idx}/{len(CLASSES)}] {cls}: before={classes[cls]['accuracy_before']}, after={classes[cls]['accuracy_after']}"
        )

        # Partial write after every class -- a Colab disconnect loses at
        # most the class in progress, matching scratch_crack_dent_fix_probe.py's
        # incremental-write discipline after the earlier lost-runtime incident.
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w") as f:
            json.dump({"_partial": True, "classes": classes}, f, indent=2, sort_keys=True)

        # Also dump this class's full result (every per-image record, not
        # just the summary line above) straight to stdout. If the final
        # download cell fails, this printed block is still recoverable by
        # copying it out of the Colab console -- same reasoning as the
        # incremental file write, just surviving the case where the VM's
        # disk is what's lost, not just the connection to it.
        print(f"=== COPY-IF-DOWNLOAD-FAILS: {cls} full result JSON (start) ===")
        print(json.dumps({cls: classes[cls]}, indent=2, sort_keys=True))
        print(f"=== COPY-IF-DOWNLOAD-FAILS: {cls} full result JSON (end) ===")

    overall = {
        "total_images": total_n,
        "accuracy_before": total_before / total_n if total_n else None,
        "accuracy_after": total_after / total_n if total_n else None,
    }
    print(
        f"\noverall: before={overall['accuracy_before']}, after={overall['accuracy_after']} (n={overall['total_images']})"
    )

    summary = {
        "neuron_set_slug": SET_SLUG,
        "neuron_ids": neuron_ids,
        "layer": neuron_set.layer,
        "baseline_source": str(BASELINE_RESULTS_PATH),
        "note": "before = confusion_matrix_results.json's own predictions on these exact 390 images, not recomputed; after = same images with the neuron set closed; no random-neuron control this pass (see module docstring)",
        "classes": classes,
        "overall": overall,
        "total_wall_clock_seconds": time.time() - t_start,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    # The per-class blocks above already printed every per_image record once
    # each; this is just the metadata+overall wrapper around them, printed
    # separately so copying this and all six class blocks together
    # reconstructs the exact file this script would have written.
    print("=== COPY-IF-DOWNLOAD-FAILS: top-level metadata + overall (start) ===")
    print(
        json.dumps({k: v for k, v in summary.items() if k != "classes"}, indent=2, sort_keys=True)
    )
    print("=== COPY-IF-DOWNLOAD-FAILS: top-level metadata + overall (end) ===")
    print(f"\nwrote {RESULTS_PATH}")
    print(f"total wall clock: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
