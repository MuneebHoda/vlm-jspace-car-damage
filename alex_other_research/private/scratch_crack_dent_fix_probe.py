"""Recon spike (not a project stage, no TDD needed): the reverse direction
from scratch_confusion_neuron_probe.py. That script showed closing specific
neurons can BREAK an already-correct crack prediction into dent. This
script asks the opposite, more useful question: on the 23 images that are
truly crack but already wrongly predicted dent (confusion_matrix_results.json,
true_class=='crack' and predicted_class=='dent'), can closing neurons push
the prediction back to crack?

Two conditions, tested separately per image (not combined -- keeping this
first pass small per the 2026-11-18 chat discussion):
  A) close dent-supportive neurons: live gradient-rank this image's top-20
     neurons for DENT, keep the ones with delta_dent > 0 (closing them
     weakens dent), sweep them closed biggest-|delta| first until crack
     becomes the true 6-class argmax (or candidates run out).
  B) close crack-inhibitory neurons: same live gradient-rank but for CRACK,
     keep the ones with delta_crack < 0 (closing them actually HELPS
     crack -- the mirror image of scratch_confusion_neuron_probe.py's
     "promoting" filter, which kept delta_crack > 0), sweep the same way.

No random control in this pass -- the point right now is just "does either
direction work at all, and if so how often," not yet a rigorous
specific-vs-random comparison. Add one later if either condition looks
promising.

Reuses web_application/model_backend.py's LocalQwenBackend and web_application/datasets.py's
CarDDDataset directly (the tool's own ablation/ranking code), rather than
reimplementing the same hook logic a third time in this project.

Usage:
    uv run python -m alex_other_research.private.scratch_crack_dent_fix_probe
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from web_application.datasets import DEFAULT_DATASET
from web_application.model_backend import DEFAULT_LAYER, LocalQwenBackend, NeuronScore

MAX_CANDIDATES = 20  # matches scratch_confusion_neuron_probe.py's own top-20 pool

# True class crack, predicted dent at baseline -- from confusion_matrix_results.json's
# records, true_class=='crack' and predicted_class=='dent' (23 of crack's 65 images).
WRONG_CRACK_IMAGES: tuple[str, ...] = (
    "validation:149",
    "validation:157",
    "validation:241",
    "validation:784",
    "validation:2172",
    "validation:130",
    "train:884",
    "train:3757",
    "train:2551",
    "train:1239",
    "validation:3447",
    "train:359",
    "train:1712",
    "train:2566",
    "train:391",
    "train:510",
    "train:3037",
    "train:991",
    "train:1919",
    "train:1514",
    "train:2952",
    "test:3994",
    "train:1973",
)

RESULTS_PATH = (
    Path(__file__).parent.parent / "experiments" / "results" / "crack_dent_fix_probe_results.json"
)


def sweep_to_crack(
    backend: LocalQwenBackend, prepared: object, candidates: list[NeuronScore]
) -> tuple[int | None, list[int] | None, dict[str, float] | None]:
    """Closes `candidates` one at a time (already sorted, biggest effect
    first) until crack is the true 6-class argmax. Returns
    (crossover_k, closed_neuron_ids, logprobs_at_crossover), or
    (None, None, None) if crack never wins even after closing all of them.
    """
    for k in range(1, len(candidates) + 1):
        selected = [c.neuron_id for c in candidates[:k]]
        logprobs = backend.predict_prepared(prepared, closed_neurons={DEFAULT_LAYER: selected})  # type: ignore[arg-type]
        top = max(logprobs, key=lambda c: logprobs[c])
        if top == "crack":
            return k, selected, logprobs
    return None, None, None


def main() -> int:
    t_start = time.time()
    backend = LocalQwenBackend()
    results: list[dict] = []

    for idx, identity in enumerate(WRONG_CRACK_IMAGES, start=1):
        image = DEFAULT_DATASET.load_image(identity)
        prepared = backend.prepare(image)
        baseline = backend.predict_prepared(prepared)
        baseline_top = max(baseline, key=lambda c: baseline[c])

        if baseline_top != "dent":
            print(
                f"[{idx}/{len(WRONG_CRACK_IMAGES)}] {identity}: baseline was {baseline_top!r}, not 'dent' -- doesn't reproduce the confusion-matrix record, skipping"
            )
            results.append(
                {
                    "identity": identity,
                    "skipped_reason": f"baseline was {baseline_top!r}, not 'dent'",
                }
            )
            continue

        dent_ranked = backend.rank_neurons(
            image, target_class="dent", layer=DEFAULT_LAYER, top_k=MAX_CANDIDATES
        )
        dent_supportive = sorted((n for n in dent_ranked if n.delta > 0), key=lambda n: -n.delta)
        k_a, closed_a, logprobs_a = sweep_to_crack(backend, prepared, dent_supportive)

        crack_ranked = backend.rank_neurons(
            image, target_class="crack", layer=DEFAULT_LAYER, top_k=MAX_CANDIDATES
        )
        crack_inhibitory = sorted((n for n in crack_ranked if n.delta < 0), key=lambda n: n.delta)
        k_b, closed_b, logprobs_b = sweep_to_crack(backend, prepared, crack_inhibitory)

        print(
            f"[{idx}/{len(WRONG_CRACK_IMAGES)}] {identity}: "
            f"A(close dent-supportive, {len(dent_supportive)} candidates) = {'fixed at k=' + str(k_a) if k_a else 'no fix'}, "
            f"B(close crack-inhibitory, {len(crack_inhibitory)} candidates) = {'fixed at k=' + str(k_b) if k_b else 'no fix'}"
        )

        results.append(
            {
                "identity": identity,
                "baseline_logprobs": baseline,
                "condition_a_close_dent_supportive": {
                    "n_candidates": len(dent_supportive),
                    "candidate_neuron_ids": [n.neuron_id for n in dent_supportive],
                    "crossover_k": k_a,
                    "closed_neuron_ids": closed_a,
                    "logprobs_at_crossover": logprobs_a,
                    "fixed": k_a is not None,
                },
                "condition_b_close_crack_inhibitory": {
                    "n_candidates": len(crack_inhibitory),
                    "candidate_neuron_ids": [n.neuron_id for n in crack_inhibitory],
                    "crossover_k": k_b,
                    "closed_neuron_ids": closed_b,
                    "logprobs_at_crossover": logprobs_b,
                    "fixed": k_b is not None,
                },
            }
        )

        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w") as f:
            json.dump({"_partial": True, "results": results}, f, indent=2, sort_keys=True)

    n_testable = sum(1 for r in results if "skipped_reason" not in r)
    n_fixed_a = sum(
        1 for r in results if r.get("condition_a_close_dent_supportive", {}).get("fixed")
    )
    n_fixed_b = sum(
        1 for r in results if r.get("condition_b_close_crack_inhibitory", {}).get("fixed")
    )

    print(f"\n{n_fixed_a}/{n_testable} fixed by closing dent-supportive neurons")
    print(f"{n_fixed_b}/{n_testable} fixed by closing crack-inhibitory neurons")

    summary = {
        "results": results,
        "note": "two separate conditions, not combined; no random control in this pass",
        "_meta": {
            "n_total": len(WRONG_CRACK_IMAGES),
            "n_testable": n_testable,
            "n_fixed_condition_a_dent_supportive": n_fixed_a,
            "n_fixed_condition_b_crack_inhibitory": n_fixed_b,
            "max_candidates": MAX_CANDIDATES,
            "total_wall_clock_seconds": time.time() - t_start,
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"\nwrote {RESULTS_PATH}")
    print(f"total wall clock: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
