"""Recon spike (not a project stage, no TDD needed): does closing the
neuron-9379-crack-dent-fix set (tool/neuron_sets/neuron-9379-crack-dent-fix.json
-- closing neuron 9379 alone fixed 20/23 and 21/23 wrongly-dent-classified
crack images, 2026-11-19) cost accuracy anywhere else? The Batch Validation
tab answers this exact question live, one request, but at the sample size
this needs (meaningful per class, not the tab's smoke-test sample_size=1)
it would run for hours -- too long for one blocking HTTP request, and
Alex's own machine, not a hosted one, so closing the laptop would pause it
(unlike Colab). This script does the same computation standalone, writing
partial results after every class so a Colab disconnect loses at most one
class's worth of work.

Reuses tool/model_backend.py's LocalQwenBackend, tool/datasets.py's
CarDDDataset, and tool/neuron_sets.py's library (loads the real
neuron-9379-crack-dent-fix set instead of hardcoding its neuron IDs a
second time) -- the same already-reviewed primitives the Batch Validation
tab itself calls, not a reimplementation.

Usage:
    uv run python -m members.alex_wu.private.scratch_batch_accuracy_overnight
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from tool.datasets import DEFAULT_DATASET
from tool.model_backend import (
    BATCH_RANDOM_SEED,
    CLASSES,
    DEFAULT_LAYER,
    N_RANDOM_DRAWS,
    LocalQwenBackend,
    sample_random_neuron_ids,
)
from tool.neuron_sets import list_neuron_sets

SET_SLUG = "neuron-9379-crack-dent-fix"
SAMPLE_SIZE = 30  # per class; pool_for_class caps to the actual pool if smaller (crack/lamp broken are the smallest)

RESULTS_PATH = (
    Path(__file__).parent.parent / "experiments" / "results" / "batch_accuracy_overnight_results.json"
)


def main() -> int:
    t_start = time.time()

    sets = {s.slug: s for s in list_neuron_sets()}
    if SET_SLUG not in sets:
        print(f"no neuron set named {SET_SLUG!r} found in tool/neuron_sets/ -- run the tab or re-pull the branch")
        return 1
    neuron_set = sets[SET_SLUG]
    neuron_ids = neuron_set.neuron_ids
    print(f"using set {neuron_set.name!r}: neuron_ids={neuron_ids}, layer={neuron_set.layer}")

    backend = LocalQwenBackend()
    closed = {DEFAULT_LAYER: neuron_ids}
    exclude = set(neuron_ids)
    rng = random.Random(BATCH_RANDOM_SEED)

    classes: dict[str, dict] = {}
    total_n = total_before = total_after = total_random = 0

    for cls_idx, cls in enumerate(CLASSES, start=1):
        identities = DEFAULT_DATASET.pool_for_class(cls, SAMPLE_SIZE)
        n = len(identities)
        n_before = n_after = n_random = 0

        for img_idx, identity in enumerate(identities, start=1):
            image = DEFAULT_DATASET.load_image(identity)
            prepared = backend.prepare(image)

            before = backend.predict_prepared(prepared)
            if max(before, key=lambda c: before[c]) == cls:
                n_before += 1

            after = backend.predict_prepared(prepared, closed_neurons=closed)
            if max(after, key=lambda c: after[c]) == cls:
                n_after += 1

            for _ in range(N_RANDOM_DRAWS):
                random_set = sample_random_neuron_ids(rng, exclude, len(neuron_ids))
                random_logprobs = backend.predict_prepared(prepared, closed_neurons={DEFAULT_LAYER: random_set})
                if max(random_logprobs, key=lambda c: random_logprobs[c]) == cls:
                    n_random += 1

            print(f"[{cls} {img_idx}/{n}] {identity}: before={'correct' if max(before, key=lambda c: before[c]) == cls else 'wrong'}, after={'correct' if max(after, key=lambda c: after[c]) == cls else 'wrong'}")

        classes[cls] = (
            {"sample_size": 0, "accuracy_before": None, "accuracy_after": None, "random_control_accuracy": None}
            if n == 0
            else {
                "sample_size": n,
                "accuracy_before": n_before / n,
                "accuracy_after": n_after / n,
                "random_control_accuracy": n_random / (n * N_RANDOM_DRAWS),
            }
        )
        total_n += n
        total_before += n_before
        total_after += n_after
        total_random += n_random

        print(f"[{cls_idx}/{len(CLASSES)}] {cls}: before={classes[cls]['accuracy_before']}, after={classes[cls]['accuracy_after']}, random={classes[cls]['random_control_accuracy']}")

        # Partial write after every class -- a Colab disconnect loses at
        # most the class in progress, matching scratch_crack_dent_fix_probe.py's
        # incremental-write discipline after the earlier lost-runtime incident.
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w") as f:
            json.dump({"_partial": True, "classes": classes}, f, indent=2, sort_keys=True)

    overall = (
        {
            "total_images": total_n,
            "accuracy_before": total_before / total_n,
            "accuracy_after": total_after / total_n,
            "random_control_accuracy": total_random / (total_n * N_RANDOM_DRAWS),
        }
        if total_n > 0
        else {"total_images": 0, "accuracy_before": None, "accuracy_after": None, "random_control_accuracy": None}
    )

    print(f"\noverall: before={overall['accuracy_before']}, after={overall['accuracy_after']}, random={overall['random_control_accuracy']} (n={overall['total_images']})")

    summary = {
        "neuron_set_slug": SET_SLUG,
        "neuron_ids": neuron_ids,
        "layer": neuron_set.layer,
        "sample_size_requested": SAMPLE_SIZE,
        "classes": classes,
        "overall": overall,
        "total_wall_clock_seconds": time.time() - t_start,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"\nwrote {RESULTS_PATH}")
    print(f"total wall clock: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
