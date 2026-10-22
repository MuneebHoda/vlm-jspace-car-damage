"""Stage 4b: damage-region localization, expanded. Same method as
stage4a_damage_localization.py, rerun bigger and steadier -- mirrors this
project's own stage3a -> stage3c precedent (same method, larger sample,
a new file rather than editing the pilot in place). Two changes from the
pilot: 5 random control-region draws averaged per image instead of 1
(stage4a's own plan named this as an accepted limitation), and 10 images
per class instead of 5, now that the method's correctness is validated.
glass shatter gets no special-casing -- stage4a's real run already
scanned its full candidate pool and found only 1 image where a
non-overlapping control placement exists at all, a structural property
of that class's annotations, not a sampling-depth problem; this stage
reruns the identical method on it and reports whatever results. Layer
scope stays at 34 only. Runs on Colab or locally.
"""

from __future__ import annotations


def average_control_region_deltas(
    baseline: dict[int, float], control_draws: list[dict[int, float]]
) -> dict[int, float]:
    """For each neuron in `baseline`, the mean |delta| across several
    independent random control-region draws (instead of stage4a's single
    draw), which cuts the noise one unlucky random placement would add.
    0.0 for every neuron if `control_draws` is empty, same empty-input
    convention as summarize_localization_comparison."""
    return {
        neuron: (
            sum(abs(draw[neuron] - baseline_value) for draw in control_draws) / len(control_draws)
            if control_draws
            else 0.0
        )
        for neuron, baseline_value in baseline.items()
    }
