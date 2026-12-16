"""Unit tests for Stage 2g's pure aggregation logic."""

from __future__ import annotations

from members.alex_wu.experiments.stage2g_target_injection_sweep import (
    TargetSweepTrial,
    aggregate_target_sweep,
)


def test_aggregate_target_sweep_computes_rates_per_layer_and_magnitude() -> None:
    trials = [
        TargetSweepTrial(
            source_class="dent",
            layer=32,
            target_class="lamp broken",
            magnitude=1.0,
            succeeded=True,
            partial_succeeded=True,
        ),
        TargetSweepTrial(
            source_class="scratch",
            layer=32,
            target_class="tire flat",
            magnitude=1.0,
            succeeded=False,
            partial_succeeded=True,
        ),
        TargetSweepTrial(
            source_class="dent",
            layer=32,
            target_class="glass shatter",
            magnitude=2.0,
            succeeded=True,
            partial_succeeded=False,
        ),
    ]
    result = aggregate_target_sweep(trials, [32], [1.0, 2.0])
    assert result["32"]["1.0"] == {"total": 2, "success_rate": 0.5, "partial_success_rate": 1.0}
    assert result["32"]["2.0"] == {"total": 1, "success_rate": 1.0, "partial_success_rate": 0.0}


def test_aggregate_target_sweep_zero_trials_is_zero_not_division_error() -> None:
    result = aggregate_target_sweep([], [32], [1.0])
    assert result["32"]["1.0"] == {"total": 0, "success_rate": 0.0, "partial_success_rate": 0.0}
