"""Unit tests for Stage 2f's pure aggregation logic."""

from __future__ import annotations

from members.alex_wu.experiments.stage2f_joint_source_direction import (
    JointSourceTrial,
    aggregate_joint_source_trials,
)


def test_aggregate_joint_source_trials_computes_rates_per_class_and_layer() -> None:
    trials = [
        JointSourceTrial(
            source_class="glass shatter",
            layer=32,
            target_class="dent",
            succeeded=True,
            partial_succeeded=True,
        ),
        JointSourceTrial(
            source_class="glass shatter",
            layer=32,
            target_class="scratch",
            succeeded=False,
            partial_succeeded=True,
        ),
        JointSourceTrial(
            source_class="lamp broken",
            layer=34,
            target_class="crack",
            succeeded=False,
            partial_succeeded=False,
        ),
    ]
    result = aggregate_joint_source_trials(trials, ["glass shatter", "lamp broken"], [32, 34])
    assert result["glass shatter"]["32"] == {
        "total": 2,
        "success_rate": 0.5,
        "partial_success_rate": 1.0,
    }
    assert result["glass shatter"]["34"] == {
        "total": 0,
        "success_rate": 0.0,
        "partial_success_rate": 0.0,
    }
    assert result["lamp broken"]["34"] == {
        "total": 1,
        "success_rate": 0.0,
        "partial_success_rate": 0.0,
    }


def test_aggregate_joint_source_trials_zero_trials_is_zero_not_division_error() -> None:
    result = aggregate_joint_source_trials([], ["tire flat"], [32])
    assert result["tire flat"]["32"] == {
        "total": 0,
        "success_rate": 0.0,
        "partial_success_rate": 0.0,
    }
