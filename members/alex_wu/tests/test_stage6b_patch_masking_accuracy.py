"""Tests for the pure, GPU-free primitives in
stage6b_patch_masking_accuracy.py. GPU-touching main() orchestration is
verified manually against a real model/image instead, matching every
prior stage's convention."""

from members.alex_wu.experiments.stage6b_patch_masking_accuracy import (
    classify_prediction_shift,
)


def test_classify_prediction_shift_unchanged():
    assert (
        classify_prediction_shift(
            baseline_predicted="dent", masked_predicted="dent", true_class="dent"
        )
        == "unchanged"
    )


def test_classify_prediction_shift_changed_to_correct():
    assert (
        classify_prediction_shift(
            baseline_predicted="scratch", masked_predicted="dent", true_class="dent"
        )
        == "changed_to_correct"
    )


def test_classify_prediction_shift_changed_to_incorrect():
    assert (
        classify_prediction_shift(
            baseline_predicted="dent", masked_predicted="scratch", true_class="dent"
        )
        == "changed_to_incorrect"
    )


def test_classify_prediction_shift_changed_other_between_two_wrong_classes():
    assert (
        classify_prediction_shift(
            baseline_predicted="scratch", masked_predicted="crack", true_class="dent"
        )
        == "changed_other"
    )
