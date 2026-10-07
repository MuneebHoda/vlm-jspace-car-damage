"""Unit tests for Stage 3c's pure logic (copy-pasted from Stage 3a's method
at larger constants -- only `_final_position` is new/local here, and it
gets its own regression test since this exact position bug has already
recurred once across two prior stages).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from members.alex_wu.experiments.stage3c_expanded_attribution import (
    _final_position,
    resolve_results_dir,
    stability_threshold,
)
from vlm_jspace.models.qwen_vl import PreparedQwenInput, QwenSequencePositions


def _positions_with_distinct_final_user_and_pre_generation() -> QwenSequencePositions:
    # Same fixture as stage3a's own regression test for this exact bug
    # pattern -- seq_len=10, user_text True for 0-4 (final_user=4),
    # assistant_prefix True for 5-7 (pre_generation=7).
    seq_len = 10
    user_text = torch.zeros((1, seq_len), dtype=torch.bool)
    user_text[0, 0:5] = True
    assistant_prefix = torch.zeros((1, seq_len), dtype=torch.bool)
    assistant_prefix[0, 5:8] = True
    other = torch.zeros((1, seq_len), dtype=torch.bool)
    return QwenSequencePositions(
        image=other.clone(),
        user_text=user_text,
        assistant_prefix=assistant_prefix,
        response=other.clone(),
        padding=other.clone(),
        special=other.clone(),
    )


def test_final_position_reads_pre_generation_not_final_user() -> None:
    positions = _positions_with_distinct_final_user_and_pre_generation()
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.zeros((1, 10), dtype=torch.long),
            "attention_mask": torch.ones((1, 10), dtype=torch.long),
        },
        positions=positions,
    )
    assert _final_position(prepared) == 7
    assert _final_position(prepared) != int(positions.final_user[0].item())


def test_stability_threshold_matches_the_intended_12_image_bar() -> None:
    # The plan's whole point: 8-of-12 is the SAME 2/3 proportion as Stage
    # 3a's 2-of-3, scaled up -- not a looser or stricter bar by accident.
    assert stability_threshold(12) == 8


def test_stability_threshold_scales_down_for_a_class_with_fewer_images() -> None:
    # A class short on eligible images (e.g. only 9 found, not the full 12)
    # must still use a 2/3 bar on what it actually has, not stage 3a's
    # fixed 8 -- an 8-of-9 bar would be nearly impossible to pass by chance.
    assert stability_threshold(9) == 6


def test_stability_threshold_rounds_up_so_the_bar_is_never_looser_than_2_3() -> None:
    # ceil(2/3 * 10) = 7 (6.67 rounds up) -- rounding down would let a
    # neuron count as "stable" while appearing in fewer than 2/3 of images.
    assert stability_threshold(10) == 7


def test_resolve_results_dir_uses_the_default_when_env_var_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STAGE3_RESULTS_DIR", raising=False)
    default = Path("/some/repo/results")
    assert resolve_results_dir(default) == default


def test_resolve_results_dir_uses_the_env_var_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A real Colab disconnect recycles the whole VM, wiping the default
    # local-disk results dir entirely -- not just an in-process crash,
    # which partial-saving to local disk alone cannot survive. Pointing
    # this at a mounted Google Drive path is what actually survives that.
    monkeypatch.setenv("STAGE3_RESULTS_DIR", "/content/drive/MyDrive/stage3-results")
    default = Path("/some/repo/results")
    assert resolve_results_dir(default) == Path("/content/drive/MyDrive/stage3-results")
