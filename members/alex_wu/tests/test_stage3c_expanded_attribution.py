"""Unit tests for Stage 3c's pure logic (copy-pasted from Stage 3a's method
at larger constants -- only `_final_position` is new/local here, and it
gets its own regression test since this exact position bug has already
recurred once across two prior stages).
"""

from __future__ import annotations

import torch

from members.alex_wu.experiments.stage3c_expanded_attribution import _final_position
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
