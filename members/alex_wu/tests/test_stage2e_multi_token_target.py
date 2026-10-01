"""Unit tests for Stage 2e's multi-token target-injection pure-logic pieces."""

from __future__ import annotations

import torch

from members.alex_wu.experiments.stage2e_multi_token_target import (
    TargetInjectionTrial,
    _teacher_forcing_start,
    aggregate_target_injection,
    extend_prepared_input,
)
from vlm_jspace.models.qwen_vl import PreparedQwenInput, QwenSequencePositions


def _positions(seq_len: int = 3) -> QwenSequencePositions:
    # A minimal real instance -- extend_prepared_input never reads or
    # modifies `positions`, it only needs to pass the same object through.
    # QwenSequencePositions requires all six boolean masks with matching
    # [batch, sequence] shape (its __post_init__ validates this); the
    # values don't matter here since extend_prepared_input never inspects
    # them, only `final_user`/`pre_generation` which are derived properties,
    # not constructor fields.
    mask = torch.zeros((1, seq_len), dtype=torch.bool)
    return QwenSequencePositions(
        image=mask.clone(),
        user_text=mask.clone(),
        assistant_prefix=mask.clone(),
        response=mask.clone(),
        padding=mask.clone(),
        special=mask.clone(),
    )


def test_extend_prepared_input_appends_token_ids_to_input_ids_and_mask() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10, 20])
    assert torch.equal(result.model_inputs["input_ids"], torch.tensor([[1, 2, 3, 10, 20]]))
    assert torch.equal(result.model_inputs["attention_mask"], torch.tensor([[1, 1, 1, 1, 1]]))


def test_extend_prepared_input_extends_mm_token_type_ids_with_zeros_when_present() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "mm_token_type_ids": torch.tensor([[1, 1, 0]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10, 20])
    assert torch.equal(result.model_inputs["mm_token_type_ids"], torch.tensor([[1, 1, 0, 0, 0]]))


def test_extend_prepared_input_works_without_mm_token_type_ids() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10, 20])
    assert "mm_token_type_ids" not in result.model_inputs


def test_extend_prepared_input_preserves_other_model_input_keys_unchanged() -> None:
    pixel_values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "pixel_values": pixel_values,
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10])
    assert torch.equal(result.model_inputs["pixel_values"], pixel_values)


def test_extend_prepared_input_handles_a_single_token_target() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [99])
    assert torch.equal(result.model_inputs["input_ids"], torch.tensor([[1, 2, 3, 99]]))


def test_extend_prepared_input_preserves_positions_object() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10])
    assert result.positions is prepared.positions


def test_aggregate_target_injection_computes_rates_per_layer() -> None:
    trials = [
        TargetInjectionTrial(
            source_class="dent",
            layer=32,
            target_class="lamp broken",
            succeeded=True,
            partial_succeeded=True,
        ),
        TargetInjectionTrial(
            source_class="scratch",
            layer=32,
            target_class="tire flat",
            succeeded=False,
            partial_succeeded=True,
        ),
        TargetInjectionTrial(
            source_class="dent",
            layer=34,
            target_class="glass shatter",
            succeeded=False,
            partial_succeeded=False,
        ),
    ]
    result = aggregate_target_injection(trials, [32, 34])
    assert result["32"] == {"total": 2, "success_rate": 0.5, "partial_success_rate": 1.0}
    assert result["34"] == {"total": 1, "success_rate": 0.0, "partial_success_rate": 0.0}


def test_aggregate_target_injection_zero_trials_is_zero_not_division_error() -> None:
    result = aggregate_target_injection([], [32])
    assert result["32"] == {"total": 0, "success_rate": 0.0, "partial_success_rate": 0.0}


def test_teacher_forcing_start_is_the_last_original_token_position() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1]]),
        },
        positions=_positions(seq_len=5),
    )
    assert _teacher_forcing_start(prepared) == 4


def test_teacher_forcing_start_lines_up_with_the_first_appended_token() -> None:
    # This is the invariant that matters: logits[0, teacher_forcing_start]
    # must be the position that PREDICTS the first token extend_prepared_input
    # appends, regardless of where final_user sits in the original sequence
    # (final_user is often several tokens before the sequence's real end,
    # once chat-template/assistant-prefix tokens are accounted for -- using
    # final_user here instead would read the wrong logits entirely).
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    start = _teacher_forcing_start(prepared)
    extended = extend_prepared_input(prepared, [10, 20])
    assert extended.model_inputs["input_ids"][0, start + 1].item() == 10
    assert extended.model_inputs["input_ids"][0, start + 2].item() == 20
