"""Stage 2e: can a multi-token TARGET direction -- computed via a joint
teacher-forced log-probability, one real backward pass -- recover any of
the swap-into success Stage 2c found to be exactly 0% for CarDD's three
two-word classes (lamp broken, tire flat, glass shatter) under the
existing single-proxy-word injection? Reuses Stage 1, Stage 2, and
Stage 2d's tested primitives without modifying any of them. Runs locally
on this machine's MPS backend, not on Colab.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vlm_jspace.models.qwen_vl import PreparedQwenInput


def extend_prepared_input(
    prepared: PreparedQwenInput, target_token_ids: Sequence[int]
) -> PreparedQwenInput:
    """Append `target_token_ids` to the end of `input_ids` (and extend
    `attention_mask` with 1s, and `mm_token_type_ids` with 0s -- text-token
    type -- if that field is present), leaving every other `model_inputs`
    key untouched. This simulates the model having just been handed those
    tokens as the next ones in the sequence (teacher forcing), so a
    downstream forward pass's logits at each new position are the model's
    real next-token predictions conditioned on everything before them,
    including any earlier appended target tokens.
    """
    targets = torch.tensor(
        [list(target_token_ids)],
        device=prepared.model_inputs["input_ids"].device,
        dtype=prepared.model_inputs["input_ids"].dtype,
    )
    extended = dict(prepared.model_inputs)
    extended["input_ids"] = torch.cat([extended["input_ids"], targets], dim=1)
    extended["attention_mask"] = torch.cat(
        [
            extended["attention_mask"],
            torch.ones_like(targets, dtype=extended["attention_mask"].dtype),
        ],
        dim=1,
    )
    if "mm_token_type_ids" in extended:
        type_ids = extended["mm_token_type_ids"]
        extended["mm_token_type_ids"] = torch.cat(
            [type_ids, torch.zeros_like(targets, dtype=type_ids.dtype)], dim=1
        )
    return PreparedQwenInput(model_inputs=extended, positions=prepared.positions)
