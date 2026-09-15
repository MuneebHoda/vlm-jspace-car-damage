"""Exact sequence-position maps for officially prepared Qwen2.5-VL inputs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import torch
from torch import Tensor


class PositionMappingError(ValueError):
    """Raised when prepared tokens do not match the expected chat structure."""


@dataclass(frozen=True)
class QwenSequencePositions:
    """Boolean masks over one padded ``[batch, sequence]`` token tensor."""

    image: Tensor
    user_text: Tensor
    assistant_prefix: Tensor
    response: Tensor
    padding: Tensor
    special: Tensor

    def __post_init__(self) -> None:
        shape = self.image.shape
        if len(shape) != 2:
            raise PositionMappingError("position masks must have [batch, sequence] shape")
        for field in fields(self):
            value = getattr(self, field.name)
            if value.dtype != torch.bool or value.shape != shape:
                raise PositionMappingError(
                    "all position masks must be boolean with one shared shape"
                )

    @property
    def final_user(self) -> Tensor:
        """Return the last user-text index in each batch row."""
        return _last_positions(self.user_text, "user text")

    @property
    def pre_generation(self) -> Tensor:
        """Return the last assistant-prefix index in each batch row."""
        return _last_positions(self.assistant_prefix, "assistant prefix")


def map_qwen_positions(
    input_ids: Tensor,
    attention_mask: Tensor,
    mm_token_type_ids: Tensor,
    *,
    user_token_ids: Sequence[Sequence[int]],
    user_only_ids: Sequence[Sequence[int]],
    generation_prompt_ids: Sequence[Sequence[int]],
    response_token_ids: Sequence[Sequence[int]],
    image_token_id: int,
    special_token_ids: Sequence[int],
) -> QwenSequencePositions:
    """Map template spans using token IDs and processor modality IDs, never decoded text."""
    _validate_inputs(input_ids, attention_mask, mm_token_type_ids)
    batch_size = input_ids.shape[0]
    sequences = (user_token_ids, user_only_ids, generation_prompt_ids, response_token_ids)
    if any(len(items) != batch_size for items in sequences):
        raise PositionMappingError("token-span metadata must contain one entry per batch row")

    active = attention_mask.bool()
    image = active & mm_token_type_ids.eq(1)
    if bool((image & input_ids.ne(image_token_id)).any()):
        raise PositionMappingError(
            "image modality positions must contain the configured image token"
        )
    if bool((active & mm_token_type_ids.eq(2)).any()):
        raise PositionMappingError("video positions are not supported")

    user = torch.zeros_like(active)
    prefix = torch.zeros_like(active)
    response = torch.zeros_like(active)
    for batch_index in range(batch_size):
        active_positions = active[batch_index].nonzero(as_tuple=True)[0]
        actual = input_ids[batch_index, active_positions].tolist()
        user_only = list(user_only_ids[batch_index])
        prompt = list(generation_prompt_ids[batch_index])
        response_ids = list(response_token_ids[batch_index])
        if prompt[: len(user_only)] != user_only:
            raise PositionMappingError("generation prompt must extend the user-only template")
        if actual[: len(prompt)] != prompt:
            raise PositionMappingError("prepared input must begin with the generation prompt")
        if actual[len(prompt) : len(prompt) + len(response_ids)] != response_ids:
            raise PositionMappingError("teacher-forced response tokens do not match prepared input")

        user_start = _unique_subsequence(actual[: len(user_only)], user_token_ids[batch_index])
        user_positions = active_positions[
            user_start : user_start + len(user_token_ids[batch_index])
        ]
        user[batch_index, user_positions] = True
        prefix[batch_index, active_positions[len(user_only) : len(prompt)]] = True
        response[batch_index, active_positions[len(prompt) : len(prompt) + len(response_ids)]] = (
            True
        )

    special_ids = torch.tensor(
        tuple(special_token_ids), device=input_ids.device, dtype=input_ids.dtype
    )
    special = active & torch.isin(input_ids, special_ids)
    return QwenSequencePositions(
        image=image,
        user_text=user,
        assistant_prefix=prefix,
        response=response,
        padding=~active,
        special=special,
    )


def _validate_inputs(input_ids: Tensor, attention_mask: Tensor, mm_token_type_ids: Tensor) -> None:
    if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
        raise PositionMappingError("input_ids must be an integer [batch, sequence] tensor")
    if attention_mask.shape != input_ids.shape or mm_token_type_ids.shape != input_ids.shape:
        raise PositionMappingError("attention and modality masks must match input_ids")
    if not bool(attention_mask.bool().any(dim=1).all()):
        raise PositionMappingError("every batch row must contain at least one active token")
    if bool(((attention_mask != 0) & (attention_mask != 1)).any()):
        raise PositionMappingError("attention_mask must contain only zero or one")


def _unique_subsequence(sequence: Sequence[int], wanted: Sequence[int]) -> int:
    if not wanted:
        raise PositionMappingError("user text must produce at least one token")
    starts = [
        index
        for index in range(len(sequence) - len(wanted) + 1)
        if list(sequence[index : index + len(wanted)]) == list(wanted)
    ]
    if len(starts) != 1:
        raise PositionMappingError(
            "user text token sequence must occur exactly once in its template"
        )
    return starts[0]


def _last_positions(mask: Tensor, label: str) -> Tensor:
    if not bool(mask.any(dim=1).all()):
        raise PositionMappingError(f"every batch row must contain a {label} position")
    indices = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    return indices.masked_fill(~mask, -1).max(dim=1).values
