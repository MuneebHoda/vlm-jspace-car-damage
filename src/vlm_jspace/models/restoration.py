"""Aligned, absolute-prefix restoration using the existing post-block hook contract."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from typing import Any, Literal

import torch
from torch import Tensor, nn

from .hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from .qwen_vl import PreparedQwenInput

PatchScope = Literal[
    "pre_generation",
    "final_user",
    "image",
    "prefix",
    "non_image",
    "user_text",
    "assistant_prefix",
    "image_assistant_prefix",
    "image_question",
    "image_template",
    "prefix_without_question",
    "prefix_without_assistant",
    "prefix_without_template",
]

GROUP_COMPONENTS = {
    "image_question": ("image", "user_text"),
    "image_template": ("image", "template_remainder"),
    "prefix_without_question": ("image", "assistant_prefix", "template_remainder"),
    "prefix_without_assistant": ("image", "user_text", "template_remainder"),
    "prefix_without_template": ("image", "user_text", "assistant_prefix"),
}


def prefix_token_groups(prepared: PreparedQwenInput) -> dict[str, tuple[int, ...]]:
    """Partition an unpadded prefill using verified modality/template masks."""
    ids = prepared.model_inputs["input_ids"]
    positions = prepared.positions
    if (
        ids.ndim != 2
        or ids.shape[0] != 1
        or not bool(prepared.model_inputs["attention_mask"].eq(1).all())
    ):
        raise ValueError("token groups require one unpadded original prefix")
    if bool(positions.padding.any() | positions.response.any()):
        raise ValueError("token groups must be frozen before response tokens or padding")
    masks = (positions.image, positions.user_text, positions.assistant_prefix)
    if any(mask.shape != ids.shape for mask in masks):
        raise ValueError("token group masks must match the original prefix")
    if any(bool((left & right).any()) for i, left in enumerate(masks) for right in masks[i + 1 :]):
        raise ValueError("image, question and assistant spans must be disjoint")
    groups = {
        name: tuple(mask[0].nonzero(as_tuple=True)[0].tolist())
        for name, mask in zip(("image", "user_text", "assistant_prefix"), masks, strict=True)
    }
    if any(not value for value in groups.values()):
        raise ValueError("expected image, user-question and assistant-prefix spans")
    prefix = set(range(ids.shape[1]))
    groups["template_remainder"] = tuple(sorted(prefix - set().union(*groups.values())))
    groups["non_image"] = tuple(sorted(prefix - set(groups["image"])))
    groups["image_assistant_prefix"] = tuple(sorted(groups["image"] + groups["assistant_prefix"]))
    groups["prefix"] = tuple(range(ids.shape[1]))
    if (
        set(groups["image"]) & set(groups["non_image"])
        or set(groups["image"]) | set(groups["non_image"]) != prefix
    ):
        raise ValueError("image/non-image groups must partition the complete prefix")
    return groups


def verify_alignment(
    clean: PreparedQwenInput, corrupted: PreparedQwenInput, *, spatial_merge_size: int
) -> dict[str, Any]:
    """Require identical discrete geometry; only processed pixel values may differ."""
    expected = {
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "pixel_values",
        "image_grid_thw",
    }
    if set(clean.model_inputs) != expected or set(corrupted.model_inputs) != expected:
        raise ValueError("processor fields require an explicit alignment audit")
    for name in sorted(expected):
        left, right = clean.model_inputs[name], corrupted.model_inputs[name]
        if left.dtype != right.dtype or left.shape != right.shape:
            raise ValueError(f"processor shape/dtype mismatch: {name}")
        if name != "pixel_values" and not torch.equal(left, right):
            raise ValueError(f"processor token/grid mismatch: {name}")
        if not bool(torch.isfinite(left).all() & torch.isfinite(right).all()):
            raise ValueError(f"nonfinite processor tensor: {name}")
    ids = clean.model_inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("alignment requires one unpadded input pair")
    if not bool(clean.model_inputs["attention_mask"].eq(1).all()):
        raise ValueError("alignment requires an unpadded prefix")
    for item in fields(clean.positions):
        if not torch.equal(
            getattr(clean.positions, item.name), getattr(corrupted.positions, item.name)
        ):
            raise ValueError(f"semantic position mismatch: {item.name}")
    grid = clean.model_inputs["image_grid_thw"]
    if spatial_merge_size <= 0 or grid.shape != (1, 3):
        raise ValueError("one image grid and positive merge size required")
    if bool(grid.le(0).any()) or bool((grid[:, 1:] % spatial_merge_size).ne(0).any()):
        raise ValueError("image grid is incompatible with the spatial merger")
    count = int(grid.prod()) // spatial_merge_size**2
    if count != int(clean.positions.image.sum()) or count == 0:
        raise ValueError("image token count does not match the merged processor grid")
    return {
        "passed": True,
        "sequence_length": ids.shape[1],
        "grid_thw": grid.tolist(),
        "image_token_count": count,
        "spatial_merge_size": spatial_merge_size,
        "token_ids_equal": True,
        "position_masks_equal": True,
        "processor_tensors": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in sorted(clean.model_inputs.items())
        },
        "pixel_mapping": "aligned sequence indices only; no pixel-to-region correspondence claimed",
    }


@dataclass(frozen=True)
class RestorationSite:
    """Zero-based decoder block output and immutable original-prefix indices."""

    layer: int
    scope: PatchScope
    positions: tuple[int, ...]
    prefix_length: int

    def __post_init__(self) -> None:
        if self.layer < 0 or self.scope not in (
            "pre_generation",
            "final_user",
            "image",
            "prefix",
            "non_image",
            "user_text",
            "assistant_prefix",
            "image_assistant_prefix",
            *GROUP_COMPONENTS,
        ):
            raise ValueError("invalid restoration layer or scope")
        if not self.positions or tuple(sorted(set(self.positions))) != self.positions:
            raise ValueError("positions must be nonempty, unique and increasing")
        if self.positions[0] < 0 or self.positions[-1] >= self.prefix_length:
            raise ValueError("positions must lie inside the original input prefix")

    @classmethod
    def from_prepared(
        cls,
        prepared: PreparedQwenInput,
        layer: int,
        scope: PatchScope,
        *,
        image_positions: Sequence[int] | None = None,
    ) -> RestorationSite:
        length = prepared.model_inputs["input_ids"].shape[1]
        if scope == "pre_generation":
            indices = [int(prepared.positions.pre_generation[0])]
        elif scope == "final_user":
            indices = [int(prepared.positions.final_user[0])]
        elif scope == "prefix":
            indices = list(range(length))
        elif scope == "image":
            available = prepared.positions.image[0].nonzero(as_tuple=True)[0].tolist()
            indices = available if image_positions is None else list(image_positions)
            if not set(indices).issubset(available):
                raise ValueError("selected image positions include a non-image token")
        elif scope in ("non_image", "user_text", "assistant_prefix", "image_assistant_prefix"):
            indices = list(prefix_token_groups(prepared)[scope])
        elif scope in GROUP_COMPONENTS:
            groups = prefix_token_groups(prepared)
            indices = sorted({p for group in GROUP_COMPONENTS[scope] for p in groups[group]})
        else:
            raise ValueError("unknown restoration scope")
        if scope != "image" and image_positions is not None:
            raise ValueError("explicit image positions require image scope")
        return cls(layer, scope, tuple(indices), length)


@dataclass
class RestorationTrace:
    calls: list[dict[str, Any]] = field(default_factory=list)
    max_state_error: float = 0.0
    verified_calls: int = 0
    max_unselected_error: float = 0.0


@contextmanager
def restoration_hooks(
    blocks: Sequence[nn.Module],
    sites: Sequence[RestorationSite],
    *,
    clean_states: Mapping[int, Tensor] | None = None,
    zero: bool = False,
) -> Iterator[RestorationTrace]:
    """Patch fixed indices on every cache-free forward, including teacher forcing.

    Clean states are native-dtype unpadded [prefix, hidden] post-block outputs.
    A second hook inspects the actual reconstructed block output after replacement.
    Cache-only decoding is rejected instead of silently shifting the intervention.
    """
    if not sites or len({site.layer for site in sites}) != len(sites):
        raise ValueError("one restoration site per selected layer is required")
    if zero and clean_states is not None:
        raise ValueError("zero edit and clean-state replacement are separate controls")
    if clean_states is not None and set(clean_states) != {site.layer for site in sites}:
        raise ValueError("clean state layers must exactly match restoration sites")
    trace = RestorationTrace()
    specs: list[ResidualHookSpec] = []

    def callbacks(site: RestorationSite) -> tuple[Any, Any]:
        intended: Tensor | None = None
        unselected: Tensor | None = None
        untouched: Tensor | None = None
        original_selected: Tensor | None = None

        def replace(hidden: Tensor) -> Tensor:
            nonlocal intended, unselected, untouched, original_selected
            if hidden.shape[1] < site.prefix_length:
                raise ValueError("restoration requires complete cache-free prefix recomputation")
            indices = torch.tensor(site.positions, device=hidden.device)
            selected = hidden.index_select(1, indices)
            original_selected = selected
            mask = torch.ones(hidden.shape[1], dtype=torch.bool, device=hidden.device)
            mask[indices] = False
            unselected = mask.nonzero(as_tuple=True)[0]
            untouched = hidden.index_select(1, unselected).clone()
            changed = selected + 0 if zero else selected
            if clean_states is not None:
                source = clean_states[site.layer]
                if source.shape != (site.prefix_length, hidden.shape[-1]):
                    raise ValueError("clean residual shape does not match original prefix")
                if source.dtype != hidden.dtype:
                    raise ValueError("clean residual dtype must match the native activation dtype")
                changed = source.to(hidden.device).index_select(0, indices).unsqueeze(0)
                changed = changed.expand_as(selected)
            if not bool(torch.isfinite(changed).all()):
                raise ValueError("clean state is not finite")
            intended = changed
            trace.calls.append(
                {
                    "layer": site.layer,
                    "sequence_length": hidden.shape[1],
                    "positions": list(site.positions),
                    "selected_position_count": len(site.positions),
                    "copied_position_count": len(site.positions) if clean_states is not None else 0,
                    "changed_token_counts": changed.ne(selected).any(dim=-1).sum(dim=1).tolist(),
                    "batch_size": hidden.shape[0],
                    "actual_edit_norms": (changed.float() - selected.float())
                    .flatten(1)
                    .norm(dim=1)
                    .tolist(),
                    "dtype": str(hidden.dtype),
                }
            )
            if clean_states is None and not zero:
                return hidden
            updated = hidden.clone()
            updated[:, indices] = changed
            return updated

        def verify(hidden: Tensor) -> Tensor:
            if (
                intended is None
                or unselected is None
                or untouched is None
                or original_selected is None
            ):
                raise ValueError("replacement verification ran before replacement")
            actual = hidden[:, list(site.positions)]
            error = float((actual.float() - intended.float()).abs().max())
            trace.max_state_error = max(trace.max_state_error, error)
            trace.verified_calls += 1
            if error != 0:
                raise ValueError("actual block output differs from intended native-dtype state")
            actual_counts = actual.ne(original_selected).any(dim=-1).sum(dim=1).tolist()
            if actual_counts != trace.calls[-1]["changed_token_counts"]:
                raise ValueError("actual changed-token count differs from intended replacement")
            outside = hidden.index_select(1, unselected)
            outside_error = (
                float((outside.float() - untouched.float()).abs().max()) if outside.numel() else 0.0
            )
            trace.max_unselected_error = max(trace.max_unselected_error, outside_error)
            trace.calls[-1]["unselected_max_state_error"] = outside_error
            trace.calls[-1]["generated_positions_checked"] = max(
                0, hidden.shape[1] - site.prefix_length
            )
            if outside_error != 0:
                raise ValueError("restoration changed an unselected or generated position")
            return hidden

        return replace, verify

    for site in sites:
        replace, verify = callbacks(site)
        specs.extend(
            [
                ResidualHookSpec(
                    f"restore_{site.layer}", site.layer, replacement=replace, capture=False
                ),
                ResidualHookSpec(
                    f"verify_{site.layer}", site.layer, replacement=verify, capture=False
                ),
            ]
        )
    with scoped_decoder_residual_hooks(blocks, specs):
        yield trace
