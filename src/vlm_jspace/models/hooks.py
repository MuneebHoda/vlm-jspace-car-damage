"""Scoped post-decoder-block observation and replacement hooks."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from typing import Literal, TypeAlias, cast

import torch
from torch import Tensor, nn

Replacement: TypeAlias = Callable[[Tensor], Tensor]
HookMode: TypeAlias = Literal["observe", "gradient"]


class ResidualHookError(ValueError):
    """Raised when a hook request violates the residual-stream contract."""


@dataclass(frozen=True)
class ResidualHookSpec:
    """One named hook on a post-decoder-block ``[batch, sequence, hidden]`` output."""

    name: str
    layer: int
    position_mask: Tensor | None = None
    replacement: Replacement | None = None
    capture: bool = True


@dataclass
class ResidualTrace:
    """Captured values keyed by hook name; live graphs exist only inside gradient scope."""

    activations: dict[str, Tensor] = field(default_factory=dict)


@contextmanager
def scoped_decoder_residual_hooks(
    blocks: Sequence[nn.Module],
    specs: Sequence[ResidualHookSpec],
    *,
    mode: HookMode = "observe",
    gradient_root_layer: int | None = None,
) -> Iterator[ResidualTrace]:
    """Install ordered hooks and always remove handles, including after exceptions."""
    _validate_specs(blocks, specs, mode, gradient_root_layer)
    trace = ResidualTrace()
    handles: list[torch.utils.hooks.RemovableHandle] = []
    rooted = False

    def make_hook(
        spec: ResidualHookSpec,
    ) -> Callable[[nn.Module, tuple[object, ...], object], object]:
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
            nonlocal rooted
            hidden = _primary_tensor(output)
            if hidden.ndim != 3 or not hidden.is_floating_point():
                raise ResidualHookError(
                    "decoder block output must be a floating [batch, sequence, hidden] tensor"
                )
            mask = _validated_mask(spec.position_mask, hidden)
            gradient_source: Tensor | None = None
            if mode == "gradient" and spec.layer == gradient_root_layer and not rooted:
                detached = hidden.detach()
                if mask is None:
                    hidden = detached.requires_grad_(True)
                    gradient_source = hidden
                else:
                    gradient_source = detached[mask].requires_grad_(True)
                    hidden = detached.masked_scatter(
                        mask.unsqueeze(-1).expand_as(detached), gradient_source.reshape(-1)
                    )
                output = _replace_primary(output, hidden)
                rooted = True
            if spec.capture:
                selected = gradient_source
                if selected is None:
                    selected = hidden if mask is None else hidden[mask]
                trace.activations[spec.name] = (
                    selected.detach().cpu() if mode == "observe" else selected
                )
            if spec.replacement is None:
                return output
            selected = hidden if mask is None else hidden[mask]
            replaced = spec.replacement(selected)
            if replaced.shape != selected.shape or replaced.dtype != selected.dtype:
                raise ResidualHookError(
                    "replacement must preserve selected residual shape and dtype"
                )
            if replaced.device != selected.device or not bool(torch.isfinite(replaced).all()):
                raise ResidualHookError("replacement must remain finite on the residual device")
            updated = (
                replaced
                if mask is None
                else hidden.masked_scatter(
                    mask.unsqueeze(-1).expand_as(hidden), replaced.reshape(-1)
                )
            )
            return _replace_primary(output, updated)

        return hook

    try:
        for spec in specs:
            handles.append(blocks[spec.layer].register_forward_hook(make_hook(spec)))
        yield trace
    finally:
        for handle in handles:
            handle.remove()
        if mode == "gradient":
            trace.activations.clear()


def _validate_specs(
    blocks: Sequence[nn.Module],
    specs: Sequence[ResidualHookSpec],
    mode: HookMode,
    gradient_root_layer: int | None,
) -> None:
    if mode not in ("observe", "gradient"):
        raise ResidualHookError("mode must be 'observe' or 'gradient'")
    if not specs:
        raise ResidualHookError("at least one hook specification is required")
    names = [spec.name for spec in specs]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ResidualHookError("hook names must be non-empty and unique")
    if any(spec.layer < 0 or spec.layer >= len(blocks) for spec in specs):
        raise ResidualHookError("hook layer is outside the decoder block range")
    for spec in specs:
        mask = spec.position_mask
        if mask is not None and (mask.ndim != 2 or mask.dtype != torch.bool):
            raise ResidualHookError("position mask must be boolean with [batch, sequence] shape")
    if mode == "observe" and gradient_root_layer is not None:
        raise ResidualHookError("observation mode cannot create a gradient root")
    if mode == "gradient" and gradient_root_layer not in {spec.layer for spec in specs}:
        raise ResidualHookError("gradient mode requires a hooked gradient_root_layer")
    if mode == "gradient" and not any(
        spec.layer == gradient_root_layer and spec.capture for spec in specs
    ):
        raise ResidualHookError("gradient root layer must capture its differentiable source")


def _validated_mask(mask: Tensor | None, hidden: Tensor) -> Tensor | None:
    if mask is None:
        return None
    if mask.shape != hidden.shape[:2]:
        raise ResidualHookError("position mask shape must match residual batch and sequence")
    result = mask.to(hidden.device)
    if not bool(result.any()):
        raise ResidualHookError("position mask must select at least one residual")
    return result


def _primary_tensor(output: object) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return output[0]
    if isinstance(output, Mapping):
        for key in ("hidden_states", "last_hidden_state"):
            value = output.get(key)
            if isinstance(value, Tensor):
                return value
    raise ResidualHookError("hooked output has no supported primary residual tensor")


def _replace_primary(output: object, hidden: Tensor) -> object:
    if isinstance(output, Tensor):
        return hidden
    if isinstance(output, tuple):
        values = (hidden, *output[1:])
        return type(output)(*values) if hasattr(output, "_fields") else values
    if isinstance(output, Mapping):
        result = copy(output)
        for key in ("hidden_states", "last_hidden_state"):
            if key in result:
                cast(dict[str, object], result)[key] = hidden
                return result
    raise ResidualHookError("hooked output has no replaceable primary residual tensor")
