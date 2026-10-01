"""Stage 2d: does the single-token proxy word fully represent a two-word CarDD
class, or is Stage 2c's "resistant source class" finding really an artifact
of an incomplete proxy direction? Tests "lamp broken", "tire flat", and
"glass shatter" -- the only three classes whose label needs two words --
by also computing a direction for each class's SECOND word (never used
anywhere before this stage) and comparing three swap conditions: removing
only the existing single proxy-word direction (condition 1, already measured
in Stage 2c, not re-run here), removing only the second word's direction
(condition 2), and removing both at once (condition 3). Reuses Stage 1 and
Stage 2/2b/2c's tested primitives without modifying either file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import NamedTuple, cast

from torch import Tensor, nn


def apply_multi_source_swap(
    tensor: Tensor, src_directions: Sequence[Tensor], tgt_direction: Tensor
) -> Tensor:
    """h <- h - sum_i[(h.s_hat_i)*s_hat_i] + (sum_i (h.s_hat_i)) * t_hat -- the
    natural generalization of stage2_lens_swap.apply_swap to more than one
    source direction: project out each source direction's own component
    (computed independently, not jointly orthogonalized -- a documented
    approximation, exact only when the source directions are themselves
    orthogonal), then inject the target direction scaled by the sum of the
    removed coefficients. With exactly one source direction this reduces to
    the identical formula apply_swap already uses.
    """
    coefficients = [(tensor * src).sum(dim=-1, keepdim=True) for src in src_directions]
    result = tensor
    for src, coefficient in zip(src_directions, coefficients, strict=True):
        result = result - coefficient * src
    total_coefficient = sum(coefficients)
    return result + total_coefficient * tgt_direction


@contextmanager
def scoped_multi_source_swap_hooks(
    swaps: Mapping[nn.Module, tuple[Sequence[Tensor], Tensor]],
) -> Iterator[None]:
    """Install a forward hook on every module key in `swaps`, applying
    apply_multi_source_swap with that module's own (src_directions, tgt)
    pair, for as long as this context manager is active -- the multi-source
    sibling of stage2_lens_swap.scoped_swap_hooks, same hook-per-module
    contract, same tuple-output handling.
    """

    def make_hook(
        src_directions: Sequence[Tensor], tgt: Tensor
    ) -> Callable[[nn.Module, object, object], object]:
        def _hook(_module: nn.Module, _inputs: object, output: object) -> object:
            hidden = cast(Tensor, output[0] if isinstance(output, tuple) else output)
            swapped = apply_multi_source_swap(hidden, src_directions, tgt)
            return (swapped, *output[1:]) if isinstance(output, tuple) else swapped

        return _hook

    handles = [
        module.register_forward_hook(make_hook(src_directions, tgt))
        for module, (src_directions, tgt) in swaps.items()
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


class ProxyValidityTrial(NamedTuple):
    """One (image, layer, target_class, condition) trial's outcome -- the
    unit aggregate_proxy_validity groups and counts. `condition` is
    "secondary_only" (removed only the class's second word's direction) or
    "combined" (removed both the existing proxy word's direction and the
    second word's direction together).
    """

    source_class: str
    layer: int
    target_class: str
    condition: str
    succeeded: bool
    partial_succeeded: bool


_PROXY_VALIDITY_CONDITIONS = ("secondary_only", "combined")


def _rate_bucket(total: int, succeeded: int, partial_succeeded: int) -> dict[str, float]:
    return {
        "total": total,
        "success_rate": succeeded / total if total else 0.0,
        "partial_success_rate": partial_succeeded / total if total else 0.0,
    }


def aggregate_proxy_validity(
    trials: Sequence[ProxyValidityTrial], layers: Sequence[int], source_classes: Sequence[str]
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Strict and partial success rate per source class, per layer, per
    condition -- the direct comparison that answers whether removing both
    word directions (condition "combined") recovers meaningfully more
    success than removing only the second word alone (condition
    "secondary_only"), for each of the three two-word classes.
    """
    counts = {
        cls: {
            layer: {
                cond: {"total": 0, "succeeded": 0, "partial_succeeded": 0}
                for cond in _PROXY_VALIDITY_CONDITIONS
            }
            for layer in layers
        }
        for cls in source_classes
    }
    for trial in trials:
        bucket = counts[trial.source_class][trial.layer][trial.condition]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        cls: {
            str(layer): {
                cond: _rate_bucket(
                    counts[cls][layer][cond]["total"],
                    counts[cls][layer][cond]["succeeded"],
                    counts[cls][layer][cond]["partial_succeeded"],
                )
                for cond in _PROXY_VALIDITY_CONDITIONS
            }
            for layer in layers
        }
        for cls in source_classes
    }
