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

from collections.abc import Sequence

from torch import Tensor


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
