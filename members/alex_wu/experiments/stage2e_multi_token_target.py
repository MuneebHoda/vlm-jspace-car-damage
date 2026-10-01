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
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.models.qwen_vl import PreparedQwenInput, QwenArchitecture, gradient_logits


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


def joint_teacher_forced_direction(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    source_layer: int,
    target_token_ids: Sequence[int],
    final_position: int,
    device: torch.device,
) -> Tensor:
    """The multi-token sibling of stage1_jlens_pilot.jacobian_vjp_sensitivity:
    one real backward pass of the TEACHER-FORCED JOINT log-probability of
    generating `target_token_ids` in sequence right after `final_position`,
    with respect to the hidden state at `source_layer`, position
    `final_position`. For target_token_ids = [t1, t2, ...], the logit
    predicting t1 is at position final_position (conditioned on everything
    up to and including the original prompt), the logit predicting t2 is at
    position final_position + 1 (conditioned on t1 now being in context,
    via teacher forcing), and so on -- the sum of each token's real
    log-probability at its own position is the joint sequence
    log-probability. With a single-token target this degenerates to one
    term, matching jacobian_vjp_sensitivity's own single-token gradient in
    spirit (though expressed as a log-probability rather than a raw logit).
    """
    extended = extend_prepared_input(prepared, target_token_ids)
    spec = ResidualHookSpec(name="source", layer=source_layer)
    with scoped_decoder_residual_hooks(
        architecture.decoder_blocks, [spec], mode="gradient", gradient_root_layer=source_layer
    ) as trace:
        logits = gradient_logits(model, extended, device=device)
        log_probability = cast(Tensor, 0.0)
        for offset, token_id in enumerate(target_token_ids):
            position_logits = logits[0, final_position + offset].float()
            log_probability = log_probability + F.log_softmax(position_logits, dim=-1)[token_id]
        (gradient,) = torch.autograd.grad(log_probability, trace.activations["source"])
    return gradient[0, final_position].detach().float().cpu()


class TargetInjectionTrial(NamedTuple):
    """One (image, layer, target_class) trial's outcome using the new
    joint-teacher-forced target direction. Every trial in this stage has a
    source class in {dent, scratch} (chosen because Stage 2c already shows
    these swap away easily regardless of target) and a target class in the
    three two-word classes -- so, unlike Stage 2c/2d, there is no separate
    per-source-class or per-condition breakdown here; aggregate_target_injection
    pools across source and target class, keeping only layer as a dimension.
    """

    source_class: str
    layer: int
    target_class: str
    succeeded: bool
    partial_succeeded: bool


def aggregate_target_injection(
    trials: Sequence[TargetInjectionTrial], layers: Sequence[int]
) -> dict[str, dict[str, float]]:
    """Strict and partial success rate per layer, pooled across every
    (source, target) pair -- the number to compare directly against Stage
    2c's known baseline for this same slice of the data (dent/scratch
    sources, two-word targets): 0% strict at both layers, 11.1%/66.7%
    partial at layers 32/34.
    """
    counts = {layer: {"total": 0, "succeeded": 0, "partial_succeeded": 0} for layer in layers}
    for trial in trials:
        bucket = counts[trial.layer]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        str(layer): {
            "total": counts[layer]["total"],
            "success_rate": (
                counts[layer]["succeeded"] / counts[layer]["total"]
                if counts[layer]["total"]
                else 0.0
            ),
            "partial_success_rate": (
                counts[layer]["partial_succeeded"] / counts[layer]["total"]
                if counts[layer]["total"]
                else 0.0
            ),
        }
        for layer in layers
    }
