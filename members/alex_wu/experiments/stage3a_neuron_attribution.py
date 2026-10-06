"""Stage 3a: neuron-level attribution. For each of CarDD's 6 damage
classes, find which individual MLP neurons (not full hidden-state
directions) most causally drive that class's forced-choice prediction, at
several layers spanning the model's full depth. Reuses Stage 1 and Stage
2's tested primitives without modifying them. Runs on Colab.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    QwenArchitecture,
    gradient_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, so redefined here --
# same convention every prior stage in this project already follows).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

NEURON_ATTRIBUTION_LAYERS = [4, 10, 16, 22, 28, 34]
IMAGES_PER_CLASS = 3
TOP_K = 20
STABILITY_MIN_IMAGES = 2
RANDOM_SEED = 0


def top_k_neuron_indices(gradients: Tensor, k: int) -> list[int]:
    """The indices of the k neurons with the largest |gradient|, ties broken
    by lowest index first (torch.topk's own tie-break behavior).
    """
    _, indices = torch.topk(gradients.abs(), k)
    return [int(i) for i in indices.tolist()]


def neuron_gradients(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    target_token_id: int,
    final_position: int,
    device: torch.device,
) -> Tensor:
    """The gradient of `target_token_id`'s log-probability at `final_position`
    with respect to every one of the 11008 MLP neurons at `layer`, in one
    real backward pass -- the neuron-level sibling of
    stage1_jlens_pilot.jacobian_vjp_sensitivity, which does the same thing
    for the 2048-dim residual stream direction instead. Hooks
    `architecture.decoder_blocks[layer].mlp.down_proj` directly: the shared
    residual-stream hook helper in src/vlm_jspace/models/hooks.py only
    supports whole-decoder-block [batch, seq, hidden] outputs, not an
    internal MLP submodule's activation, so this stage writes its own hook
    instead of stretching or modifying that shared abstraction.
    """
    down_proj = architecture.decoder_blocks[layer].mlp.down_proj
    captured: dict[str, Tensor] = {}

    def capture_and_require_grad(
        _module: nn.Module, args: tuple[Tensor, ...]
    ) -> tuple[Tensor, ...]:
        neuron_activation = args[0].detach().requires_grad_(True)
        captured["neurons"] = neuron_activation
        return (neuron_activation, *args[1:])

    handle = down_proj.register_forward_pre_hook(capture_and_require_grad)
    try:
        logits = gradient_logits(model, prepared, device=device)
        log_probability = F.log_softmax(logits[0, final_position].float(), dim=-1)[target_token_id]
        (gradient,) = torch.autograd.grad(log_probability, captured["neurons"])
    finally:
        handle.remove()
    return gradient[0, final_position].detach().float().cpu()
