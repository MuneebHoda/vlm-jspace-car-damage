"""Stage 3b: cross-class ablation. Tests whether neurons identified as
"stable" for one damage class in Stage 3a also causally affect OTHER
classes' probabilities when ablated -- the follow-up to a real finding
from Stage 3a's own results: several neurons showed up as "stable" for
nearly every one of the 6 classes independently, suggesting a possible
shared/generic damage signal rather than 6 separate class-specific
circuits. Reuses Stage 3a's tested primitives without modifying them.
Runs on Colab.
"""

from __future__ import annotations

import json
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
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    NEURON_ATTRIBUTION_LAYERS,
    summarize_ablation_comparison,
)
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

STAGE3A_IMAGES_PER_CLASS = 3  # must match stage3a_neuron_attribution.IMAGES_PER_CLASS,
# so Stage 3b's "new" images never overlap the ones Stage 3a already used.
NEW_IMAGES_PER_CLASS = 10
SUMMARY_INPUT_PATH = Path(__file__).parent / "results" / "stage3a-neuron-attribution-summary.json"
SUMMARY_OUTPUT_PATH = Path(__file__).parent / "results" / "stage3b-cross-class-ablation-summary.json"


def extract_neuron_sets(
    summary: dict[str, Any], cls: str, layer: int
) -> tuple[list[int], list[int]]:
    """The (stable_neurons, control_neurons) index lists Stage 3a already
    found for (cls, layer), read back out of its saved summary JSON -- layer
    is looked up by its string form, matching json.dump's own
    key-stringification of the int layer numbers Stage 3a used. Returns
    ([], []) if the class or layer is missing, or if Stage 3a found no
    stable neurons for that cell (both real, valid outcomes, not errors --
    Stage 3a's own saved data already contains some empty cells).
    """
    class_entry = summary.get(cls, {})
    layer_entry = class_entry.get(str(layer), {})
    return (
        list(layer_entry.get("stable_neurons", [])),
        list(layer_entry.get("control_neurons", [])),
    )


def ablate_neurons_logits(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    neuron_indices: list[int],
    final_position: int,
    device: torch.device,
) -> Tensor:
    """The full logits vector at `final_position`, after zeroing
    `neuron_indices` in `layer`'s MLP activation across the whole sequence --
    the same ablation stage3a_neuron_attribution.ablate_neurons_logprob
    performs, but returning the whole vocabulary distribution instead of one
    token's log-probability, so a single ablated forward pass can be read
    out for several different target classes at once (this stage's whole
    point: checking whether one class's neurons move OTHER classes'
    probabilities too, not just their own). An empty `neuron_indices` list
    ablates nothing -- indexing a tensor's last dimension with an empty
    index tensor is a documented no-op in PyTorch, so this same function
    also serves as the "no ablation" baseline read when called with `[]`.
    """
    mlp = cast(nn.Module, architecture.decoder_blocks[layer].mlp)
    down_proj = cast(nn.Module, mlp.down_proj)
    index_tensor = torch.tensor(neuron_indices, dtype=torch.long)

    def zero_neurons(_module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        ablated = args[0].clone()
        ablated[..., index_tensor] = 0.0
        return (ablated, *args[1:])

    handle = down_proj.register_forward_pre_hook(zero_neurons)
    try:
        with torch.enable_grad():
            logits = gradient_logits(model, prepared, device=device)
    finally:
        handle.remove()
    return logits[0, final_position].detach().float().cpu()
