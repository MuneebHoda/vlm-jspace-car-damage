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
