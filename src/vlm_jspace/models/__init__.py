"""Model-specific adapters for opt-in research dependencies."""

from .hooks import ResidualHookSpec, ResidualTrace, scoped_decoder_residual_hooks
from .positions import QwenSequencePositions
from .qwen_vl import (
    PINNED_QWEN_3B,
    PINNED_QWEN_7B,
    PreparedQwenInput,
    QwenArchitecture,
    QwenCheckpoint,
    gradient_logits,
    inference_logits,
    inspect_qwen_architecture,
    prepare_qwen_input,
)

__all__ = [
    "PINNED_QWEN_3B",
    "PINNED_QWEN_7B",
    "PreparedQwenInput",
    "QwenArchitecture",
    "QwenCheckpoint",
    "QwenSequencePositions",
    "ResidualHookSpec",
    "ResidualTrace",
    "gradient_logits",
    "inference_logits",
    "inspect_qwen_architecture",
    "prepare_qwen_input",
    "scoped_decoder_residual_hooks",
]
