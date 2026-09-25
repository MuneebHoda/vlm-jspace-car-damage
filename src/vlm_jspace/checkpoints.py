"""Model identifiers that are safe to import without ML dependencies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class QwenCheckpoint:
    model_id: str
    model_revision: str
    processor_revision: str


PINNED_QWEN_3B = QwenCheckpoint(
    model_id="Qwen/Qwen2.5-VL-3B-Instruct",
    model_revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
    processor_revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
)
