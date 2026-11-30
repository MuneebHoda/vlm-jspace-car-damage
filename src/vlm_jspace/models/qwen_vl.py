"""Official Qwen2.5-VL preparation, loading, and architecture boundaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from PIL import Image
from torch import Tensor, nn

from .. import checkpoints
from .positions import QwenSequencePositions, map_qwen_positions

QwenCheckpoint = checkpoints.QwenCheckpoint
PINNED_QWEN_3B = checkpoints.PINNED_QWEN_3B
PINNED_QWEN_7B = checkpoints.PINNED_QWEN_7B


class QwenAdapterError(ValueError):
    """Raised when a checkpoint or prepared input violates the supported contract."""


@dataclass(frozen=True)
class QwenArchitecture:
    """Verified Qwen module sites; dimensions and token IDs come from config."""

    decoder_blocks: tuple[nn.Module, ...]
    final_norm: nn.Module
    vision_encoder: nn.Module
    visual_merger: nn.Module
    hidden_size: int
    spatial_merge_size: int
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int

    @property
    def num_layers(self) -> int:
        return len(self.decoder_blocks)


@dataclass(frozen=True)
class PreparedQwenInput:
    """All official tensor fields plus exact semantic position masks."""

    model_inputs: Mapping[str, Tensor]
    positions: QwenSequencePositions

    def on(self, device: torch.device | str) -> dict[str, Tensor]:
        return {name: value.to(device) for name, value in self.model_inputs.items()}


def load_qwen_processor(
    checkpoint: QwenCheckpoint = PINNED_QWEN_3B,
    *,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    offline: bool = False,
) -> object:
    """Load the official processor explicitly; importing this module performs no network access."""
    from transformers import AutoProcessor

    if (min_pixels is None) != (max_pixels is None):
        raise QwenAdapterError("min_pixels and max_pixels must be supplied together")
    if min_pixels is not None and (
        min_pixels <= 0 or max_pixels is None or max_pixels < min_pixels
    ):
        raise QwenAdapterError("processor pixel limits must be positive and ordered")
    options = {"min_pixels": min_pixels, "max_pixels": max_pixels} if min_pixels is not None else {}
    load = cast(Any, AutoProcessor.from_pretrained)
    return load(
        checkpoint.model_id,
        revision=checkpoint.processor_revision,
        **options,
        **({"local_files_only": True, "token": False} if offline else {}),
    )


def load_qwen_model(
    checkpoint: QwenCheckpoint = PINNED_QWEN_3B,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    offline: bool = False,
) -> nn.Module:
    """Load a frozen eval model at one immutable revision without device-map dependencies."""
    from transformers import Qwen2_5_VLForConditionalGeneration

    load = cast(Any, Qwen2_5_VLForConditionalGeneration.from_pretrained)
    model = cast(
        nn.Module,
        load(
            checkpoint.model_id,
            revision=checkpoint.model_revision,
            dtype=dtype,
            device_map=device,
            **({"local_files_only": True, "token": False} if offline else {}),
        ),
    )
    model.eval().requires_grad_(False)
    return model


def inspect_qwen_architecture(model: nn.Module) -> QwenArchitecture:
    """Resolve and validate the exact Transformers 5.17 Qwen2.5-VL module layout."""
    config = _member(model, "config")
    if _member(config, "model_type") != "qwen2_5_vl":
        raise QwenAdapterError("model config must have model_type='qwen2_5_vl'")
    base = _module(_member(model, "model"), "model")
    language = _module(_member(base, "language_model"), "model.language_model")
    vision = _module(_member(base, "visual"), "model.visual")
    layers_value = _member(language, "layers")
    if not isinstance(layers_value, nn.ModuleList):
        raise QwenAdapterError("model.language_model.layers must be a module list")
    layers = tuple(layers_value)
    text_config = _member(config, "text_config")
    vision_config = _member(config, "vision_config")
    hidden_size = _positive_int(_member(text_config, "hidden_size"), "text hidden size")
    configured_layers = _positive_int(_member(text_config, "num_hidden_layers"), "text layer count")
    if len(layers) != configured_layers:
        raise QwenAdapterError("decoder block count does not match text config")
    merge_size = _positive_int(
        _member(vision_config, "spatial_merge_size"), "vision spatial merge size"
    )
    vision_output = _positive_int(
        _member(vision_config, "out_hidden_size"), "vision output hidden size"
    )
    if vision_output != hidden_size:
        raise QwenAdapterError("visual merger output must match language hidden size")
    return QwenArchitecture(
        decoder_blocks=layers,
        final_norm=_module(_member(language, "norm"), "model.language_model.norm"),
        vision_encoder=vision,
        visual_merger=_module(_member(vision, "merger"), "model.visual.merger"),
        hidden_size=hidden_size,
        spatial_merge_size=merge_size,
        image_token_id=_positive_int(_member(config, "image_token_id"), "image token ID"),
        video_token_id=_positive_int(_member(config, "video_token_id"), "video token ID"),
        vision_start_token_id=_positive_int(
            _member(config, "vision_start_token_id"), "vision-start token ID"
        ),
        vision_end_token_id=_positive_int(
            _member(config, "vision_end_token_id"), "vision-end token ID"
        ),
    )


def prepare_qwen_input(
    processor: object,
    config: object,
    text: str,
    *,
    image: Image.Image | None = None,
    teacher_response: str | None = None,
) -> PreparedQwenInput:
    """Prepare text or one-image input exclusively through the official chat processor."""
    if not text.strip():
        raise QwenAdapterError("text prompt must not be empty")
    if image is not None and not isinstance(image, Image.Image):
        raise QwenAdapterError(
            "image must be exactly one PIL image; batches and videos are unsupported"
        )
    if teacher_response is not None and not teacher_response:
        raise QwenAdapterError("teacher response must not be empty")

    content: list[dict[str, object]] = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": text})
    user_messages: list[dict[str, object]] = [{"role": "user", "content": content}]
    user_only = _apply_template(processor, user_messages, generation_prompt=False)
    prompt = _apply_template(processor, user_messages, generation_prompt=True)
    prepared = prompt
    if teacher_response is not None:
        prepared = _apply_template(
            processor,
            [
                *user_messages,
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": teacher_response}],
                },
            ],
            generation_prompt=False,
        )

    input_ids = _required_tensor(prepared, "input_ids")
    attention_mask = _required_tensor(prepared, "attention_mask")
    modality_ids = _required_tensor(prepared, "mm_token_type_ids")
    if input_ids.shape[0] != 1:
        raise QwenAdapterError("only batch size one is supported")
    if any(name in prepared for name in ("pixel_values_videos", "video_grid_thw")):
        raise QwenAdapterError("video inputs are not supported")

    image_token_id = _positive_int(_member(config, "image_token_id"), "image token ID")
    vision_config = _member(config, "vision_config")
    merge_size = _positive_int(
        _member(vision_config, "spatial_merge_size"), "vision spatial merge size"
    )
    _validate_visual_fields(prepared, image is not None, image_token_id, merge_size)

    tokenizer = _member(processor, "tokenizer")
    user_tokens = _encode(tokenizer, text)
    response_tokens = _encode(tokenizer, teacher_response) if teacher_response is not None else []
    special_ids_value = _member(tokenizer, "all_special_ids")
    if not isinstance(special_ids_value, Sequence) or not all(
        isinstance(value, int) for value in special_ids_value
    ):
        raise QwenAdapterError("tokenizer all_special_ids must be an integer sequence")
    positions = map_qwen_positions(
        input_ids,
        attention_mask,
        modality_ids,
        user_token_ids=[user_tokens],
        user_only_ids=[_active_ids(user_only)],
        generation_prompt_ids=[_active_ids(prompt)],
        response_token_ids=[response_tokens],
        image_token_id=image_token_id,
        special_token_ids=cast(Sequence[int], special_ids_value),
    )
    return PreparedQwenInput(
        model_inputs={name: value for name, value in prepared.items() if isinstance(value, Tensor)},
        positions=positions,
    )


@torch.inference_mode()
def inference_logits(
    model: nn.Module,
    prepared: PreparedQwenInput,
    *,
    device: torch.device | str,
) -> Tensor:
    """Run a deterministic full prefill with gradients and KV caching disabled."""
    return _forward_logits(model, prepared, device=device)


def gradient_logits(
    model: nn.Module,
    prepared: PreparedQwenInput,
    *,
    device: torch.device | str,
) -> Tensor:
    """Run a full prefill with activation gradients enabled and model weights frozen."""
    if not torch.is_grad_enabled():
        raise QwenAdapterError("gradient mode requires torch gradient tracking")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise QwenAdapterError("gradient mode requires frozen model parameters")
    return _forward_logits(model, prepared, device=device)


def _forward_logits(
    model: nn.Module,
    prepared: PreparedQwenInput,
    *,
    device: torch.device | str,
) -> Tensor:
    call = cast(Any, model)
    output = call(**prepared.on(device), use_cache=False, return_dict=True)
    logits = _member(output, "logits")
    if not isinstance(logits, Tensor) or logits.ndim != 3:
        raise QwenAdapterError("model output logits must have [batch, sequence, vocabulary] shape")
    return logits


def _apply_template(
    processor: object, messages: list[dict[str, object]], *, generation_prompt: bool
) -> Mapping[str, Tensor]:
    apply = cast(Any, _member(processor, "apply_chat_template"))
    result = apply(
        messages,
        tokenize=True,
        add_generation_prompt=generation_prompt,
        return_dict=True,
        return_tensors="pt",
    )
    if not isinstance(result, Mapping):
        raise QwenAdapterError("official processor must return a tensor mapping")
    return cast(Mapping[str, Tensor], result)


def _validate_visual_fields(
    prepared: Mapping[str, Tensor], has_image: bool, image_token_id: int, merge_size: int
) -> None:
    input_ids = _required_tensor(prepared, "input_ids")
    modality_ids = _required_tensor(prepared, "mm_token_type_ids")
    if not has_image:
        if bool(input_ids.eq(image_token_id).any()) or any(
            key in prepared for key in ("pixel_values", "image_grid_thw")
        ):
            raise QwenAdapterError("text-only preparation unexpectedly contains image fields")
        return
    pixel_values = _required_tensor(prepared, "pixel_values")
    grid = _required_tensor(prepared, "image_grid_thw")
    if pixel_values.ndim != 2 or grid.shape != (1, 3):
        raise QwenAdapterError("one image must produce pixel_values and one [T,H,W] grid row")
    expected = int(grid.prod().item()) // (merge_size**2)
    actual = int(input_ids.eq(image_token_id).sum().item())
    modality_count = int(modality_ids.eq(1).sum().item())
    if expected <= 0 or actual != expected or modality_count != expected:
        raise QwenAdapterError(
            "image token count must equal grid volume divided by merge_size squared"
        )


def _active_ids(prepared: Mapping[str, Tensor]) -> list[int]:
    ids = _required_tensor(prepared, "input_ids")
    mask = _required_tensor(prepared, "attention_mask").bool()
    if ids.shape[0] != 1:
        raise QwenAdapterError("template boundary preparation must have batch size one")
    return cast(list[int], ids[0, mask[0]].tolist())


def _encode(tokenizer: object, text: str | None) -> list[int]:
    if text is None:
        return []
    encode = cast(Any, _member(tokenizer, "encode"))
    result = encode(text, add_special_tokens=False)
    if not isinstance(result, list) or not all(isinstance(value, int) for value in result):
        raise QwenAdapterError("tokenizer.encode must return integer token IDs")
    return cast(list[int], result)


def _required_tensor(values: Mapping[str, Tensor], name: str) -> Tensor:
    value = values.get(name)
    if not isinstance(value, Tensor):
        raise QwenAdapterError(f"official processor output is missing tensor field {name!r}")
    return value


def _member(value: object, name: str) -> object:
    try:
        return getattr(value, name)
    except AttributeError as exc:
        raise QwenAdapterError(f"missing required Qwen member {name!r}") from exc


def _module(value: object, label: str) -> nn.Module:
    if not isinstance(value, nn.Module):
        raise QwenAdapterError(f"{label} must be a torch module")
    return value


def _positive_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise QwenAdapterError(f"{label} must be a positive integer")
    return value
