from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from vlm_jspace.models.positions import PositionMappingError, map_qwen_positions
from vlm_jspace.models.qwen_vl import (
    QwenAdapterError,
    inspect_qwen_architecture,
    prepare_qwen_input,
)


class FakeTokenizer:
    all_special_ids = [70, 71, 77, 90, 91, 92, 93, 94]

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return {
            "inspect damage": [11, 12],
            "small dent": [21, 22],
        }[text]


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
        return_tensors: str,
    ) -> dict[str, Tensor]:
        assert tokenize and return_dict and return_tensors == "pt"
        user_content = messages[0]["content"]
        image = next((item["image"] for item in user_content if item["type"] == "image"), None)
        text = next(item["text"] for item in user_content if item["type"] == "text")
        ids = [90, 91]
        types = [0, 0]
        if image is not None:
            ids.extend([70, 77, 77, 71])
            types.extend([0, 1, 1, 0])
        ids.extend([*self.tokenizer.encode(text, add_special_tokens=False), 92])
        types.extend([0, 0, 0])
        if add_generation_prompt or len(messages) == 2:
            ids.extend([93, 94])
            types.extend([0, 0])
        if len(messages) == 2:
            response = messages[1]["content"][0]["text"]
            response_ids = self.tokenizer.encode(response, add_special_tokens=False)
            ids.extend([*response_ids, 92])
            types.extend([0] * (len(response_ids) + 1))
        result = {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            "mm_token_type_ids": torch.tensor([types]),
        }
        if image is not None:
            result.update(
                pixel_values=torch.ones(8, 4),
                image_grid_thw=torch.tensor([[1, 2, 4]]),
            )
        return result


def fake_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="qwen2_5_vl",
        image_token_id=77,
        video_token_id=78,
        vision_start_token_id=70,
        vision_end_token_id=71,
        text_config=SimpleNamespace(hidden_size=4, num_hidden_layers=2),
        vision_config=SimpleNamespace(spatial_merge_size=2, out_hidden_size=4),
    )


def test_official_text_and_single_image_preparation_maps_exact_positions() -> None:
    processor = FakeProcessor()

    text_only = prepare_qwen_input(processor, fake_config(), "inspect damage")
    image = prepare_qwen_input(
        processor,
        fake_config(),
        "inspect damage",
        image=Image.new("RGB", (80, 56)),
        teacher_response="small dent",
    )

    assert set(text_only.model_inputs) == {"input_ids", "attention_mask", "mm_token_type_ids"}
    assert not bool(text_only.positions.image.any())
    assert image.model_inputs["image_grid_thw"].tolist() == [[1, 2, 4]]
    assert image.positions.image.nonzero(as_tuple=True)[1].tolist() == [3, 4]
    assert image.positions.user_text.nonzero(as_tuple=True)[1].tolist() == [6, 7]
    assert image.positions.assistant_prefix.nonzero(as_tuple=True)[1].tolist() == [9, 10]
    assert image.positions.response.nonzero(as_tuple=True)[1].tolist() == [11, 12]
    assert image.positions.final_user.tolist() == [7]
    assert image.positions.pre_generation.tolist() == [10]
    assert image.positions.special[0, 2:6].tolist() == [True, True, True, True]


def test_preparation_rejects_empty_text_multiple_images_and_bad_grid_count() -> None:
    processor = FakeProcessor()
    with pytest.raises(QwenAdapterError, match="must not be empty"):
        prepare_qwen_input(processor, fake_config(), " ")
    with pytest.raises(QwenAdapterError, match="exactly one PIL image"):
        prepare_qwen_input(processor, fake_config(), "inspect damage", image=[])  # type: ignore[arg-type]

    processor.apply_chat_template = lambda *args, **kwargs: {  # type: ignore[method-assign]
        "input_ids": torch.tensor([[90, 77, 92]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
        "pixel_values": torch.ones(8, 4),
        "image_grid_thw": torch.tensor([[1, 2, 4]]),
    }
    with pytest.raises(QwenAdapterError, match="image token count"):
        prepare_qwen_input(
            processor, fake_config(), "inspect damage", image=Image.new("RGB", (10, 10))
        )


def test_position_mapping_handles_variable_lengths_left_and_right_padding() -> None:
    input_ids = torch.tensor([[90, 11, 12, 92, 93, 94, 0], [0, 90, 11, 92, 93, 94, 0]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 0]])
    types = torch.zeros_like(input_ids)

    positions = map_qwen_positions(
        input_ids,
        attention,
        types,
        user_token_ids=[[11, 12], [11]],
        user_only_ids=[[90, 11, 12, 92], [90, 11, 92]],
        generation_prompt_ids=[[90, 11, 12, 92, 93, 94], [90, 11, 92, 93, 94]],
        response_token_ids=[[], []],
        image_token_id=77,
        special_token_ids=[90, 92, 93, 94],
    )

    assert positions.final_user.tolist() == [2, 2]
    assert positions.pre_generation.tolist() == [5, 5]
    assert positions.padding.tolist() == [
        [False, False, False, False, False, False, True],
        [True, False, False, False, False, False, True],
    ]


def test_position_mapping_rejects_ambiguous_text_and_video() -> None:
    ids = torch.tensor([[11, 11, 93]])
    mask = torch.ones_like(ids)
    with pytest.raises(PositionMappingError, match="exactly once"):
        map_qwen_positions(
            ids,
            mask,
            torch.zeros_like(ids),
            user_token_ids=[[11]],
            user_only_ids=[[11, 11]],
            generation_prompt_ids=[[11, 11, 93]],
            response_token_ids=[[]],
            image_token_id=77,
            special_token_ids=[93],
        )
    with pytest.raises(PositionMappingError, match="video"):
        map_qwen_positions(
            torch.tensor([[78, 93]]),
            torch.ones(1, 2, dtype=torch.long),
            torch.tensor([[2, 0]]),
            user_token_ids=[[78]],
            user_only_ids=[[78]],
            generation_prompt_ids=[[78, 93]],
            response_token_ids=[[]],
            image_token_id=77,
            special_token_ids=[93],
        )


class FakeQwenModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        language = nn.Module()
        language.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        language.norm = nn.LayerNorm(4)
        visual = nn.Module()
        visual.merger = nn.Linear(4, 4)
        base = nn.Module()
        base.language_model = language
        base.visual = visual
        self.model = base
        self.config = fake_config()


def test_architecture_inspection_resolves_verified_module_sites() -> None:
    model = FakeQwenModel()

    architecture = inspect_qwen_architecture(model)

    assert architecture.decoder_blocks == tuple(model.model.language_model.layers)
    assert architecture.final_norm is model.model.language_model.norm
    assert architecture.vision_encoder is model.model.visual
    assert architecture.visual_merger is model.model.visual.merger
    assert (architecture.num_layers, architecture.hidden_size, architecture.spatial_merge_size) == (
        2,
        4,
        2,
    )
