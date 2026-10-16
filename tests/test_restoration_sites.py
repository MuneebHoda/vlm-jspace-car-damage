"""Synthetic causal checks; no checkpoint, CUDA, credentials or licensed images."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from vlm_jspace.models import PreparedQwenInput, QwenSequencePositions
from vlm_jspace.models.restoration import RestorationSite, restoration_hooks, verify_alignment
from vlm_jspace.restoration_sites import answer_candidates, canonical_answer, logit_comparison


def prepared() -> PreparedQwenInput:
    ids = torch.tensor([[10, 99, 99, 99, 99, 20, 21, 22]])
    masks = [torch.zeros_like(ids, dtype=torch.bool) for _ in range(6)]
    masks[0][:, 1:5] = True
    masks[1][:, 5:7] = True
    masks[2][:, 7] = True
    return PreparedQwenInput(
        {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": masks[0].long(),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "pixel_values": torch.ones(16, 3),
        },
        QwenSequencePositions(*masks),
    )


def test_alignment_allows_pixel_changes_but_rejects_discrete_and_dtype_changes():
    clean = prepared()
    corrupt = replace(
        clean, model_inputs={**clean.model_inputs, "pixel_values": torch.zeros(16, 3)}
    )
    audit = verify_alignment(clean, corrupt, spatial_merge_size=2)
    assert audit["passed"] and audit["image_token_count"] == 4
    for field, value in (
        ("input_ids", clean.model_inputs["input_ids"] + 1),
        ("image_grid_thw", torch.tensor([[1, 2, 8]])),
        ("pixel_values", torch.zeros(16, 3, dtype=torch.bfloat16)),
    ):
        invalid = replace(corrupt, model_inputs={**corrupt.model_inputs, field: value})
        with pytest.raises(ValueError, match="mismatch"):
            verify_alignment(clean, invalid, spatial_merge_size=2)
    with pytest.raises(ValueError, match="merged processor grid"):
        verify_alignment(clean, corrupt, spatial_merge_size=1)


def test_scope_selection_uses_actual_semantic_indices():
    item = prepared()
    for scope, expected in (
        ("pre_generation", (7,)),
        ("final_user", (6,)),
        ("image", (1, 2, 3, 4)),
        ("prefix", tuple(range(8))),
    ):
        assert RestorationSite.from_prepared(item, 2, scope).positions == expected
    assert RestorationSite.from_prepared(item, 2, "image", image_positions=[1, 4]).positions == (
        1,
        4,
    )
    with pytest.raises(ValueError, match="non-image"):
        RestorationSite.from_prepared(item, 2, "image", image_positions=[5])
    with pytest.raises(ValueError, match="unique"):
        RestorationSite.from_prepared(item, 2, "image", image_positions=[1, 1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_noop_zero_and_exact_native_state_replacement_at_fixed_growing_positions(dtype):
    blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
    site = RestorationSite.from_prepared(prepared(), 1, "image", image_positions=[1, 4])
    clean = torch.arange(24).reshape(8, 3).to(dtype)
    for length in (8, 10, 15):
        hidden = torch.full((2, length, 3), -1, dtype=dtype)
        for zero in (False, True):
            with restoration_hooks(blocks, [site], zero=zero) as trace:
                actual = blocks[1](hidden)
            assert torch.equal(actual, hidden)
            assert trace.verified_calls == 1 and trace.calls[0]["positions"] == [1, 4]
            assert trace.calls[0]["actual_edit_norms"] == [0.0, 0.0]
        with restoration_hooks(blocks, [site], clean_states={1: clean}) as trace:
            actual = blocks[1](hidden)
        assert torch.equal(actual[:, [1, 4]], clean[[1, 4]].expand(2, -1, -1))
        assert torch.equal(actual[:, [0, 2, 3, 5, 6, 7]], hidden[:, [0, 2, 3, 5, 6, 7]])
        if length > 8:
            assert torch.equal(actual[:, 8:], hidden[:, 8:])
        assert trace.max_state_error == 0 and trace.verified_calls == 1
        expected_norm = (clean[[1, 4]].float() + 1).flatten().norm()
        assert trace.calls[0]["actual_edit_norms"][0] == pytest.approx(float(expected_norm))
    assert not blocks[1]._forward_hooks


def test_cache_only_forward_wrong_dtype_and_out_of_range_fail_with_cleanup():
    block = nn.Identity()
    site = RestorationSite.from_prepared(prepared(), 0, "prefix")
    with pytest.raises(ValueError, match="cache-free"):
        with restoration_hooks([block], [site]):
            block(torch.ones(1, 1, 3))
    with pytest.raises(ValueError, match="dtype"):
        with restoration_hooks([block], [site], clean_states={0: torch.ones(8, 3).bfloat16()}):
            block(torch.ones(1, 8, 3))
    with pytest.raises(ValueError, match="outside"):
        with restoration_hooks([block], [replace(site, layer=1)]):
            pass
    assert not block._forward_hooks


def test_multiple_layers_preserve_registration_order_and_nonfinite_states_are_rejected():
    blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
    sites = [RestorationSite.from_prepared(prepared(), layer, "pre_generation") for layer in (0, 1)]
    states = {0: torch.full((8, 3), 2.0), 1: torch.full((8, 3), 3.0)}
    with restoration_hooks(blocks, sites, clean_states=states) as trace:
        result = blocks[1](blocks[0](torch.zeros(1, 8, 3)))
    assert torch.equal(result[:, 7], torch.full((1, 3), 3.0))
    assert trace.verified_calls == 2
    with pytest.raises(ValueError, match="finite"):
        with restoration_hooks(blocks, sites, clean_states={**states, 1: states[1] * float("nan")}):
            blocks[1](blocks[0](torch.zeros(1, 8, 3)))
    assert all(not block._forward_hooks for block in blocks)


def test_final_block_replacement_reproduces_clean_next_logits_only_at_that_position():
    torch.manual_seed(17)
    block, norm, head = nn.Identity(), nn.LayerNorm(3), nn.Linear(3, 7)
    clean, corrupt = torch.randn(1, 8, 3), torch.randn(1, 8, 3)
    site = RestorationSite.from_prepared(prepared(), 0, "pre_generation")
    expected = head(norm(block(clean)))
    with restoration_hooks([block], [site], clean_states={0: clean[0]}) as trace:
        actual = head(norm(block(corrupt)))
    assert torch.equal(expected[:, 7], actual[:, 7])
    assert trace.max_state_error == 0
    assert not torch.equal(expected[:, 6], actual[:, 6])
    metrics = logit_comparison(expected[0, 7], actual[0, 7])
    assert metrics["max_abs_logit_error"] == 0 and metrics["argmax_equal"]


def test_multilabel_serialization_holds_other_labels_and_order_fixed():
    candidates = answer_candidates(["lamp broken", "scratch", "dent"], ["lamp broken", "dent"])
    assert candidates["annotated"] == '{"labels":["dent","scratch","lamp broken"]}'
    assert candidates["annotated_without_lamp"] == '{"labels":["dent","scratch"]}'
    assert candidates["clean_report_without_lamp"] == '{"labels":["dent"]}'
    with pytest.raises(ValueError, match="unique"):
        canonical_answer(["dent", "dent"])
    with pytest.raises(ValueError, match="lamp"):
        answer_candidates(["dent"], ["lamp broken"])


def test_official_tiny_qwen_final_readout_scoring_and_cache_free_generation(monkeypatch):
    """Random tiny official architecture validates plumbing, never scientific behavior."""
    from types import SimpleNamespace

    from PIL import Image

    transformers = pytest.importorskip("transformers")
    import vlm_jspace.restoration_sites as study
    from vlm_jspace.models.qwen_vl import inspect_qwen_architecture

    torch.manual_seed(17)
    config = transformers.Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_parameters": {"rope_type": "default", "mrope_section": [1, 1, 2]},
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "fullatt_block_indexes": [0],
        },
        image_token_id=99,
        video_token_id=96,
        vision_start_token_id=98,
        vision_end_token_id=97,
    )
    model = transformers.Qwen2_5_VLForConditionalGeneration(config).eval().requires_grad_(False)
    prefix = prepared()
    clean = replace(
        prefix, model_inputs={**prefix.model_inputs, "pixel_values": torch.randn(16, 1176)}
    )
    corrupt = replace(
        prefix, model_inputs={**prefix.model_inputs, "pixel_values": torch.zeros(16, 1176)}
    )
    runtime = SimpleNamespace(
        model=model,
        device=torch.device("cpu"),
        architecture=inspect_qwen_architecture(model),
        processor=SimpleNamespace(
            tokenizer=SimpleNamespace(pad_token_id=0, decode=lambda *a, **k: '{"labels":[]}')
        ),
    )
    audit = study.aligned_rope(runtime, clean, corrupt)
    assert audit["rope_position_ids_equal"] and audit["rope_shape"] == [3, 1, 8]
    clean_logits, states, _ = study.prefill(runtime, clean, layers=[1])
    site = RestorationSite.from_prepared(corrupt, 1, "pre_generation")
    patched, _, trace = study.prefill(runtime, corrupt, site=site, states=states)
    assert torch.equal(clean_logits, patched) and trace["max_state_error"] == 0

    def teacher(processor, config, prompt, *, image, teacher_response):
        suffix = torch.tensor([[4 + ord(char) % 60 for char in teacher_response]])
        ids = torch.cat((corrupt.model_inputs["input_ids"], suffix), dim=1)
        masks = [
            torch.nn.functional.pad(getattr(corrupt.positions, field), (0, suffix.numel()))
            for field in (
                "image",
                "user_text",
                "assistant_prefix",
                "response",
                "padding",
                "special",
            )
        ]
        masks[3][:, 8:] = True
        return PreparedQwenInput(
            {
                **corrupt.model_inputs,
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": masks[0].long(),
            },
            QwenSequencePositions(*masks),
        )

    monkeypatch.setattr(study, "prepare_qwen_input", teacher)
    monkeypatch.setattr(study, "DECODING", {"do_sample": False, "max_new_tokens": 3})
    candidates = answer_candidates(["dent", "lamp broken"], ["lamp broken"])
    image = Image.new("RGB", (56, 56))
    baseline = study.evaluate(runtime, image, "closed_v1", corrupt, candidates, clean_logits)
    for zero in (False, True):
        changed = study.evaluate(
            runtime, image, "closed_v1", corrupt, candidates, clean_logits, site=site, zero=zero
        )
        assert study.parity_check(baseline, changed, 1e-5)["tokens_equal"]
        assert all(call["positions"] == [7] for call in changed["generation"]["trace"]["calls"])
        assert all(
            call["positions"] == [7] for call in changed["scores"]["annotated"]["trace"]["calls"]
        )
    for name, score in baseline["scores"].items():
        teacher_input = teacher(None, None, None, image=image, teacher_response=candidates[name])
        with torch.inference_mode():
            raw = model(**teacher_input.model_inputs, use_cache=False).logits
        positions = teacher_input.positions.response[0].nonzero(as_tuple=True)[0]
        token_ids = teacher_input.model_inputs["input_ids"][0, positions]
        expected = raw[0, positions - 1].float().log_softmax(-1).gather(1, token_ids[:, None]).sum()
        assert score["log_likelihood"] == pytest.approx(float(expected), abs=1e-5)
    assert all(not block._forward_hooks for block in runtime.architecture.decoder_blocks)
