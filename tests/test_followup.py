"""Check teacher batching against exact causal scores and scope the source hook."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

import vlm_jspace.followup as followup
from vlm_jspace.models import PreparedQwenInput, QwenSequencePositions


def test_admission_forecast_includes_pair_preparation_wall_time(monkeypatch, tmp_path) -> None:
    import json

    times = iter((0.0, 10.0, 10.0))
    monkeypatch.setattr(followup.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(followup.shutil, "disk_usage", lambda _: SimpleNamespace(free=3 * 1024**3))
    budget = followup.StageBudget(tmp_path, 1000, 1000)
    budget.samples = [0.01] * 50
    budget.check(50)
    benchmark = json.loads((tmp_path / "benchmark.json").read_text())
    assert benchmark["seconds_per_cell"] == 0.2
    assert benchmark["projected_seconds_with_25pct_buffer"] == 237.5
    assert benchmark["completed_logical_cells"] == 50 and budget.admitted


def test_batched_teacher_scores_exact_source_hook_and_noop_parity(monkeypatch) -> None:
    prefix = [1, 2, 3, 4]

    def prepared(response_index: int | None) -> PreparedQwenInput:
        suffix = [] if response_index is None else list(range(5, 6 + response_index))
        ids = torch.tensor([prefix + suffix])
        positions = [torch.zeros_like(ids, dtype=torch.bool) for _ in range(6)]
        positions[0][:, 1] = True
        positions[1][:, 2] = True
        positions[2][:, 3] = True
        positions[3][:, 4:] = True
        return PreparedQwenInput(
            {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": positions[0].long(),
                "pixel_values": torch.arange(8).reshape(4, 2).float(),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            },
            QwenSequencePositions(*positions),
        )

    class ToyCausalModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Identity() for _ in range(23)])
            self.config = SimpleNamespace()
            self.head = torch.arange(48).reshape(16, 3).float() / 100

        def forward(
            self,
            input_ids,
            attention_mask,
            pixel_values,
            image_grid_thw,
            mm_token_type_ids,
            use_cache,
            logits_to_keep=0,
        ):
            assert use_cache is False
            assert image_grid_thw.shape == (len(input_ids), 3)
            assert pixel_values.shape == (4 * len(input_ids), 2)
            values = input_ids.float()
            hidden = torch.stack([values, values / 2, torch.ones_like(values)], dim=-1)
            hidden = hidden * attention_mask[..., None]
            for block in self.blocks:
                hidden = block(hidden)
            logits = hidden.cumsum(dim=1) @ self.head.T
            indices = (
                slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            )
            return SimpleNamespace(logits=logits[:, indices])

        def generate(self, **kwargs):
            ids = kwargs["input_ids"]
            for _ in range(2):
                current = {
                    **kwargs,
                    "input_ids": ids,
                    "attention_mask": torch.ones_like(ids),
                    "mm_token_type_ids": F.pad(
                        kwargs["mm_token_type_ids"], (0, ids.shape[1] - len(prefix))
                    ),
                }
                output = self.forward(
                    **{
                        k: v
                        for k, v in current.items()
                        if k
                        in {
                            "input_ids",
                            "attention_mask",
                            "mm_token_type_ids",
                            "pixel_values",
                            "image_grid_thw",
                            "use_cache",
                        }
                    },
                    logits_to_keep=1,
                )
                ids = torch.cat([ids, output.logits[:, -1].argmax(dim=-1)[:, None]], dim=1)
            return ids

    model = ToyCausalModel()
    tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **kwargs: '{"labels":["dent"]}')
    runtime = SimpleNamespace(
        model=model,
        processor=SimpleNamespace(tokenizer=tokenizer),
        device=torch.device("cpu"),
        architecture=SimpleNamespace(decoder_blocks=model.blocks),
        prepare=lambda image, prompt: prepared(None),
    )

    def prepare_teacher(processor, config, text, *, image, teacher_response):
        return prepared(list(followup.CANONICAL.values()).index(teacher_response))

    monkeypatch.setattr(followup, "prepare_qwen_input", prepare_teacher)
    candidates = [prepared(index) for index in range(7)]
    batched, response_positions, index = followup.batch_scoring_inputs(candidates, 0)
    assert index == 3 and batched["input_ids"].shape == (7, 11)
    assert torch.equal(
        batched["pixel_values"], candidates[0].model_inputs["pixel_values"].repeat(7, 1)
    )
    assert batched["attention_mask"][0, 5:].sum() == 0
    assert batched["mm_token_type_ids"][0, 5:].sum() == 0
    image = Image.new("RGB", (2, 2))
    scores, _ = followup.continuation_scores(runtime, image, "closed_v1")
    singles, _ = followup.continuation_scores(runtime, image, "closed_v1", candidate_batch_size=1)
    raw = model(**batched, use_cache=False).logits
    for row, label in enumerate(followup.CANONICAL):
        positions = response_positions[row]
        expected = (
            F.log_softmax(raw[row, positions - 1], dim=-1)
            .gather(1, batched["input_ids"][row, positions, None])
            .sum()
        )
        assert scores[label]["token_count"] == row + 1
        assert scores[label]["log_likelihood"] == pytest.approx(float(expected), abs=1e-5)
        assert scores[label]["log_likelihood"] == pytest.approx(
            singles[label]["log_likelihood"], abs=1e-5
        )

    # Exercise BF16 addition at exactly one absolute source index in a batch.
    hidden = torch.ones(7, 11, 3, dtype=torch.bfloat16)
    delta = torch.tensor([0.125, -0.25, 0.5], dtype=torch.bfloat16)
    with followup.position_hook(runtime, 3, delta=delta) as trace:
        changed = model.blocks[22](hidden)
        expected = hidden.clone()
        expected[:, 3] += delta
        assert torch.equal(changed, expected)
        assert torch.equal(trace["source"], hidden[0, 3])
        assert len(trace["applied_norms"]) == 7
    assert not model.blocks[22]._forward_hooks
    clean_state = torch.tensor([2, 3, 4], dtype=torch.bfloat16)
    with followup.position_hook(runtime, 3, clean_state=clean_state):
        replaced = model.blocks[22](hidden)
        assert torch.equal(replaced[:, 3], clean_state.expand(7, 3))
        assert torch.equal(replaced[:, :3], hidden[:, :3])
        assert torch.equal(replaced[:, 4:], hidden[:, 4:])
    with pytest.raises(ValueError, match="remain finite"):
        with followup.position_hook(runtime, 3, delta=torch.full((3,), float("nan"))):
            model.blocks[22](hidden)
    assert not model.blocks[22]._forward_hooks

    baseline, source, grid = followup.evaluate_condition(runtime, image, "closed_v1")
    noop, _, _ = followup.evaluate_condition(runtime, image, "closed_v1", hook=True)
    zero, _, _ = followup.evaluate_condition(
        runtime, image, "closed_v1", hook=True, delta=torch.zeros_like(source), expected_grid=grid
    )
    assert followup.parity_matches(baseline, noop) and followup.parity_matches(baseline, zero)
    assert zero["actual_applied_norms"] and max(zero["actual_applied_norms"]) == 0
    assert not model.blocks[22]._forward_hooks
    modified = prepared(0)
    modified.model_inputs["input_ids"][0, 2] = 15
    with pytest.raises(ValueError, match="exact prompt prefix"):
        followup.batch_scoring_inputs([candidates[0], modified], 0)
    modified = prepared(0)
    modified.model_inputs["image_grid_thw"][0, 1] = 3
    with pytest.raises(ValueError, match="visual preprocessing"):
        followup.batch_scoring_inputs([candidates[0], modified], 0)


def test_gpu_qa_only_accepts_frozen_eligible_training_cases() -> None:
    import runpy
    from pathlib import Path

    namespace = runpy.run_path(
        Path(__file__).resolve().parents[1] / "scripts/check_followup_causal.py"
    )
    select = namespace["training_qa_cases"]
    rows = [
        {"identity": identity, "split": split, "eligible": True}
        for identity, split in (
            ("train:1", "train"),
            ("train:2", "train"),
            ("validation:1", "validation"),
            ("test:1", "test"),
        )
    ]
    manifest = {"images": rows, "subsets": {"concept_discovery": ["train:1", "train:2"]}}
    protocol = {"cohorts": {"development": {"image_ids": ["train:2", "train:1"]}}}
    assert [row["identity"] for row in select(manifest, protocol)] == ["train:2", "train:1"]
    for identity in ("validation:1", "test:1", "train:1", "unknown"):
        invalid = {"cohorts": {"development": {"image_ids": [identity, "train:1"]}}}
        with pytest.raises(ValueError, match="development train"):
            select(manifest, invalid)


def test_controls_match_actual_j_norm_after_bfloat16_addition() -> None:
    generator = torch.Generator().manual_seed(17)
    source = (torch.randn(3584, generator=generator) * 4).bfloat16()
    component = torch.randn(3584, generator=generator)
    delta, reference = followup.j_reference_delta(source, component)
    actual_j = float(((source + delta.reshape(-1)).float() - source.float()).norm())
    assert reference["norm_matching_eligible"]
    assert reference["requested_actual_norm"] == actual_j
    assert actual_j <= 0.02 * float(source.float().norm())
    for _ in range(3):
        control, metadata = followup.calibrated_delta(
            source, torch.randn(3584, generator=generator), actual_j
        )
        actual_control = float(((source + control.reshape(-1)).float() - source.float()).norm())
        assert metadata["norm_matching_eligible"]
        assert abs(actual_control - actual_j) <= 0.01 * actual_j


def test_lamp_cohort_validates_its_filtered_manifest_without_refreezing() -> None:
    manifest = {
        "images": [
            {
                "identity": "validation:1",
                "split": "validation",
                "eligible": True,
                "labels": ["lamp broken"],
            },
            {
                "identity": "validation:2",
                "split": "validation",
                "eligible": True,
                "labels": ["dent"],
            },
        ]
    }
    lamp_manifest = {"images": manifest["images"][:1]}
    protocol = {
        "cohorts": {
            "restoration": {
                "image_ids": ["validation:1"],
                "split": "validation",
                "source_manifest_sha256": followup.stable_hash(lamp_manifest),
            }
        }
    }
    followup.validate_cohort_sources(protocol, manifest)
    protocol["cohorts"]["restoration"]["image_ids"] = ["validation:2"]
    with pytest.raises(ValueError, match="frozen eligible selection"):
        followup.validate_cohort_sources(protocol, manifest)


def test_zero_or_unrepresentable_pair_preserves_reference_arms_and_runtime_errors(
    monkeypatch,
) -> None:
    source = torch.ones(3, dtype=torch.bfloat16)
    dictionaries = {name: torch.eye(3) for name in ("jspace", "ordinary")}
    ids = torch.arange(3)
    plan = followup.restoration_pair_patches(source, torch.zeros(3), dictionaries, ids)
    assert plan["j_delta"] is None and not plan["decomposition"]
    assert set(plan["failures"]) == set(followup.BOUNDED_ARMS)
    assert set(followup.RESTORATION_ARMS) - set(plan["failures"]) == {
        "clean",
        "corrupted",
        "no_op",
        "zero",
        "full_clean_state",
    }
    assert all("sparse_decomposition_ineligible" in reason for reason in plan["failures"].values())

    def quantized_out(source, component):
        raise followup.JSpaceError("model-dtype change cannot match this norm")

    monkeypatch.setattr(followup, "j_reference_delta", quantized_out)
    plan = followup.restoration_pair_patches(
        source, torch.tensor([1.0, 0.0, 0.0]), dictionaries, ids
    )
    assert plan["decomposition"] and plan["j_delta"] is None
    assert all("j_reference_norm_ineligible" in reason for reason in plan["failures"].values())
    torch.testing.assert_close(
        plan["decomposition"]["jspace"].component, torch.tensor([1.0, 0.0, 0.0])
    )

    def unrelated_runtime_error(*args, **kwargs):
        raise RuntimeError("unexpected model/runtime fault")

    monkeypatch.setattr(followup, "nonnegative_gradient_pursuit", unrelated_runtime_error)
    with pytest.raises(RuntimeError, match="unexpected model"):
        followup.restoration_pair_patches(source, torch.ones(3), dictionaries, ids)
