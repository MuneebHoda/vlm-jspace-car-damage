from __future__ import annotations

import argparse
import errno
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from vlm_jspace import experiments as experiment
from vlm_jspace.models import PreparedQwenInput, QwenCheckpoint, QwenSequencePositions


def prepared() -> PreparedQwenInput:
    image = torch.tensor([[True, True, False, False, False]])
    user = torch.tensor([[False, False, True, False, False]])
    prefix = torch.tensor([[False, False, False, True, True]])
    empty = torch.zeros_like(image)
    return PreparedQwenInput(
        {
            "input_ids": torch.tensor([[1, 1, 2, 3, 4]]),
            "attention_mask": torch.ones(1, 5, dtype=torch.long),
            "pixel_values": torch.arange(8, dtype=torch.float32).reshape(2, 4),
        },
        QwenSequencePositions(image, user, prefix, empty, empty, empty),
    )


class AddBlock(nn.Module):
    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + 1


class FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([AddBlock() for _ in range(9)])
        self.fail = False

    def forward(self, input_ids: Tensor, **kwargs: Any) -> Any:
        hidden = input_ids.float().unsqueeze(-1).expand(-1, -1, 4)
        for block in self.blocks:
            hidden = block(hidden)
        return SimpleNamespace(logits=hidden)

    def generate(self, input_ids: Tensor, **kwargs: Any) -> Tensor:
        self.forward(input_ids)
        self.forward(torch.tensor([[5]]))
        if self.fail:
            raise RuntimeError("synthetic generation failure")
        return torch.cat([input_ids, torch.tensor([[5, 6]])], dim=1)


def runtime() -> experiment.ExperimentRuntime:
    result = object.__new__(experiment.ExperimentRuntime)
    result.model = FakeModel()
    result.device = torch.device("cpu")
    result.dtype = torch.float32
    result.layers = tuple(range(9))
    result.architecture = SimpleNamespace(
        decoder_blocks=tuple(result.model.blocks), num_layers=9, hidden_size=4
    )
    result.checkpoint = QwenCheckpoint(
        experiment.MODEL_ID, experiment.REVISION, experiment.REVISION
    )
    result.processor = SimpleNamespace(
        tokenizer=SimpleNamespace(decode=lambda tokens, **kwargs: '{"labels": ["dent", "scratch"]}')
    )
    result.prepare = lambda image, prompt_id: prepared()
    result.model_load_seconds = 0.0
    return result


@pytest.mark.parametrize(
    "text,error",
    [
        ('{"labels": ["dent", "scratch"]}', None),
        ('```json\n{"labels": []}\n```', None),
        ('{"labels": ["unknown"]}', "invalid_damage_labels"),
        ('{"labels": ["dent", "dent"]}', "duplicate_damage_labels"),
        ('{"labels": [], "confidence": 1}', "expected_labels_object"),
        ("this is damage", "invalid_json"),
    ],
)
def test_prediction_parser(text: str, error: str | None) -> None:
    labels, success, actual = experiment.parse_prediction(text)
    assert actual == error and success == (error is None)
    if error:
        assert labels == []


def test_generation_prefix_slicing_is_exact() -> None:
    assert experiment.slice_generated(
        torch.tensor([[1, 2, 3]]), torch.tensor([[1, 2]])
    ).tolist() == [3]
    with pytest.raises(ValueError, match="prefix"):
        experiment.slice_generated(torch.tensor([[1, 4, 3]]), torch.tensor([[1, 2]]))


def test_pooling_and_exact_processor_tensor_identity() -> None:
    inputs = prepared()
    hidden = torch.arange(20).reshape(1, 5, 4).float()
    actual = experiment.pool_residual(hidden, inputs).float()
    torch.testing.assert_close(actual[0], hidden[0, :2].mean(dim=0))
    torch.testing.assert_close(actual[1], hidden[0, 2])
    torch.testing.assert_close(actual[2], hidden[0, 4])
    original = experiment.prepared_input_hash(inputs)
    inputs.model_inputs["pixel_values"][0, 0] += 0.1
    assert experiment.prepared_input_hash(inputs) != original


def test_cached_generation_captures_only_initial_prefill_and_cleans_hooks() -> None:
    model = runtime()
    image = Image.new("RGB", (4, 4))
    result = model.assess_image(image)
    compact = result["compact_activations"]
    assert compact["residuals"].shape == (9, 3, 4)
    assert compact["residuals"].dtype == torch.bfloat16
    assert result["token_counts"]["generated"] == 2
    assert result["predicted_labels"] == ["dent", "scratch"]
    with experiment.compact_activation_capture(
        model.architecture.decoder_blocks, model.layers, prepared()
    ) as explicit:
        model.model.forward(prepared().model_inputs["input_ids"])
    torch.testing.assert_close(compact["residuals"], torch.stack(list(explicit.values())))
    assert all(not block._forward_hooks for block in model.architecture.decoder_blocks)
    model.model.fail = True
    with pytest.raises(RuntimeError, match="synthetic"):
        model.assess_image(image)
    assert all(not block._forward_hooks for block in model.architecture.decoder_blocks)


def test_no_op_zero_and_random_perturbation_invariants() -> None:
    model = runtime()
    result = experiment.perturb_image(model, Image.new("RGB", (4, 4)), strength=0.01)
    assert result["concept_logit_change_rule"] == experiment.CONCEPT_LOGIT_CHANGE_RULE
    rows = {row["condition"]: row for row in result["conditions"]}
    assert rows["no_op"]["max_abs_logit_change"] == 0
    assert rows["zero_strength"]["max_abs_logit_change"] == 0
    assert rows["positive"]["max_abs_logit_change"] > 0
    assert rows["positive"]["intervention_norm"] == pytest.approx(
        rows["random"]["intervention_norm"]
    )
    assert rows["positive"]["intervention_norm"] == pytest.approx(
        rows["negative"]["intervention_norm"]
    )
    assert all(not block._forward_hooks for block in model.architecture.decoder_blocks)


def test_parse_failures_count_in_all_multilabel_metrics() -> None:
    rows = [
        {
            "image_id": "validation:1",
            "prompt_id": "closed_v1",
            "true_labels": ["dent", "scratch"],
            "predicted_labels": ["dent"],
            "parse_success": True,
        },
        {
            "image_id": "validation:2",
            "prompt_id": "closed_v1",
            "true_labels": ["scratch"],
            "predicted_labels": [],
            "parse_success": False,
        },
    ]
    result = experiment.multilabel_metrics(rows)
    assert result["n"] == 2 and result["parse_failures"] == 1
    assert result["micro_recall"] == pytest.approx(1 / 3)
    assert result["micro_f1"] == pytest.approx(0.5)
    assert result["per_class"]["scratch"]["support"] == 2
    assert result["exact_set_accuracy"] == 0


def test_blank_and_deterministic_shuffle_use_displayed_targets() -> None:
    image = Image.new("RGB", (13, 7), "red")
    blank = experiment.blank_image(image)
    assert blank.size == image.size and blank.getpixel((0, 0)) == (127, 127, 127)
    records = [
        {"identity": f"validation:{i}", "labels": [label]}
        for i, label in enumerate(("dent", "scratch", "crack"))
    ]
    mapping = experiment.shuffle_mapping(records)
    assert mapping == experiment.shuffle_mapping(list(reversed(records)))
    assert all(source != donor for source, donor in mapping.items())
    assert set(mapping) == set(mapping.values())


def test_no_test_inference_and_no_incompatible_cohorts() -> None:
    record = {"identity": "validation:1", "split": "validation", "eligible": True}
    manifest = {"images": [record], "subsets": {"validation_tuning": ["validation:1"]}}
    assert experiment.select_records(manifest, "validation") == [record]
    with pytest.raises(ValueError, match="test inference"):
        experiment.select_records(manifest, "test")
    with pytest.raises(ValueError, match="exclusively"):
        experiment.select_records(manifest, "validation", cohort=["test:1"])
    with pytest.raises(ValueError, match="hash"):
        experiment.select_records(
            manifest, "validation", cohort={"source_manifest_sha256": "wrong"}
        )


def test_compact_checkpoint_roundtrip_and_json_metadata(tmp_path: Path) -> None:
    compact = runtime().assess_image(Image.new("RGB", (4, 4))).pop("compact_activations")
    destination = tmp_path / "capture.pt"
    experiment._save_compact(destination, compact)
    actual = torch.load(destination, weights_only=True)
    torch.testing.assert_close(actual["residuals"], compact["residuals"])
    assert actual["hook_location"] == experiment.HOOK_LOCATION
    assert not destination.with_suffix(".tmp").exists()
    result = runtime().assess_image(Image.new("RGB", (4, 4)), capture=False)
    assert "compact_activations" not in result
    json.dumps(result, allow_nan=False)


def test_revision_lock_precedes_any_network_call() -> None:
    with pytest.raises(ValueError, match="frozen"):
        experiment.ExperimentRuntime(QwenCheckpoint(experiment.MODEL_ID, "bad", "bad"))
    assert experiment.source_layers(28) == (0, 4, 7, 11, 15, 19, 22, 26)
    assert len(set(experiment.source_layers(28))) == 8
    assert experiment.source_layers(28)[-1] < 27


def test_private_grounding_run_reuses_exact_donors_and_scores_displayed_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    records = []
    for index, (color, label) in enumerate((("red", "dent"), ("blue", "scratch"))):
        image_path = dataset / f"{index}.png"
        Image.new("RGB", (4, 4), color).save(image_path)
        records.append(
            {
                "identity": f"validation:{index}",
                "split": "validation",
                "eligible": True,
                "relative_path": image_path.name,
                "labels": [label],
                "original_size": [4, 4],
                "source_content_sha256": experiment.sha256_file(image_path),
                "source_annotation_sha256": "a" * 64,
            }
        )
    manifest = tmp_path / "private-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "images": records,
                "subsets": {"validation_tuning": [record["identity"] for record in records]},
            }
        )
    )
    model = runtime()
    calls: list[str] = []

    def assess(image: Image.Image, prompt_id: str, capture: bool) -> dict[str, Any]:
        red, _green, blue = image.getpixel((0, 0))
        labels = ["dent"] if red > blue else ["scratch"]
        calls.append(prompt_id)
        return {
            "predicted_labels": labels,
            "parse_success": True,
            "parse_error": None,
            "generated_text": json.dumps({"labels": labels}),
            "model_revision": experiment.REVISION,
            "processor_revision": experiment.REVISION,
            "prompt_id": prompt_id,
            "prepared_input_sha256": experiment.prepared_input_hash(
                model.prepare(image, prompt_id)
            ),
            "latency_seconds": 0.1,
            "timings": {},
            "token_counts": {},
            "decoding_config": experiment.DECODING,
        }

    model.assess_image = assess
    monkeypatch.setattr(experiment, "ExperimentRuntime", lambda *args: model)
    monkeypatch.setattr(
        experiment,
        "load_cardd_split",
        lambda *args: SimpleNamespace(
            annotation_sha256="a" * 64,
            images=[
                SimpleNamespace(
                    identity=record["identity"],
                    labels=record["labels"],
                    relative_path=Path(record["relative_path"]),
                    width=4,
                    height=4,
                )
                for record in records
            ],
        ),
    )
    import vlm_jspace.concepts

    monkeypatch.setattr(
        vlm_jspace.concepts, "freeze_concepts", lambda *args, **kwargs: {"spec_sha256": "b" * 64}
    )
    args = argparse.Namespace(
        manifest=manifest,
        cohort=None,
        limit=None,
        command="grounding",
        subset="validation",
        deadline=None,
        dataset_root=dataset,
        artifact_root=tmp_path / "private-runs",
        model_id=experiment.MODEL_ID,
        revision=experiment.REVISION,
        device="cpu",
        prompts=1,
        capture=False,
        strength=0.01,
        position="pre_generation",
        layer=None,
        reuse_run=None,
    )
    result = experiment.run(args)
    run_dir = args.artifact_root / result["run_id"]
    cells = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines()]
    assert len(cells) == 6 and len(calls) == 4
    shuffled = [cell for cell in cells if cell["condition"] == "shuffled"]
    assert all(cell["exact_set_correct"] for cell in shuffled)
    assert all(cell["true_labels"] != cell["reference_labels"] for cell in shuffled)
    assert all(cell["reused_computation"] for cell in shuffled)
    assert result["metrics"]["shuffled"]["exact_set_accuracy"] == 1
    assert result["metrics"]["blank"]["classification_accuracy_applicable"] is False
    text = (run_dir / "manifest.json").read_text()
    assert str(dataset) not in text and str(tmp_path) not in text


def test_cached_capture_hardlinks_with_atomic_cross_device_copy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.pt"
    experiment._save_compact(source, {"residuals": torch.arange(12), "condition": "original"})
    original = source.read_bytes()
    linked = tmp_path / "linked" / "capture.pt"
    assert experiment._copy_capture(source, linked) == "hardlink"
    assert linked.stat().st_ino == source.stat().st_ino
    assert linked.read_bytes() == original
    with pytest.raises(ValueError, match="already exists"):
        experiment._copy_capture(source, linked)

    def cross_device(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.EXDEV, "different filesystem")

    monkeypatch.setattr(experiment.os, "link", cross_device)
    copied = tmp_path / "copied" / "capture.pt"
    assert experiment._copy_capture(source, copied) == "copy"
    assert copied.stat().st_ino != source.stat().st_ino
    assert copied.read_bytes() == original and source.read_bytes() == original
    assert not copied.with_suffix(".copy.tmp").exists()
    torch.testing.assert_close(torch.load(copied, weights_only=True)["residuals"], torch.arange(12))


def test_strength_grid_reuses_control_forwards_and_keeps_flat_reporting_schema(
    tmp_path: Path,
) -> None:
    model = runtime()
    calls: list[None] = []
    original_forward = model.model.forward

    def counting_forward(*args: Any, **kwargs: Any) -> Any:
        calls.append(None)
        return original_forward(*args, **kwargs)

    model.model.forward = counting_forward
    grid = experiment.parse_strength_grid("0.0025,0.005,0.01,0.02")
    result = experiment.perturb_image(model, Image.new("RGB", (4, 4)), strengths=grid)
    assert result["strength"] is None and result["strength_grid"] == grid
    assert len(result["conditions"]) == 24 and len(calls) == 15
    for strength in grid:
        rows = [row for row in result["conditions"] if row["strength"] == strength]
        assert {row["condition"] for row in rows} == {
            "baseline",
            "no_op",
            "zero_strength",
            "positive",
            "negative",
            "random",
        }
        for row in rows:
            if row["condition"] in {"no_op", "zero_strength"}:
                assert row["max_abs_logit_change"] == 0
            if row["condition"] in {"positive", "negative", "random"}:
                assert row["actual_applied_intervention_norm"] == pytest.approx(
                    row["intervention_norm"], rel=1e-3
                )
    assert all(not block._forward_hooks for block in model.architecture.decoder_blocks)
    for invalid in ("", "0", "nan", "0.01,0.01", "abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            experiment.parse_strength_grid(invalid)
    from vlm_jspace.reporting import load_completed_runs

    run_dir = tmp_path / "perturb-grid"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "run_id": "perturb-grid",
                "config": {"stage": "perturb"},
                "resources": {"model_revision": experiment.REVISION},
            }
        )
    )
    (run_dir / "predictions.jsonl").write_text(
        json.dumps(
            {
                "image_id": "validation:1",
                "base_image_id": "validation:1",
                "split": "validation",
                "condition": "original",
                **result,
            }
        )
        + "\n"
    )
    flattened = load_completed_runs(tmp_path)[0]["records"]
    assert len(flattened) == 24
    assert all(row["record_type"] == "perturbations" for row in flattened)
    assert all(row["strength"] in grid and "conditions" not in row for row in flattened)


def test_bf16_random_calibration_matches_actual_coordinate_norm_and_flags_quantization_limit() -> (
    None
):
    selected = torch.full((1, 256), 256, dtype=torch.bfloat16)
    selected[0, 0] = 1
    direction = torch.randn(256, generator=torch.Generator().manual_seed(17))
    direction = (direction / direction.norm()).to(torch.bfloat16)
    coordinate = torch.zeros(256, dtype=torch.bfloat16)
    coordinate[0] = 1
    nominal = 0.0025 * float(selected.float().norm())
    target = float(((selected + nominal * coordinate).float() - selected.float()).norm())
    initial = float(((selected + nominal * direction).float() - selected.float()).norm())
    assert abs(initial - target) / target > 0.01
    changed, measured = experiment.calibrate_random_perturbation(
        selected, direction, target, nominal
    )
    actual = float((changed.float() - selected.float()).norm())
    assert actual == measured["calibrated_applied_norm"]
    assert abs(actual - target) / target <= measured["norm_match_tolerance"] == 0.01
    assert measured["norm_matched"] and measured["usable_for_beyond_random_sensitivity"]
    assert changed.dtype == selected.dtype and changed.shape == selected.shape
    assert measured["nominal_requested_scale"] == nominal
    assert measured["calibrated_requested_scale"] != nominal
    _, impossible = experiment.calibrate_random_perturbation(
        torch.tensor([[256]], dtype=torch.bfloat16), torch.ones(1, dtype=torch.bfloat16), 0.25, 1
    )
    assert not impossible["norm_matched"] and not impossible["usable_for_beyond_random_sensitivity"]
    assert impossible["norm_match_error_fraction"] > impossible["norm_match_tolerance"]
