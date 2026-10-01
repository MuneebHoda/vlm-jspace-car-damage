"""Small authored fixtures check sampling and the offline/privacy boundary."""

import gzip
import importlib.util
import json

import pytest
from PIL import Image

from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES
from vlm_jspace.data.cohort import create_cohort, stratified_order
from vlm_jspace.data.manifest import ManifestError
from vlm_jspace.demo import build_app, load_authorized_image, validate_upload
from vlm_jspace.reporting import (
    briefing_slides,
    load_completed_runs,
    sanitize_record,
    viewer_html,
)


def _manifest():
    images = []
    for index in range(48):
        labels = [EXPECTED_DAMAGE_CLASSES[index % 6]]
        if index % 3 == 0:
            labels.append(EXPECTED_DAMAGE_CLASSES[(index + 1) % 6])
        images.append(
            {
                "identity": f"train:{index}",
                "split": "train",
                "eligible": True,
                "original_group_id": f"group:{index}",
                "labels": labels,
                "original_size": [100 + index * 10, 100],
                "region_annotation_ids": list(range(index % 4 + 1)),
            }
        )
    images.append({**images[0], "identity": "test:999", "split": "test"})
    return {"images": images}


def test_stratified_cohorts_are_nested_reproducible_and_multilabel():
    manifest = _manifest()
    small = create_cohort(manifest, 18, "train")
    large = create_cohort(manifest, 30, "train")
    assert large["image_ids"][:18] == small["image_ids"]
    assert (
        create_cohort({"images": list(reversed(manifest["images"]))}, 18, "train")["image_ids"]
        == small["image_ids"]
    )
    assert all(small["summaries"]["per_class"][label] for label in EXPECTED_DAMAGE_CLASSES)
    assert small["summaries"]["label_counts"]["2"] > 0
    assert not any(image_id.startswith("test:") for image_id in large["image_ids"])
    assert create_cohort(manifest, 18, "train")["cohort_sha256"] == small["cohort_sha256"]
    with pytest.raises(ManifestError):
        create_cohort(manifest, 1, "test")
    with pytest.raises(ManifestError):
        create_cohort(manifest, 49, "train")


def test_sampling_groups_deduplicate_original_bytes():
    rows = _manifest()["images"][:-1]
    duplicate = {**rows[0], "identity": "train:duplicate"}
    order = stratified_order([*rows, duplicate])
    assert len(order) == len(rows)
    assert sum(identity in order for identity in [rows[0]["identity"], "train:duplicate"]) == 1


def test_upload_and_authorized_image_boundaries(tmp_path):
    image_path = tmp_path / "authored.png"
    Image.new("RGB", (12, 8), "#7b9ab1").save(image_path)
    validated = validate_upload(image_path)
    assert validated.size == (12, 8)
    validated.close()
    bad = tmp_path / "bad.jpg"
    bad.write_text("This is not an image")
    with pytest.raises(ValueError, match="decode"):
        validate_upload(bad)
    large = tmp_path / "large.png"
    with large.open("wb") as file:
        file.truncate(10 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="10 MiB"):
        validate_upload(large)
    with pytest.raises(ValueError, match="location"):
        load_authorized_image(tmp_path, {"relative_path": "../outside.png"})
    with pytest.raises(ValueError, match="frozen"):
        load_authorized_image(tmp_path, {"relative_path": "authored.png", "split": "test"})


def test_export_recursively_removes_private_data_and_script_injection():
    record = {
        "image_id": "validation:12",
        "token_counts": {"image_tokens": 100},
        "image_bytes": b"private",
        "activation_file": "cache/tensor.pt",
        "nested": {"dataset_root": "/mnt/private/cardd", "secret": "value"},
        "generated_text": "Path /mnt/private/image.jpg and </script><script>alert(1)</script>",
        "value": float("nan"),
    }
    exported = sanitize_record(record)
    encoded = json.dumps(exported, allow_nan=False)
    assert "/mnt/private" not in encoded
    assert "private" not in encoded
    assert "activation_file" not in exported
    assert exported["token_counts"] == {"image_tokens": 100}
    assert exported["value"] is None
    page = viewer_html([record])
    assert "</script><script>alert(1)" not in page
    assert "\\u003c/script>" in page


def test_offline_loader_uses_only_completed_nontest_cells(tmp_path):
    for status in ("completed", "running", "failed"):
        run = tmp_path / status
        run.mkdir()
        (run / "manifest.json").write_text(
            json.dumps(
                {"run_id": status, "status": status, "resources": {"model_revision": "a" * 40}}
            )
        )
        (run / "predictions.jsonl").write_text(
            json.dumps({"image_id": "validation:1", "split": "validation"})
            + "\n"
            + json.dumps({"image_id": "test:1", "split": "test"})
            + "\n"
        )
    runs = load_completed_runs(tmp_path)
    assert len(runs) == 1
    assert len(runs[0]["records"]) == 1
    assert runs[0]["records"][0]["run_id"] == "completed"
    assert runs[0]["records"][0]["model_revision"] == "a" * 40
    slides = briefing_slides(runs, [])
    assert len(slides) == 6
    assert "374-image test split remains frozen" in slides[1]["body"]
    assert "1 / 810" in slides[2]["body"]


def test_train_cohort_respects_reserved_smoke_and_pilot_groups():
    manifest = _manifest()
    permitted = [row["identity"] for row in manifest["images"] if row["split"] == "train"][12:]
    manifest["subsets"] = {"concept_discovery": permitted}
    cohort = create_cohort(manifest, 18, "train")
    assert set(cohort["image_ids"]).issubset(permitted)


def test_completed_perturbations_are_flattened_without_becoming_parse_failures(tmp_path):
    run = tmp_path / "perturb"
    run.mkdir()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "perturb",
                "status": "completed",
                "config": {"stage": "perturb"},
                "resources": {"model_revision": "a" * 40},
            }
        )
    )
    (run / "predictions.jsonl").write_text(
        json.dumps(
            {
                "image_id": "validation:1",
                "split": "validation",
                "condition": "original",
                "layer": 3,
                "strength": 0.01,
                "conditions": [
                    {"condition": "baseline", "max_abs_logit_change": 0.0},
                    {"condition": "random", "max_abs_logit_change": 0.2},
                ],
            }
        )
        + "\n"
    )
    rows = load_completed_runs(tmp_path)[0]["records"]
    assert len(rows) == 2
    assert {row["record_type"] for row in rows} == {"perturbations"}
    assert {row["condition"] for row in rows} == {"baseline", "random"}
    assert all(row["image_condition"] == "original" for row in rows)


def test_gzip_readouts_keep_latest_validation_inspection_and_all_metrics(tmp_path):
    run = tmp_path / "analysis"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"run_id": "analysis", "status": "completed"}))
    metrics = {"groups": [{"lens_prompts": 1}, {"lens_prompts": 5}], "complete": True}
    (run / "metrics.json").write_text(json.dumps(metrics))
    rows = [
        {"split": "validation", "condition": "original", "method": "ordinary"},
        {"split": "validation", "condition": "original", "method": "jacobian", "lens_prompts": 1},
        {"split": "validation", "condition": "original", "method": "jacobian", "lens_prompts": 5},
        {"split": "train", "condition": "original", "method": "jacobian", "lens_prompts": 5},
        {"split": "validation", "condition": "blank", "method": "jacobian", "lens_prompts": 5},
    ]
    with gzip.open(run / "readouts.jsonl.gz", "wt") as stream:
        for row in rows:
            stream.write(json.dumps({"image_id": "validation:1", **row}) + "\n")
    loaded = load_completed_runs(tmp_path)[0]
    assert loaded["readout_source_rows"] == 5
    assert loaded["readout_selected_rows"] == 2
    assert {row["method"] for row in loaded["records"]} == {"ordinary", "jacobian"}
    assert loaded["metrics"] == metrics


def test_briefing_baseline_reports_each_prompt_and_excludes_debug():
    def run(stage, rows):
        return {"manifest": {"config": {"stage": stage, "subset": "validation"}}, "records": rows}

    common = {"record_type": "predictions", "split": "validation", "condition": "original"}
    primary = run(
        "baseline",
        [
            {
                **common,
                "image_id": "validation:1",
                "prompt_id": "closed_v1",
                "parse_success": True,
                "exact_set_correct": True,
            },
            {
                **common,
                "image_id": "validation:1",
                "prompt_id": "closed_v2",
                "parse_success": False,
                "exact_set_correct": False,
            },
        ],
    )
    debug = run("benchmark", [{**common, "image_id": "validation:999", "prompt_id": "closed_v1"}])
    body = briefing_slides([debug, primary], [])[2]["body"]
    assert "1 / 810" in body
    assert "closed_v1: 1 cells; parse 1/1; exact 1/1" in body
    assert "closed_v2: 1 cells; parse 0/1; exact 0/1" in body
    assert "0 / 810" in briefing_slides([debug], [])[2]["body"]


def test_legacy_analysis_resolves_debug_parent_without_modifying_artifacts(tmp_path):
    parent = tmp_path / "benchmark-parent"
    parent.mkdir()
    (parent / "manifest.json").write_text(
        json.dumps({"run_id": parent.name, "status": "completed", "config": {"stage": "benchmark"}})
    )
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "manifest.json").write_text(
        json.dumps({"run_id": "analysis", "status": "completed", "parent_run_ids": [parent.name]})
    )
    record = {
        "source_run_id": parent.name,
        "image_id": "validation:1",
        "split": "validation",
        "condition": "original",
        "method": "ordinary",
    }
    canonical = analysis / "readouts.jsonl"
    canonical.write_text(json.dumps(record) + "\n")
    before = canonical.read_bytes()
    loaded = load_completed_runs(tmp_path)
    run = next(run for run in loaded if run["manifest"]["run_id"] == "analysis")
    assert run["source_stages"] == ["benchmark"]
    assert run["records"][0]["experiment_stage"] == "benchmark"
    assert "Completed readout records: 0" in briefing_slides(loaded, [])[4]["body"]
    assert canonical.read_bytes() == before


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="optional demo group")
def test_gradio_live_result_image_survives_cleanup_without_gpu(tmp_path, monkeypatch):
    import torch

    import vlm_jspace.experiments as experiments

    class FakeRuntime:
        def __init__(self, checkpoint, device):
            assert device == "cuda"

        def assess_image(self, image, prompt_id, capture):
            return {
                "generated_text": '{"labels":[]}',
                "predicted_labels": [],
                "parse_success": True,
                "prompt_id": prompt_id,
                "compact_activations": {
                    "layers": [1, 2],
                    "positions": ["image_mean", "final_user", "pre_generation"],
                    "residuals": torch.ones(2, 3, 4),
                },
            }

    monkeypatch.setattr(experiments, "ExperimentRuntime", FakeRuntime)
    image_path = tmp_path / "authored.png"
    Image.new("RGB", (12, 8), "white").save(image_path)
    app = build_app(tmp_path)
    assess = next(event.fn for event in app.fns.values() if event.fn.__name__ == "assess")
    output = assess(str(image_path), "closed_v1", "")
    assert output[0].getpixel((0, 0)) == (255, 255, 255)
    assert "compact_activations" not in output[1]
    assert len(output[1]["residual_norms"]) == 6
    assert output[1]["residual_norms"][0]["residual_norm"] == 2
    app.close()
