"""Presentation selection must retain measured controls and their provenance."""

import json

import pytest
from PIL import Image

from vlm_jspace import experiments
from vlm_jspace.artifacts import sha256_file
from vlm_jspace.demo import (
    behavior_summary,
    build_app,
    concept_table,
    perturbation_table,
    primary_readouts,
    saved_result,
)


def test_primary_readouts_use_largest_compatible_lens_and_baseline_provenance():
    common = {
        "record_type": "readouts",
        "split": "validation",
        "condition": "original",
        "model_revision": "frozen",
        "image_id": "validation:1",
        "behavior_prompt_id": "closed_v1",
        "protocol": "label_free",
        "prompt_id": "label_free_v1",
        "layer": 26,
        "position": "pre_generation",
        "class_name": "dent",
        "source_stage": "baseline",
        "run_id": "baseline",
    }
    ordinary = {**common, "method": "ordinary"}
    jacobian = {**common, "method": "jacobian", "lens_prompts": 100, "lens_hash": "J100"}
    rows = [
        {**ordinary, "source_stage": "grounding", "run_id": "later-grounding"},
        {**jacobian, "lens_prompts": 1, "lens_hash": "J1"},
        {**jacobian, "lens_prompts": 200, "lens_hash": "DEBUG", "source_stage": "benchmark"},
        {**jacobian, "lens_prompts": 500, "lens_hash": "OTHER", "model_revision": "other"},
        ordinary,
        jacobian,
        {**jacobian, "condition": "blank"},
        {**jacobian, "split": "train"},
    ]
    selected = primary_readouts(rows, "frozen")
    assert selected == [jacobian, ordinary]
    assert all(row["run_id"] == "baseline" for row in selected)


def test_saved_result_prefers_primary_validation_without_hiding_failed_parses():
    common = {
        "record_type": "predictions",
        "image_id": "validation:1",
        "prompt_id": "closed_v1",
        "condition": "original",
    }
    baseline = {
        **common,
        "split": "validation",
        "experiment_stage": "baseline",
        "run_id": "a",
        "parse_success": False,
    }
    rows = [
        {**baseline, "experiment_stage": "grounding", "run_id": "z", "parse_success": True},
        {**baseline, "condition": "shuffled", "run_id": "zz"},
        baseline,
    ]
    assert saved_result(rows, "validation:1", "closed_v1") == baseline


def test_readable_tables_keep_protocols_separate_and_flag_unusable_random_controls():
    readouts = [
        {
            "protocol": protocol,
            "class_name": "dent",
            "layer": 26,
            "position": "pre_generation",
            "method": method,
            "rank": rank,
            "score": -4.56789,
        }
        for protocol, offset in [("closed_set", 0), ("label_free", 10)]
        for method, rank in [("ordinary", 7 + offset), ("jacobian", 3 + offset)]
    ]
    assert concept_table(readouts, "closed_set") == [["dent", 7, 3, -4.5679, -4.5679]]
    assert concept_table(readouts, "label_free")[0][1:3] == [17, 13]
    controls = [
        {
            "condition": "random",
            "strength": 0.01,
            "actual_applied_intervention_norm": 0.2,
            "usable_for_beyond_random_sensitivity": False,
        },
        {"condition": "positive", "strength": 0.02},
        {"condition": "baseline", "strength": None, "max_abs_logit_change": 0.0},
    ]
    table = perturbation_table(controls, "0.01")
    assert len(table) == 2
    assert table[0][0] == "baseline"
    assert table[1][5:] == [0.2, "Unusable"]


def test_behavior_summary_reports_failures_and_explicit_mock_scope():
    summary = behavior_summary(
        {
            "image_id": "authored",
            "true_labels": ["dent"],
            "predicted_labels": [],
            "parse_success": False,
            "exact_set_correct": False,
            "latency_seconds": 1.234,
            "model_revision": "frozen",
            "qa_mock": True,
            "generated_text": "<script>bad</script>",
        }
    )
    assert "Predicted labels:** Unavailable" in summary
    assert "Valid JSON:** No" in summary
    assert "1.23 seconds" in summary
    assert "not model measurements" in summary
    assert "<script>" not in summary
    assert "Peak allocated GPU memory:** Unknown" in summary
    assert "Run ID:** `Unknown`" in summary


def test_behavior_summary_displays_only_existing_memory_and_run_provenance():
    summary = behavior_summary(
        {
            "predicted_labels": [],
            "parse_success": True,
            "peak_vram_bytes": 5 * 1024**3,
            "run_id": "baseline-frozen",
        }
    )
    assert "Peak allocated GPU memory:** 5.00 GiB" in summary
    assert "Run ID:** `baseline-frozen`" in summary


def test_layer_change_preserves_live_upload_and_its_measured_norm(tmp_path):
    pytest.importorskip("gradio")
    app = build_app(tmp_path)
    image_config = next(
        component["props"]
        for component in app.get_config_file()["components"]
        if component["props"].get("label") == "Private authorized image"
    )
    assert image_config["interactive"] is False
    inspect_current = next(
        event.fn for event in app.fns.values() if event.fn.__name__ == "inspect_current"
    )
    assessment = {
        "image_id": "user-upload",
        "predicted_labels": [],
        "parse_success": True,
        "residual_norms": [{"layer": 11, "position": "pre_generation", "residual_norm": 3.25}],
    }
    payload = {"mode": "live inference", "assessment": assessment}
    output = inspect_current("saved-example", "closed_v1", "11", "pre_generation", "0.01", payload)
    assert output[0] == {"__type__": "update"}
    assert output[1] == assessment
    assert output[4]["mode"] == "live inference"
    assert "3.250" in output[8]
    app.close()


def test_upload_matching_frozen_test_hash_is_rejected_before_runtime(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    upload = tmp_path / "authored.png"
    Image.new("RGB", (4, 4), "red").save(upload)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "identity": "test:authored-guard-fixture",
                        "split": "test",
                        "eligible": True,
                        "relative_path": "never-open-this-test-file.png",
                        "source_content_sha256": sha256_file(upload),
                    }
                ]
            }
        )
    )
    creations = []

    class UnexpectedRuntime:
        def __init__(self, *args, **kwargs):
            creations.append(True)
            raise AssertionError("Runtime must not be created for a frozen test upload")

    monkeypatch.setattr(experiments, "ExperimentRuntime", UnexpectedRuntime)
    app = build_app(tmp_path, tmp_path, manifest)
    assess = next(event.fn for event in app.fns.values() if event.fn.__name__ == "assess")
    try:
        with pytest.raises(Exception, match="frozen test split"):
            assess(str(upload), "closed_v1", "user-upload")
        assert creations == []
    finally:
        app.close()
