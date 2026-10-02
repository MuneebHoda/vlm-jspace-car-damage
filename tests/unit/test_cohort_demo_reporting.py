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
    _exclusive_replaced_retention,
    _inspection_records,
    _paired_class_figures,
    _paired_sensitivity_figures,
    aggregate_readouts,
    briefing_slides,
    completion_inventory,
    load_completed_runs,
    package_results,
    sanitize_record,
    scientific_summary,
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
        "token_counts": {"image": 100, "prompt": 175, "user_text": 75, "generated": 8},
        "image_bytes": b"private",
        "peak_vram_bytes": 17_000_000_000,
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
    assert exported["token_counts"] == record["token_counts"]
    assert exported["value"] is None
    assert exported["peak_vram_bytes"] == 17_000_000_000
    assert "peak_vram_bytes" not in sanitize_record({"peak_vram_bytes": "image payload"})
    assert "peak_vram_bytes" not in sanitize_record({"peak_vram_bytes": -1})
    page = viewer_html([record])
    assert "</script><script>alert(1)" not in page
    assert "\\u003c/script>" in page


def test_export_token_counts_preserve_only_known_safe_integers_in_context():
    counts = {"image": 0, "prompt": 100, "user_text": 75, "generated": 8}
    exported = sanitize_record(
        {
            "image": 100,
            "pixel_values": [[1, 2, 3]],
            "nested": {"token_counts": {**counts, "unknown": 10, "image_tokens": 100}},
        }
    )
    assert exported == {"nested": {"token_counts": counts}}
    assert sanitize_record(exported) == exported
    for invalid in (True, -1, 1.5, "100", b"image bytes", {"image": 1}, [1], None):
        assert sanitize_record({"token_counts": dict.fromkeys(counts, invalid)}) == {
            "token_counts": {}
        }
        assert sanitize_record({"token_counts": invalid}) == (
            {"token_counts": {"image": 1}} if isinstance(invalid, dict) else {}
        )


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
    assert "374-image test split remains frozen" in slides[0]["body"]
    assert "1 / 810" in slides[1]["body"]


def test_research_loader_keeps_legacy_protocols_in_inventory_only(tmp_path):
    for name, config in (
        ("research", {"stage": "baseline"}),
        ("steering", {"demo_schema_version": 1}),
        ("restoration", {"restoration_schema_version": 1}),
    ):
        run = tmp_path / name
        run.mkdir()
        (run / "manifest.json").write_text(
            json.dumps({"run_id": name, "status": "completed", "config": config})
        )
        row = (
            {"image_id": "validation:1", "split": "validation"}
            if name == "research"
            else {"image_identity": "validation:2", "dataset_split": "validation"}
        )
        (run / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    assert [run["manifest"]["run_id"] for run in load_completed_runs(tmp_path)] == ["research"]
    assert {row["run_id"] for row in completion_inventory(tmp_path)} == {
        "research",
        "steering",
        "restoration",
    }
    if importlib.util.find_spec("gradio"):
        assert build_app(tmp_path) is not None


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


def test_package_narration_preserves_measured_l2_and_null_kl_without_generation_inference(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    run = source / "authored-perturb"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps({"run_id": run.name, "status": "completed", "config": {"stage": "perturb"}})
    )
    (run / "predictions.jsonl").write_text(
        json.dumps(
            {
                "image_id": "validation:1",
                "split": "validation",
                "layer": 3,
                "position": "pre_generation",
                "strength": 0.01,
                "conditions": [{"condition": "baseline", "max_abs_logit_change": 0.0}],
            }
        )
        + "\n"
    )
    common = {
        "strength": 0.01,
        "n_matched_pairs": 2,
        "max_abs_logit_change_difference_mean": 0.0,
        "max_abs_logit_change_difference_ci95": [-0.1, 0.1],
        "kl_baseline_to_changed_difference_mean": 0.0,
        "kl_baseline_to_changed_difference_ci95": [-0.1, 0.1],
    }
    pairs = [
        {
            **common,
            "comparison": "positive minus matched random",
            "l2_logit_change_difference_mean": 6.0,
            "l2_logit_change_difference_ci95": [4.0, 8.0],
        },
        {
            **common,
            "comparison": "negative minus matched random",
            "l2_logit_change_difference_mean": 0.0,
            "l2_logit_change_difference_ci95": [-4.0, 4.0],
        },
    ]
    (source / "primary-interpretation.json").write_text(
        json.dumps({"perturbations": [{"paired_beyond_random": pairs}]})
    )
    monkeypatch.setattr("vlm_jspace.reporting.create_figures", lambda *args: [])
    monkeypatch.setattr("vlm_jspace.reporting.write_briefing", lambda *args: None)
    output = tmp_path / "report"
    package_results(source, output)
    script = (output / "presentation-script.md").read_text()
    assert "positive 1% L2 difference +6 [4, 8], N=2" in script
    assert "L2 paired intervals include zero in 1/2 contrasts" in script
    assert "KL paired intervals include zero in 2/2 contrasts" in script
    assert "use different inputs" in script
    assert "do not locate where generation failed" in script
    assert "consistent with information being lost" not in script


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
    aggregates = aggregate_readouts([loaded])
    assert {row["lens_prompts"] for row in aggregates} == {1, 5}
    aggregate_page = viewer_html(aggregates, columns=["lens_prompts", "run_id"])
    assert (
        "<th>lens_prompts</th>" in aggregate_page
        and "id=method" in aggregate_page
        and "id=lens_prompts" in aggregate_page
    )
    assert "id=method" not in viewer_html(aggregates)


def test_briefing_baseline_reports_each_prompt_and_excludes_debug():
    def run(stage, rows):
        return {
            "manifest": {"run_id": stage, "config": {"stage": stage, "subset": "validation"}},
            "metrics": {},
            "records": rows,
        }

    common = {
        "record_type": "predictions",
        "split": "validation",
        "condition": "original",
        "true_labels": ["dent"],
        "predicted_labels": ["dent"],
    }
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
    body = briefing_slides([debug, primary], [])[1]["body"]
    assert "1 / 810" in body
    assert "closed_v1: 1 cells" in body
    assert "closed_v2: 1 cells" in body
    metrics = scientific_summary([debug, primary])["behavior"]["prompts"]
    assert metrics["closed_v1"]["parse_failures"] == 0
    assert metrics["closed_v2"]["parse_failures"] == 1
    assert metrics["closed_v2"]["exact_set_accuracy"] == 0
    assert "0 / 810" in briefing_slides([debug], [])[1]["body"]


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
    assert scientific_summary(loaded)["readout"] is None
    assert "pending" in briefing_slides(loaded, [])[3]["body"]
    assert canonical.read_bytes() == before


def _authored_analysis_fixture():
    groups, paired, controls, records, multilabel = [], [], [], [], []
    for layer, ordinary, jacobian, interval in (
        (1, 0.4, 0.45, [0.01, 0.09]),
        (3, 0.6, 0.5, [-0.2, -0.01]),
    ):
        common = {
            "split": "validation",
            "protocol": "label_free",
            "prompt_id": "label_free_v1",
            "condition": "original",
            "position": "pre_generation",
            "class_name": "dent",
            "layer": layer,
            "n_base_images": 2,
        }
        for method, score, checkpoint in (("ordinary", ordinary, 0), ("jacobian", jacobian, 5)):
            rank = {"n": 1, "mean_rank": 12.0, "mean_score": score, "recall_at_10": 0.0}
            group = {
                **common,
                "method": method,
                "auroc": score,
                "lens_prompts": checkpoint,
                "lens_hash": "c" * 64 if checkpoint else None,
                "positive": rank,
                "negative": rank,
                "correct_true_class": {**rank, "n": 0, "mean_rank": None},
                "incorrect_true_class": rank,
            }
            groups.append(group)
            bucket = {
                "n_base_images": 1,
                "mean_true_label_recall_at_10": 0.5,
                "all_true_labels_recovered_at_10": 0.0,
                "false_extra_concepts_at_10_mean": 1.0,
            }
            multilabel.append({**group, "one": bucket, "two": bucket, "three_plus": bucket})
            records.append(
                {
                    **group,
                    "run_id": "science",
                    "record_type": "readouts",
                    "image_id": "validation:authored",
                    "model_revision": "a" * 40,
                }
            )
            for condition in ("blank", "shuffled"):
                controls.append(
                    {
                        **group,
                        "condition": condition,
                        "n_pairs": 2,
                        "n_original_positive": 1,
                        "original_positive_score_change_mean": -0.2,
                        "original_positive_score_change_ci95": [-0.3, -0.1],
                    }
                )
        paired.append(
            {
                **common,
                "lens_prompts": 5,
                "lens_hash": "c" * 64,
                "auroc_difference": jacobian - ordinary,
                "auroc_difference_ci95": interval,
                "recall_at_10_difference": 0.0,
                "recall_at_10_difference_ci95": [-0.1, 0.1],
            }
        )
    # A different prompt's apparently excellent value must not enter the fixed slice.
    groups.append({**groups[-1], "prompt_id": "label_free_v2", "auroc": 1.0, "lens_prompts": 100})
    run = {
        "manifest": {"run_id": "science", "config": {}},
        "metrics": {
            "groups": groups,
            "paired_ordinary_jacobian": paired,
            "visual_control_pairs": controls,
            "multilabel": multilabel,
        },
        "records": records,
        "source_stages": ["baseline"],
    }
    debug = {**run, "manifest": {"run_id": "debug"}, "source_stages": ["benchmark"]}
    return [debug, run]


def test_scientific_summary_keeps_fixed_slice_and_negative_paired_results():
    runs = _authored_analysis_fixture()
    summary = scientific_summary(runs)["readout"]
    assert summary["source_run_id"] == "science"
    assert summary["lens_prompts"] == 5
    assert summary["n_class_layer_pairs"] == 2
    assert summary["ordinary_median_class_layer_auroc"] == pytest.approx(0.5)
    assert summary["jacobian_median_class_layer_auroc"] == pytest.approx(0.475)
    assert summary["median_paired_auroc_difference"] < 0
    assert summary["auroc_ci_above_zero"] == summary["auroc_ci_below_zero"] == 1
    assert summary["true_concept_recall_at_10"]["ordinary"]["maximum"] == 0
    assert "Recall@10 is zero for both methods" in briefing_slides(runs, [])[3]["body"]
    assert "Recall@10 is zero for both methods" in briefing_slides(runs, [])[4]["body"]
    group = runs[1]["metrics"]["groups"][0]
    group["positive"] = {**group["positive"], "recall_at_10": 0.25}
    assert "ordinary 0.0%-25.0%" in briefing_slides(runs, [])[3]["body"]


def test_replaced_label_retention_excludes_shared_labels_and_keeps_parse_failures():
    rows = [
        {
            "reference_labels": ["dent", "scratch"],
            "true_labels": ["dent"],
            "predicted_labels": ["dent"],
            "parse_success": True,
        },
        {
            "reference_labels": ["dent"],
            "true_labels": ["scratch"],
            "predicted_labels": ["dent"],
            "parse_success": True,
        },
        {
            "reference_labels": ["dent"],
            "true_labels": ["scratch"],
            "predicted_labels": ["dent"],
            "parse_success": False,
        },
        {
            "reference_labels": ["dent"],
            "true_labels": ["dent"],
            "predicted_labels": ["dent"],
            "parse_success": True,
        },
    ]
    metrics = _exclusive_replaced_retention(rows)
    assert metrics["eligible_cells"] == 3
    assert metrics["parse_failures"] == 1
    assert metrics["any_exclusive_label_retained"] == 1
    assert metrics["mean_retention_fraction_lower_bound"] == pytest.approx(1 / 3)


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="optional demo group")
def test_recorded_pair_and_visual_control_intervals_make_class_figures(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = _authored_analysis_fixture()
    files = _paired_class_figures(runs, runs[1]["records"], tmp_path, plt)
    assert len(files) == 11
    assert "readout-overview-auroc.png" in files
    assert "readout-overview-class-rank.png" in files
    assert "paired-class-auroc_difference.png" in files
    assert "paired-class-recall_at_10_difference.png" in files
    assert "correct-incorrect-class-rank.png" in files
    assert "positive-negative-class-score.png" in files
    assert "internal-multilabel-recovery.png" in files
    assert all((tmp_path / file).stat().st_size > 0 for file in files)


def test_inspection_merges_only_identical_readouts_and_preserves_run_lineage():
    common = {
        "record_type": "readouts",
        "image_id": "validation:authored",
        "split": "validation",
        "condition": "original",
        "score": 0.2,
        "rank": 4,
        "lens_hash": "a" * 64,
    }
    first = {**common, "run_id": "baseline-analysis", "source_stage": "baseline"}
    duplicate = {**common, "run_id": "grounding-analysis", "source_stage": "grounding"}
    changed = {**duplicate, "score": 0.3}
    selected, merged = _inspection_records([first, duplicate, changed])
    assert len(selected) == 2 and merged == 1
    assert {source["run_id"] for source in selected[0]["measurement_provenance"]} == {
        "baseline-analysis",
        "grounding-analysis",
    }
    assert selected[1]["score"] == 0.3
    assert "measurement_provenance" not in first


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="optional demo group")
def test_paired_sensitivity_uses_recorded_intervals_and_keeps_zero_centered_results(tmp_path):
    import matplotlib.pyplot as plt

    common = {
        "prompt_id": "closed_v1",
        "layer": 3,
        "position": "pre_generation",
        "coordinate": 0,
        "strength": 0.01,
        "n_matched_pairs": 2,
    }
    pairs = [
        {
            **common,
            "comparison": comparison + " minus matched random",
            **{
                field + suffix: value
                for field in ("max_abs_logit_change", "l2_logit_change", "kl_baseline_to_changed")
                for suffix, value in (("_difference_mean", 0.0), ("_difference_ci95", [-0.1, 0.1]))
            },
        }
        for comparison in ("positive", "negative")
    ]
    interpretation = {"perturbations": [{"run_id": "authored", "paired_beyond_random": pairs}]}
    files = _paired_sensitivity_figures(interpretation, [], tmp_path, plt)
    assert files == ["paired-sensitivity-0-0.png"]
    assert (tmp_path / files[0]).stat().st_size > 0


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
