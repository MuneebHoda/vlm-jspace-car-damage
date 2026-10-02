from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest

from vlm_jspace.artifacts import (
    CodeProvenance,
    ExecutionProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    stable_hash,
)
from vlm_jspace.steering_demo import (
    DemoError,
    load_demo_config,
    load_recorded_runs,
    parse_canonical_label,
    render_case,
    select_target,
    summarize_records,
)


def test_canonical_label_parser_keeps_blends_and_commentary_invalid() -> None:
    assert parse_canonical_label("  GLASS   SHATTER\n") == "glass shatter"
    assert parse_canonical_label("lamp flat") is None
    assert parse_canonical_label("The answer is dent") is None
    assert parse_canonical_label("") is None


def test_target_rule_alternates_present_and_absent_without_model_outcomes() -> None:
    labels = ("scratch", "lamp broken")
    assert select_target(labels, 0) == ("scratch", "present")
    assert select_target(labels, 1) == ("dent", "absent")


def test_demo_config_is_pinned_validation_only_and_has_distinct_positions(tmp_path: Path) -> None:
    config_path = tmp_path / "demo.toml"
    config_path.write_text(
        """
[model]
id = "Qwen/Qwen2.5-VL-3B-Instruct"
revision = "66285546d2b821cf421d4f5eb2576359d3770cd3"
device = "cuda"
dtype = "bfloat16"
[dataset]
split = "validation"
image_ids = [13]
[preprocessing]
image_min_pixels = 12544
image_max_pixels = 200704
[experiment]
layers = [32, 34]
source_position = "final_user"
score_position = "pre_generation"
strength = 5.0
random_seeds = [1, 2, 3]
max_new_tokens = 8
[run]
seed = 4
artifact_root = "runs/demo"
"""
    )

    config = load_demo_config(config_path, environ={})

    assert config.source_position == "final_user"
    assert config.score_position == "pre_generation"
    assert config.image_ids == (13,)
    assert config.public_dict()["experiment"] != {}


def test_cpu_config_requires_float32(tmp_path: Path) -> None:
    text = """
[model]
id = "Qwen/Qwen2.5-VL-3B-Instruct"
revision = "66285546d2b821cf421d4f5eb2576359d3770cd3"
device = "cpu"
dtype = "float32"
[dataset]
split = "validation"
image_ids = [13]
[preprocessing]
image_min_pixels = 12544
image_max_pixels = 200704
[experiment]
layers = [32]
source_position = "final_user"
score_position = "pre_generation"
strength = 5.0
random_seeds = [1, 2, 3]
max_new_tokens = 4
[run]
seed = 4
artifact_root = "runs/demo"
"""
    path = tmp_path / "cpu.toml"
    path.write_text(text)
    assert load_demo_config(path, environ={}).dtype == "float32"

    path.write_text(text.replace('dtype = "float32"', 'dtype = "bfloat16"'))
    with pytest.raises(DemoError, match="CPU requires"):
        load_demo_config(path, environ={})


def test_artifact_loading_reuses_saved_metric_definition(tmp_path: Path) -> None:
    records = [
        _record("baseline", None, parsed="scratch"),
        _record("no_op", 32, parsed="scratch", changed=False),
        _record("targeted", 32, parsed="dent", changed=True, target_hit=True),
        _record("random", 32, parsed=None, changed=None),
        _record("random", 32, error="CUDA error"),
    ]
    run_dir = _write_run(tmp_path, records)

    loaded = load_recorded_runs(tmp_path)

    assert len(loaded) == 1
    assert loaded[0].run_dir == run_dir
    assert loaded[0].summary == summarize_records(records)
    assert loaded[0].summary["outcome_counts"] == {
        "changed": 1,
        "unchanged": 1,
        "invalid": 1,
        "failed": 1,
        "not_run": 0,
    }
    assert loaded[0].summary["condition_summaries"]["targeted"]["target_hits"] == 1
    assert loaded[0].summary["random_pooled"] == {"records": 2, "target_hits": 0}

    (run_dir / "metrics.json").write_text(json.dumps({"summary": {"sample_count": 999}}))
    assert load_recorded_runs(tmp_path) == ()


def test_interrupted_baseline_only_artifact_remains_viewable(tmp_path: Path) -> None:
    run_dir = _write_run(
        tmp_path,
        [_record("baseline", None, error="load stopped")],
        status="interrupted",
    )

    loaded = load_recorded_runs(tmp_path)

    assert loaded[0].run_dir == run_dir
    assert loaded[0].case_keys == ("validation:13 · baseline only",)
    rendered = render_case(loaded[0], loaded[0].case_keys[0], cardd_root=None)
    assert "interrupted" in rendered[4]
    assert "Present hits" in rendered[4]
    assert rendered[5]["run_status"] == "interrupted"


def test_running_partial_artifact_is_viewable(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, [_record("baseline", None)], status="completed")
    payload = json.loads((run_dir / "manifest.json").read_text())
    payload["status"] = "running"
    (run_dir / "manifest.json").write_text(json.dumps(payload))

    loaded = load_recorded_runs(tmp_path)

    assert len(loaded) == 1
    assert loaded[0].manifest.status == "running"


def test_cpu_replay_import_and_empty_app_do_not_initialize_model(tmp_path: Path) -> None:
    script = (
        "import sys; "
        "from vlm_jspace.steering_demo import build_replay_app; "
        f"build_replay_app({str(tmp_path)!r}); "
        "assert 'transformers' not in sys.modules; "
        "assert 'vlm_jspace.models.qwen_vl' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _record(
    condition: str,
    layer: int | None,
    *,
    parsed: str | None = None,
    changed: bool | None = None,
    target_hit: bool = False,
    error: str | None = None,
) -> dict[str, object]:
    return {
        "image_identity": "validation:13",
        "image_relative_path": "CarDD_COCO/val2017/example.jpg",
        "annotated_labels": ["scratch"],
        "condition": condition,
        "layer": layer,
        "parsed_label": parsed,
        "output_valid": parsed is not None,
        "prediction_changed": changed,
        "target_hit": target_hit,
        "error": error,
    }


def _write_run(
    root: Path,
    records: list[dict[str, object]],
    *,
    status: Literal["completed", "failed", "interrupted"] = "completed",
) -> Path:
    now = datetime.now(UTC).isoformat()
    config = {
        "demo_schema_version": 1,
        "synthetic": False,
        "evidence_scope": "exploratory",
    }
    manifest = RunManifest(
        schema_version=1,
        run_id="demo-test",
        parent_run_ids=(),
        run_kind="exploratory",
        created_at_utc=now,
        updated_at_utc=now,
        command=("test",),
        config=config,
        config_hash=stable_hash(config),
        code=CodeProvenance(None, False, None),
        resources=ResourceProvenance(
            model_id="Qwen/Qwen2.5-VL-3B-Instruct",
            model_revision="revision",
            tokenizer_revision="revision",
            processor_revision="revision",
            lens_id=None,
            lens_hash=None,
            jspace_dictionary_id=None,
            jspace_dictionary_hash=None,
            dataset_manifest_hash=None,
            dataset_annotation_hash="a" * 64,
        ),
        execution=ExecutionProvenance(
            4, "bfloat16", "test", "cuda", (32,), None, ("final_user", "pre_generation")
        ),
        lens_fit=None,
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )
    store = RunStore(root)
    store.create(manifest)
    store.write_jsonl(manifest.run_id, "predictions", records)
    store.write_metrics(manifest.run_id, {"summary": summarize_records(records)})
    store.finish(manifest.run_id, status, diagnostic="stopped" if status != "completed" else None)
    return root / manifest.run_id
