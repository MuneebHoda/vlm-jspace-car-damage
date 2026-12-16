from __future__ import annotations

from pathlib import Path

import pytest

from vlm_jspace.steering_demo import (
    DemoError,
    load_demo_config,
    parse_canonical_label,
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


def test_summary_counts_changed_invalid_and_failed_records() -> None:
    records = [
        _record("baseline", None, parsed="scratch"),
        _record("no_op", 32, parsed="scratch", changed=False),
        _record("targeted", 32, parsed="dent", changed=True, target_hit=True),
        _record("random", 32, parsed=None, changed=None),
        _record("random", 32, error="CUDA error"),
    ]

    summary = summarize_records(records)

    assert summary["outcome_counts"] == {
        "changed": 1,
        "unchanged": 1,
        "invalid": 1,
        "failed": 1,
        "not_run": 0,
    }
    assert summary["condition_summaries"]["targeted"]["target_hits"] == 1
    assert summary["random_pooled"] == {"records": 2, "target_hits": 0}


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
