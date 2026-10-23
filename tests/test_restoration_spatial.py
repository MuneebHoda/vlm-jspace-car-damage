"""A5 fresh-cohort orchestration, authorization, unavailable cells and safe reports."""

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_restoration_groups import groups, prepared, selected, synthetic_row
from torch import nn

import vlm_jspace.restoration_spatial_report as report
import vlm_jspace.restoration_spatial_run as runner
from vlm_jspace.artifacts import collect_code_provenance, stable_hash
from vlm_jspace.models.restoration import restoration_hooks
from vlm_jspace.models.spatial import CONDITIONS, MATCHED, matched_region_source
from vlm_jspace.restoration_sites import _trace_summary
from vlm_jspace.restoration_sites_run import CellStore, ExecutionBudget

ROOT = Path(__file__).resolve().parents[1]


def config():
    return runner.load_config(ROOT / "configs/experiment-a5-v1-h100.json")


def approval():
    return {
        "study": runner.STUDY,
        "approved": True,
        "max_hours": 4,
        "visible_gpu_count": 1,
        "reserved_gpu_count": 1,
        "execution_queues": 1,
        "a4_resources_released_verified": True,
        "max_project_service_units": 16,
    }


def pair(identity="train:new", prompt="closed_v1"):
    p = selected(identity, prompt)
    p["token_groups"] = groups()
    p["mapping"] = {
        "verified": True,
        "image_positions": [1, 2, 3, 4],
        "positions": {
            "image": [1, 2, 3, 4],
            "lamp_region": [1],
            "non_lamp": [2, 3, 4],
            "random_outside": [2],
            "spatial_control": [4],
        },
        "unavailable": {},
    }
    return p


def row(p, condition, stage="P", recovered=False, parsed=True):
    r = synthetic_row(
        p, "masked" if condition == "masked" else "image", recovered=recovered, parsed=parsed
    )
    if condition == "masked":
        return r
    site = runner.patch_site(prepared(), p, condition)
    c, m = torch.ones(8, 3, dtype=torch.bfloat16), torch.zeros(8, 3, dtype=torch.bfloat16)
    source = c
    diagnostic = None
    if stage == "M":
        source, diagnostic = matched_region_source(c, m, [1], list(site.positions))

    def trace(length):
        blocks = nn.ModuleList([nn.Identity()])
        with restoration_hooks(blocks, [site], clean_states={0: source}) as t:
            blocks[0](torch.zeros(1, length, 3, dtype=torch.bfloat16))
        return _trace_summary(t)

    r.update(
        condition=f"{stage}:0:{condition}",
        stage=stage,
        site=asdict(site),
        prefill_trace=trace(8),
        copied_visual_token_count=len(set(site.positions) & {1, 2, 3, 4}),
        copied_visual_token_fraction=len(set(site.positions) & {1, 2, 3, 4}) / 4,
        magnitude_matching=diagnostic,
    )
    r["generation"]["trace"] = trace(10)
    for s in r["scores"].values():
        s["trace"] = trace(11)
    return r


@pytest.mark.parametrize(
    "field,value",
    [
        ("study", "experiment-a4-token-groups-v1-h100"),
        ("approved", False),
        ("max_hours", 5),
        ("visible_gpu_count", 4),
        ("reserved_gpu_count", 4),
        ("execution_queues", 2),
        ("a4_resources_released_verified", False),
        ("max_project_service_units", 64),
        ("max_project_service_units", 0),
    ],
)
def test_a4_or_incomplete_approval_cannot_authorize_a5(tmp_path, field, value):
    p = tmp_path / "approval.json"
    p.write_text(json.dumps({**approval(), field: value}))
    with pytest.raises(ValueError, match="fresh explicit A5"):
        runner.resource_approval(p)


@pytest.mark.parametrize(
    "field,value",
    [
        ("overlap_threshold", 0.5),
        ("layer", 1),
        ("seed", 18),
        ("mask_fill", 0),
        ("max_screen_images", 201),
        ("magnitude_relative_tolerance", 0.1),
        ("forecast_floor_seconds_per_cell", 1.0),
    ],
)
def test_science_and_geometry_rules_cannot_drift(tmp_path, field, value):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({**config(), field: value}))
    with pytest.raises(ValueError):
        runner.load_config(p)


@pytest.mark.parametrize("images", [0, 10, 24])
def test_run_freezes_fresh_cohort_before_science_and_never_loads_test_split(
    monkeypatch, tmp_path, images
):
    cfg = config()
    excluded = {f"train:{i}" for i in range(1, 292)}
    monkeypatch.setattr(
        runner,
        "load_exposure",
        lambda *a: {
            "excluded_original_images": sorted(excluded),
            "engineering_image": "train:1",
            "checkpoint": {},
        },
    )
    monkeypatch.setattr(runner, "gpu_preflight", lambda *a: {})
    monkeypatch.setattr(runner, "checkpoint_preflight", lambda: {})
    code = replace(collect_code_provenance(ROOT), git_dirty=False)
    monkeypatch.setattr(runner, "collect_code_provenance", lambda *a: code)
    annotations = [
        SimpleNamespace(identity=f"train:{i}", image_id=i, eligible=True, labels=["lamp broken"])
        for i in range(1, 400)
    ]

    def load(root, split):
        assert split == "train"
        return SimpleNamespace(images=annotations, annotation_sha256=cfg["train_annotation_sha256"])

    monkeypatch.setattr(runner, "load_cardd_split", load)
    monkeypatch.setattr(
        runner,
        "ExperimentRuntime",
        lambda *a: SimpleNamespace(
            dtype=torch.bfloat16,
            architecture=SimpleNamespace(num_layers=28),
            processor=None,
            model_load_seconds=0,
        ),
    )
    monkeypatch.setattr(
        runner,
        "processor_contract",
        lambda *a: {"implementation_sha256": cfg["processor_source_sha256"]},
    )
    monkeypatch.setattr(runner, "verify_vision_order", lambda: {"passed": True})
    monkeypatch.setattr(
        runner,
        "engineering",
        lambda *a: {"measured_cells": 64, "seconds_per_cell": 1, "peak_vram_bytes": 0},
    )

    def recruit(runtime, root, items, old, cfg, store, budget):
        assert old == excluded
        return [pair(f"train:{i}") for i in range(292, 292 + images)]

    monkeypatch.setattr(runner, "recruit", recruit)
    calls = []

    def search(runtime, root, items, cohort, output, budget):
        assert json.loads((output / "selected.json").read_text())[
            "frozen_before_scientific_patches"
        ]
        calls.append(cohort)

    monkeypatch.setattr(runner, "search", search)
    exposure, permission = tmp_path / "exposure.json", tmp_path / "permission.json"
    exposure.write_text("{}")
    permission.write_text(json.dumps(approval()))
    args = SimpleNamespace(
        config=ROOT / "configs/experiment-a5-v1-h100.json",
        exposure_source=exposure,
        resource_approval=permission,
        dataset_root=tmp_path / "data",
        output=tmp_path / "run",
        reservation_ends_at=(datetime.now(UTC) + timedelta(hours=3)).isoformat(),
    )
    if not images:
        with pytest.raises(ValueError, match="no eligible fresh"):
            runner.run(args)
        assert not calls
    else:
        runner.run(args)
        assert len(calls) == 1
        assert (
            json.loads((args.output / "admission-bounded-study.json").read_text())["cells"] == 1616
        )
        frozen = json.loads((args.output / "selected.json").read_text())
        frozen["pairs"][0]["base_image_id"] = "train:1"
        (args.output / "selected.json").write_text(json.dumps(frozen))
        with pytest.raises(ValueError, match="cohort"):
            runner.run(args)


def test_recruitment_retains_geometry_unavailable_and_completes_both_prompts(monkeypatch, tmp_path):
    cfg = {**config(), "cohort_images": 2, "max_screen_images": 3}
    items = [SimpleNamespace(identity=f"train:{i}") for i in range(4)]
    called = []

    def screen(runtime, root, annotation, prompt):
        called.append((annotation.identity, prompt))
        p = pair(annotation.identity, prompt)
        p["mapping"]["unavailable"] = {"spatial_control": "no_disjoint_in_bounds_shape_translation"}
        return p

    monkeypatch.setattr(runner, "screen_spatial", screen)
    budget = ExecutionBudget(tmp_path, cfg, datetime.now(UTC) + timedelta(hours=1))
    found = runner.recruit(
        None, tmp_path, items, {"train:0"}, cfg, CellStore(tmp_path / "screen"), budget
    )
    assert len(found) == 4 and len(called) == 4
    assert all(p["mapping"]["unavailable"] for p in found)
    assert all(identity != "train:0" for identity, _ in called)


def test_search_preserves_unavailable_cells_and_resume_without_remeasurement(monkeypatch, tmp_path):
    p = pair()
    p["mapping"]["positions"]["random_outside"] = []
    p["mapping"]["unavailable"] = {"random_outside": "insufficient_outside_tokens_for_equal_count"}

    def capture(runtime, pair, layers, output, key, budget):
        output.mkdir(exist_ok=True)
        torch.save(
            {
                "clean": {0: torch.ones(8, 3, dtype=torch.bfloat16)},
                "corrupted": {0: torch.zeros(8, 3, dtype=torch.bfloat16)},
            },
            output / (stable_hash(key) + ".pt"),
        )
        return torch.zeros(1), {0: torch.ones(8, 3, dtype=torch.bfloat16)}

    monkeypatch.setattr(runner, "capture_pair", capture)
    monkeypatch.setattr(runner, "_pair", lambda *a: {"image_sha256": p["image_sha256"]})
    monkeypatch.setattr(runner, "pair_mapping", lambda *a: p["mapping"])
    monkeypatch.setattr(runner, "answer_candidates", lambda *a: {})
    monkeypatch.setattr(
        runner, "measure_baseline", lambda *args: {**row(p, "masked"), "condition": args[-1]}
    )
    calls = []

    def measure(*args):
        condition, stage = args[7], args[8]
        calls.append((condition, stage))
        return row(p, condition, stage, recovered=True)

    monkeypatch.setattr(runner, "measure", measure)
    budget = ExecutionBudget(tmp_path, config(), datetime.now(UTC) + timedelta(hours=1))
    cohort = {"pairs": [p]}
    runner.search(None, tmp_path, {p["base_image_id"]: None}, cohort, tmp_path, budget)
    rows = CellStore(tmp_path / "cells").rows()
    assert len(rows) == 11 and sum(r["status"] == "unavailable" for r in rows) == 2
    before = len(calls)
    runner.search(None, tmp_path, {p["base_image_id"]: None}, cohort, tmp_path, budget)
    assert len(calls) == before


def test_aggregates_use_original_photos_and_keep_invalid_and_unavailable_denominators():
    pairs = [pair("train:a"), pair("train:a", "closed_v2"), pair("train:b")]
    cohort = {"pairs": pairs, "original_images": 2}
    rows = [row(p, "lamp_region", recovered=i == 0) for i, p in enumerate(pairs)]
    target = next(r for r in report.aggregate(rows, cohort) if r["scope"] == "lamp_region")
    assert target["recovery_fraction"] == {"mean": 0.25, "median": 0.25}
    assert target["copied_visual_token_fraction"] == {"mean": 0.25, "median": 0.25}
    rows[0] = {
        "base_image_id": "train:a",
        "prompt_id": "closed_v1",
        "condition": "P:0:lamp_region",
        "status": "unavailable",
        "reason": "empty_region",
    }
    target = next(r for r in report.aggregate(rows, cohort) if r["scope"] == "lamp_region")
    assert (
        target["eligible_pairs"] == 3
        and target["unavailable_pairs"] == 1
        and target["recovery_fraction"]["mean"] is None
    )
    invalid = row(pairs[0], "image", recovered=True, parsed=False)
    target = next(r for r in report.aggregate([invalid], cohort) if r["scope"] == "image")
    assert target["parse_failures"] == 1 and target["restored_pairs"] == 0


def test_report_uses_recorded_measurements_and_does_not_export_private_text(monkeypatch, tmp_path):
    p = pair("train:PRIVATE")
    cohort = {"pairs": [p], "original_images": 1, "frozen_before_scientific_patches": True}
    rows = [row(p, "masked")] + [
        row(p, s, stage, recovered=True)
        for stage, scopes in [("P", CONDITIONS), ("M", MATCHED)]
        for s in scopes
    ]
    run = tmp_path / "run"
    (run / "cells").mkdir(parents=True)
    for i, r in enumerate(rows):
        (run / "cells" / f"{i}.json").write_text(json.dumps(r))
    (run / "protocol.json").write_text(
        json.dumps({"config": config(), "code": {}, "config_sha256": "a" * 64})
    )
    (run / "selected.json").write_text(json.dumps(cohort))
    (run / "completed.json").write_text("{}")
    monkeypatch.setattr(report, "audit_records", lambda *a: {"synthetic_fixture": True})
    result = report.build_report(run, tmp_path / "report", tmp_path / "data")
    assert result["all_conditions_measured"]
    assert "PRIVATE" not in (tmp_path / "report/aggregate.json").read_text()
    for kind in ("figure-3-recovery", "figure-4-token-count", "figure-5-collateral"):
        assert (tmp_path / "report" / (kind + ".png")).is_file()
        assert (tmp_path / "report" / (kind + ".svg")).is_file()


def test_portable_metadata_does_not_accept_scientific_change():
    assert report._metadata_equal(
        {"norm": 1000.0, "valid": True}, {"norm": 1000.0 + 1e-11, "valid": True}
    )
    assert not report._metadata_equal(
        {"norm": 1000.1, "valid": True}, {"norm": 1000.0, "valid": True}
    )
    assert not report._metadata_equal(
        {"norm": 1000.0, "valid": False}, {"norm": 1000.0, "valid": True}
    )
