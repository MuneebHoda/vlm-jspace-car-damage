"""A3 exact groups, annotation-aware collateral effects and pre-outcome freezes."""

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vlm_jspace.restoration_scope_run as runner
from vlm_jspace.artifacts import collect_code_provenance, sha256_file
from vlm_jspace.models import PreparedQwenInput, QwenSequencePositions
from vlm_jspace.models.restoration import (
    RestorationSite,
    prefix_token_groups,
    restoration_hooks,
)
from vlm_jspace.restoration_scope_report import aggregate, build_report, numerical_audit
from vlm_jspace.restoration_sites import _trace_summary

ROOT = Path(__file__).resolve().parents[1]


def prepared():
    ids = torch.tensor([[10, 99, 99, 99, 99, 20, 21, 22]])
    masks = [torch.zeros_like(ids, dtype=torch.bool) for _ in range(6)]
    masks[0][:, 1:5] = True
    masks[1][:, 5:7] = True
    masks[2][:, 7] = True
    return PreparedQwenInput(
        {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
        QwenSequencePositions(*masks),
    )


def approval():
    return {
        "study": runner.STUDY,
        "approved": True,
        "max_hours": 4,
        "visible_gpu_count": 1,
        "physical_host_gpu_count": 4,
        "allow_full_four_gpu_host": True,
        "execution_queues": 1,
    }


def test_groups_form_exact_complement_and_keep_template_separate():
    item = prepared()
    groups = prefix_token_groups(item)
    assert groups["image"] == (1, 2, 3, 4)
    assert groups["non_image"] == (0, 5, 6, 7)
    assert groups["template_remainder"] == (0,)
    assert groups["user_text"] == (5, 6) and groups["assistant_prefix"] == (7,)
    assert groups["image_assistant_prefix"] == (1, 2, 3, 4, 7)
    assert not set(groups["image"]) & set(groups["non_image"])
    assert set(groups["image"]) | set(groups["non_image"]) == set(range(8))
    for name in (*runner.PRIMARY, *runner.SECONDARY):
        assert RestorationSite.from_prepared(item, 0, name).positions == groups[name]


@pytest.mark.parametrize("problem", ["overlap", "response", "padding", "attention", "empty"])
def test_group_mapping_rejects_inconsistent_or_nonprefill_masks(problem):
    item = prepared()
    if problem == "overlap":
        item.positions.user_text[:, 2] = True
    elif problem == "response":
        item.positions.response[:, 7] = True
    elif problem == "padding":
        item.positions.padding[:, 0] = True
    elif problem == "attention":
        item.model_inputs["attention_mask"][:, 0] = 0
    else:
        item.positions.assistant_prefix[:] = False
    with pytest.raises(ValueError):
        prefix_token_groups(item)


@pytest.mark.parametrize("scope", [*runner.PRIMARY, *runner.SECONDARY])
def test_native_group_copy_tracks_actual_changes_and_never_touches_other_or_response_positions(
    scope,
):
    blocks = nn.ModuleList([nn.Identity()])
    site = RestorationSite.from_prepared(prepared(), 0, scope)
    native = torch.ones(8, 3, dtype=torch.bfloat16)
    native[1] = 0
    for length in (8, 10, 14):
        hidden = torch.zeros(1, length, 3, dtype=torch.bfloat16)
        with restoration_hooks(blocks, [site], clean_states={0: native}) as trace:
            result = blocks[0](hidden)
        selected = list(site.positions)
        assert torch.equal(result[0, selected], native[selected])
        untouched = sorted(set(range(length)) - set(selected))
        assert torch.equal(result[:, untouched], hidden[:, untouched])
        call = trace.calls[0]
        assert call["copied_position_count"] == len(selected)
        assert call["changed_token_counts"] == [len(selected) - int(1 in selected)]
        assert call["generated_positions_checked"] == length - 8
        assert trace.max_state_error == trace.max_unselected_error == 0
        for mode in ("no_op", "zero", "masked"):
            with restoration_hooks(
                blocks,
                [site],
                zero=mode == "zero",
                clean_states={0: hidden[0, :8]} if mode == "masked" else None,
            ) as identity_trace:
                assert torch.equal(blocks[0](hidden), hidden)
            assert identity_trace.calls[0]["changed_token_counts"] == [0]
            assert identity_trace.calls[0]["selected_position_count"] == len(selected)
            assert identity_trace.calls[0]["copied_position_count"] == (
                len(selected) if mode == "masked" else 0
            )
    assert not blocks[0]._forward_hooks
    with pytest.raises(ValueError, match="dtype"):
        with restoration_hooks(blocks, [site], clean_states={0: native.float()}):
            blocks[0](hidden)
    assert not blocks[0]._forward_hooks


@pytest.mark.parametrize(
    "field,value",
    [
        ("layer", 1),
        ("primary_scopes", ["prefix"]),
        ("secondary_scopes", ["user_text"]),
        ("secondary_trigger", "search_until_success"),
        ("cohort_images", 25),
        ("max_screen_images", 201),
        ("parity_atol", 1e-3),
        ("test_split_used", True),
        ("execution_budget_seconds", 14401),
        ("forecast_buffer", 1.1),
    ],
)
def test_config_rejects_scope_search_cohort_or_resource_drift(tmp_path, field, value):
    config = runner.load_config(ROOT / "configs/experiment-a3-v1-a100.json")
    p = tmp_path / "config.json"
    p.write_text(json.dumps({**config, field: value}))
    with pytest.raises(ValueError):
        runner.load_config(p)


@pytest.mark.parametrize(
    "field,value",
    [
        ("study", "experiment-a2-earlier-prefix-v1-a100"),
        ("approved", False),
        ("allow_full_four_gpu_host", False),
        ("visible_gpu_count", 4),
        ("max_hours", 5),
    ],
)
def test_previous_or_missing_resource_permission_cannot_authorize_a3(tmp_path, field, value):
    p = tmp_path / "approval.json"
    p.write_text(json.dumps({**approval(), field: value}))
    with pytest.raises(ValueError, match="fresh explicit A3"):
        runner.resource_approval(p)


def test_collateral_labels_distinguish_clean_true_retention_annotation_and_new_changes():
    truth = ["lamp broken", "dent", "scratch"]
    clean, masked = ["lamp broken", "dent", "crack"], ["dent", "crack"]
    generation = {
        "parse_success": True,
        "predicted_labels": ["lamp broken", "scratch", "glass shatter"],
    }
    m = runner.label_metrics(generation, truth, clean, masked)
    assert m["nonlamp_true_reported"] == ["scratch"]
    assert m["nonlamp_true_missing"] == m["nonlamp_clean_true_lost"] == ["dent"]
    assert m["nonlamp_true_added_vs_masked"] == ["scratch"]
    assert m["nonlamp_unannotated_introduced_vs_masked"] == ["glass shatter"]
    assert m["nonlamp_annotation_disagreements"] == 2
    existing = runner.label_metrics(
        {**generation, "predicted_labels": ["lamp broken", "crack", "scratch"]},
        truth,
        clean,
        masked,
    )
    assert existing["nonlamp_unannotated_reported"] == ["crack"]
    assert existing["nonlamp_unannotated_introduced_vs_masked"] == []
    invalid = runner.label_metrics({**generation, "parse_success": False}, truth, clean, masked)
    assert not invalid["clean_answer_exact"] and not invalid["annotated_answer_exact"]
    assert invalid["nonlamp_clean_true_lost"] is None
    assert invalid["nonlamp_annotation_disagreements"] is None


def primary_row(scope, image="train:a", prompt="closed_v1", recovered=False):
    return {
        "base_image_id": image,
        "prompt_id": prompt,
        "status": "completed",
        "site": {"layer": 0, "scope": scope},
        "lamp_reported": recovered,
    }


@pytest.mark.parametrize(
    "image,non_image,prefix,expected",
    [
        (True, False, True, False),
        (False, False, False, False),
        (True, True, True, True),
        (False, False, True, True),
    ],
)
def test_secondary_choices_are_fixed_and_trigger_only_on_declared_primary_evidence(
    image, non_image, prefix, expected
):
    pairs = [{"base_image_id": "train:a", "prompt_id": "closed_v1"}]
    rows = [
        primary_row(scope, recovered=value)
        for scope, value in zip(runner.PRIMARY, (image, non_image, prefix), strict=True)
    ]
    decision = runner.secondary_decision(rows, pairs)
    assert decision["run_secondary"] is expected
    assert decision["scopes"] == list(runner.SECONDARY)
    with pytest.raises(ValueError, match="all primary scopes"):
        runner.secondary_decision(rows[:-1], pairs)


@pytest.mark.parametrize("images,trigger", [(24, True), (10, False), (0, True)])
def test_orchestration_freezes_fresh_cohort_then_primary_then_secondary_without_outcome_search(
    monkeypatch, tmp_path, images, trigger
):
    config = runner.load_config(ROOT / "configs/experiment-a3-v1-a100.json")
    source = {
        "excluded_original_images": [f"train:{i}" for i in range(1, 167)],
        "a2_checkpoint": {},
    }
    monkeypatch.setattr(runner, "load_exposure", lambda *a: source)
    monkeypatch.setattr(runner, "gpu_preflight", lambda c: {"device": "synthetic"})
    monkeypatch.setattr(runner, "checkpoint_preflight", lambda: {})
    clean_code = replace(collect_code_provenance(ROOT), git_dirty=False)
    monkeypatch.setattr(runner, "collect_code_provenance", lambda *a: clean_code)
    annotations = [
        SimpleNamespace(identity=f"train:{i}", image_id=i, eligible=True, labels=["lamp broken"])
        for i in range(1, 230)
    ]
    monkeypatch.setattr(
        runner,
        "load_cardd_split",
        lambda *a: SimpleNamespace(
            images=annotations, annotation_sha256=config["train_annotation_sha256"]
        ),
    )
    monkeypatch.setattr(
        runner,
        "ExperimentRuntime",
        lambda *a: SimpleNamespace(
            architecture=SimpleNamespace(num_layers=28), dtype=torch.bfloat16, model_load_seconds=0
        ),
    )
    monkeypatch.setattr(
        runner,
        "engineering",
        lambda *a: {"measured_cells": 58, "seconds_per_cell": 1, "peak_vram_bytes": 0},
    )
    item = prepared()
    monkeypatch.setattr(
        runner,
        "_pair",
        lambda *a: {"image_sha256": "a" * 64, "clean_prepared": item, "corrupt_prepared": item},
    )

    def recruit(runtime, root, items, excluded, cfg, store, budget):
        assert len(excluded) == 167 and "train:167" in excluded
        assert cfg["replication_images"] == 24 and cfg["max_screen_images"] == 200
        return [
            {"base_image_id": f"train:{i}", "prompt_id": "closed_v1", "image_sha256": "a" * 64}
            for i in range(168, 168 + images)
        ]

    monkeypatch.setattr(runner, "recruit", recruit)
    calls = []
    output = tmp_path / "run"

    def search(runtime, root, by_id, pairs, scopes, stage, directory, budget):
        frozen = json.loads((directory / "selected.json").read_text())
        assert frozen["frozen_before_scientific_patches"]
        assert len({r["base_image_id"] for r in pairs}) == images
        assert not {r["base_image_id"] for r in pairs} & set(frozen["excluded_original_images"])
        assert all(r["token_groups"]["non_image"] == [0, 5, 6, 7] for r in pairs)
        if stage == "S":
            assert json.loads((directory / "secondary-decision.json").read_text())["run_secondary"]
        calls.append((stage, list(scopes)))
        return [
            primary_row(
                scope,
                p["base_image_id"],
                p["prompt_id"],
                scope == "prefix" if trigger else scope in ("prefix", "image"),
            )
            for p in pairs
            for scope in scopes
        ]

    monkeypatch.setattr(runner, "search", search)
    exposure = tmp_path / "exposure.json"
    exposure.write_text("{}")
    permission = tmp_path / "permission.json"
    permission.write_text(json.dumps(approval()))
    args = SimpleNamespace(
        config=ROOT / "configs/experiment-a3-v1-a100.json",
        exposure_source=exposure,
        resource_approval=permission,
        dataset_root=tmp_path / "dataset",
        output=output,
        reservation_ends_at=(datetime.now(UTC) + timedelta(hours=3)).isoformat(),
    )
    if not images:
        with pytest.raises(ValueError, match="no qualifying fresh photographs"):
            runner.run(args)
        assert calls == [] and not (output / "completed.json").exists()
        assert (
            json.loads((output / "execution.json").read_text())["sessions"][-1]["status"]
            == "failed"
        )
    else:
        runner.run(args)
        assert calls == [("P", list(runner.PRIMARY))] + (
            [("S", list(runner.SECONDARY))] if trigger else []
        )
        assert (output / "completed.json").is_file()
        assert json.loads((output / "admission-bounded-study.json").read_text())["cells"] == 1280


def masked_row(image, prompt, parsed=True):
    generation = {
        "parse_success": parsed,
        "predicted_labels": ["dent"],
        "generated_text": "PRIVATE_ANSWER",
    }
    return {
        "base_image_id": image,
        "prompt_id": prompt,
        "condition": "corrupted",
        "status": "completed",
        "site": None,
        "lamp_reported": False,
        "generation": generation,
        "label_metrics": runner.label_metrics(
            generation, ["dent", "lamp broken"], ["dent", "lamp broken"], ["dent"]
        ),
        "prefill_trace": {"calls": []},
        "next_token": {"max_abs_logit_error": 1.0},
    }


def test_report_averages_within_photos_and_retains_unknown_collateral_for_invalid_json(tmp_path):
    rows = [
        masked_row("train:a", "closed_v1"),
        masked_row("train:a", "closed_v2"),
        masked_row("train:b", "closed_v1", False),
    ]
    pairs = [{"base_image_id": r["base_image_id"], "prompt_id": r["prompt_id"]} for r in rows]
    cohort = {"pairs": pairs, "original_images": 2, "frozen_before_scientific_patches": True}
    table = aggregate(rows, cohort, {})
    masked = table[0]
    assert masked["eligible_pairs"] == 3 and masked["original_images"] == 2
    assert masked["recovery_fraction"] == {"mean": 0, "median": 0}
    assert masked["parse_failures"] == 1 and masked["collateral_valid_pairs"] == 2
    assert masked["collateral_valid_images"] == 1
    assert masked["nonlamp_annotation_disagreements"] == {"mean": 0, "median": 0}
    partial = aggregate(rows[:1], cohort, {})[0]
    assert partial["incomplete_pairs"] == 2 and partial["recovery_fraction"]["mean"] is None
    with pytest.raises(ValueError, match="duplicate"):
        aggregate([*rows, rows[0]], cohort, {})
    run = tmp_path / "run"
    (run / "cells").mkdir(parents=True)
    for i, r in enumerate(rows):
        (run / "cells" / f"{i}.json").write_text(json.dumps(r))
    (run / "selected.json").write_text(json.dumps(cohort))
    config = runner.load_config(ROOT / "configs/experiment-a3-v1-a100.json")
    (run / "protocol.json").write_text(
        json.dumps(
            {
                "config": config,
                "code": {},
                "config_sha256": "a" * 64,
                "exposure_source_sha256": "b" * 64,
                "excluded_original_images": ["train:PRIVATE"],
            }
        )
    )
    groups = {k: list(v) for k, v in prefix_token_groups(prepared()).items()}
    (run / "engineering.json").write_text(
        json.dumps(
            {
                "base_image_id": "train:PRIVATE",
                "examples": {p: {"groups": groups} for p in config["prompts"]},
            }
        )
    )
    result = build_report(run, tmp_path / "report")
    text = (tmp_path / "report/aggregate.json").read_text()
    assert not result["run_completed"] and "PRIVATE_ANSWER" not in text and "train:" not in text
    for name in ["behavior", "scores", "map"]:
        assert (tmp_path / f"report/token-scope-{name}.png").is_file()
        assert (tmp_path / f"report/token-scope-{name}.svg").is_file()


def test_numerical_audit_reconstructs_scope_masked_input_and_checks_native_hashes(tmp_path):
    site = RestorationSite.from_prepared(prepared(), 0, "image")
    native = torch.ones(8, 3, dtype=torch.bfloat16)

    def trace(length):
        blocks = nn.ModuleList([nn.Identity()])
        with restoration_hooks(blocks, [site], clean_states={0: native}) as t:
            blocks[0](torch.zeros(1, length, 3, dtype=torch.bfloat16))
        return _trace_summary(t)

    row = {
        "base_image_id": "train:a",
        "prompt_id": "closed_v1",
        "status": "completed",
        "site": asdict(site),
        "prefill_trace": trace(8),
        "generation": {"prepared_input_sha256": "masked", "trace": trace(10)},
        "scores": {"a": {"text": "answer", "trace": trace(11)}},
    }
    frozen = {
        "pairs": [
            {
                "base_image_id": "train:a",
                "prompt_id": "closed_v1",
                "token_groups": {"image": list(site.positions)},
                "corrupted": {"prepared_input_sha256": "masked"},
            }
        ]
    }
    (tmp_path / "states").mkdir()
    state = tmp_path / "states/example.pt"
    torch.save(native, state)
    state.with_suffix(".json").write_text(json.dumps({"sha256": sha256_file(state)}))
    result = numerical_audit(tmp_path, [row], frozen)
    assert result["saved_hook_call_records_checked"] == 3
    assert result["generated_coordinate_comparisons"] == 5
    assert result["native_state_file_hashes_verified"] == 1
    row["generation"]["prepared_input_sha256"] = "clean"
    with pytest.raises(ValueError, match="masked input"):
        numerical_audit(tmp_path, [row], frozen)
    row["generation"]["prepared_input_sha256"] = "masked"
    state.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        numerical_audit(tmp_path, [row], frozen)


@pytest.mark.parametrize("last_valid,expected", [(True, 0.75), (False, 0.25)])
def test_recovery_and_edit_sizes_weight_photos_instead_of_repeated_prompts(last_valid, expected):
    rows = [
        masked_row("train:a", "closed_v1"),
        masked_row("train:a", "closed_v2"),
        masked_row("train:b", "closed_v1", last_valid),
    ]
    pairs = [{"base_image_id": r["base_image_id"], "prompt_id": r["prompt_id"]} for r in rows]
    for row, recovered, norm in zip(rows, (True, False, last_valid), (1, 3, 9), strict=True):
        row.update(condition="P:0:image", site={"scope": "image"}, lamp_reported=recovered)
        if recovered:
            row["generation"]["predicted_labels"].append("lamp broken")
        row["label_metrics"] = runner.label_metrics(
            row["generation"], ["dent", "lamp broken"], ["dent", "lamp broken"], ["dent"]
        )
        row["prefill_trace"] = {
            "calls": [
                {
                    "copied_position_count": 4,
                    "changed_token_counts": [2],
                    "actual_edit_norms": [norm],
                }
            ]
        }
    result = aggregate(rows, {"pairs": pairs}, {})[1]
    assert result["eligible_pairs"] == 3 and result["original_images"] == 2
    assert result["recovery_fraction"] == {"mean": expected, "median": expected}
    assert result["clean_answer_exact_fraction"] == {"mean": expected, "median": expected}
    assert result["prefill_edit_norm"] == {"mean": 5.5, "median": 5.5}
