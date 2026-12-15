"""A4 fixed comparisons, native token edits, fresh cohort and safe paired reporting."""

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vlm_jspace.restoration_groups_run as runner
from vlm_jspace.artifacts import collect_code_provenance, sha256_file, stable_hash
from vlm_jspace.models import PreparedQwenInput, QwenSequencePositions
from vlm_jspace.models.restoration import RestorationSite, restoration_hooks
from vlm_jspace.restoration_groups_report import (
    aggregate,
    audit_records,
    build_report,
    paired_comparisons,
)
from vlm_jspace.restoration_scope_run import label_metrics
from vlm_jspace.restoration_sites import _trace_summary
from vlm_jspace.restoration_sites_run import CellStore, ExecutionBudget

ROOT = Path(__file__).resolve().parents[1]


def prepared():
    ids = torch.tensor([[10, 99, 99, 99, 99, 20, 21, 22]])
    masks = [torch.zeros_like(ids, dtype=torch.bool) for _ in range(6)]
    masks[0][:, 1:5] = True
    masks[1][:, 5:7] = True
    masks[2][:, 7] = True
    return PreparedQwenInput(
        {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, QwenSequencePositions(*masks)
    )


def groups():
    p = prepared()
    return runner.checked_groups({"clean_prepared": p, "corrupt_prepared": p})


def config():
    return runner.load_config(ROOT / "configs/experiment-a4-v1-a100.json")


def approval():
    return {
        "study": runner.STUDY,
        "approved": True,
        "max_hours": 4,
        "visible_gpu_count": 1,
        "execution_queues": 1,
        "physical_host_gpu_count": 4,
        "allow_full_four_gpu_host": True,
    }


def test_h100_amendment_changes_only_hardware_identity_and_requires_matching_approval(tmp_path):
    h100 = runner.load_config(ROOT / "configs/experiment-a4-v1-h100.json")
    assert {**h100, "study": runner.STUDY} == config()
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(approval()))
    with pytest.raises(ValueError):
        runner.resource_approval(path, runner.H100_STUDY)
    approved = {
        **approval(),
        "study": runner.H100_STUDY,
        "reserved_gpu_count": 1,
        "allow_full_four_gpu_host": False,
    }
    path.write_text(json.dumps(approved))
    assert runner.resource_approval(path, runner.H100_STUDY) == approved
    path.write_text(json.dumps({**approved, "reserved_gpu_count": 4}))
    with pytest.raises(ValueError):
        runner.resource_approval(path, runner.H100_STUDY)


def selected(image="train:a", prompt="closed_v1"):
    return {
        "base_image_id": image,
        "prompt_id": prompt,
        "eligible": True,
        "true_labels": ["dent", "lamp broken"],
        "image_sha256": "a" * 64,
        "clean": {
            "parse_success": True,
            "predicted_labels": ["dent", "lamp broken"],
            "prepared_input_sha256": "clean",
        },
        "corrupted": {
            "parse_success": True,
            "predicted_labels": ["dent"],
            "prepared_input_sha256": "masked",
        },
        "token_groups": {k: list(v) for k, v in groups().items()},
    }


def test_exact_partition_and_fixed_add_one_leave_one_out():
    g = groups()
    base = [set(g[k]) for k in runner.BASES]
    assert sum(map(len, base)) == len(set().union(*base)) == len(g["prefix"])
    for name, group in [
        ("question", "user_text"),
        ("assistant", "assistant_prefix"),
        ("template", "template_remainder"),
    ]:
        add = "image_assistant_prefix" if name == "assistant" else "image_" + name
        assert set(g[add]) == set(g["image"]) | set(g[group])
        assert set(g["prefix_without_" + name]) == set(g["prefix"]) - set(g[group])
    p = prepared()
    q = prepared()
    q.positions.user_text[:, 5] = False
    with pytest.raises(ValueError, match="maps differ"):
        runner.checked_groups({"clean_prepared": p, "corrupt_prepared": q})


@pytest.mark.parametrize("scope", runner.SCOPES)
def test_every_scope_modifies_actual_block_zero_and_never_generated_or_unselected_positions(scope):
    blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
    site = RestorationSite.from_prepared(prepared(), 0, scope)
    clean = torch.arange(24, dtype=torch.bfloat16).reshape(8, 3)
    clean[1] = 0
    for length in (8, 10, 14):
        hidden = torch.zeros(1, length, 3, dtype=torch.bfloat16)
        with restoration_hooks(blocks, [site], clean_states={0: clean}) as trace:
            changed = blocks[0](hidden)
            assert torch.equal(blocks[1](hidden), hidden)
        assert torch.equal(changed[0, list(site.positions)], clean[list(site.positions)])
        untouched = sorted(set(range(length)) - set(site.positions))
        assert torch.equal(changed[:, untouched], hidden[:, untouched])
        assert trace.max_state_error == trace.max_unselected_error == 0
        assert trace.calls[0]["generated_positions_checked"] == length - 8
        assert trace.calls[0]["copied_position_count"] == len(site.positions)
        for mode in ("no_op", "zero", "masked"):
            with restoration_hooks(
                blocks,
                [site],
                zero=mode == "zero",
                clean_states={0: hidden[0, :8]} if mode == "masked" else None,
            ) as t:
                assert torch.equal(blocks[0](hidden), hidden)
            assert t.calls[0]["changed_token_counts"] == [0]
    assert all(not b._forward_hooks for b in blocks)


@pytest.mark.parametrize("scope", runner.MATCHED)
def test_magnitude_control_uses_same_pair_image_norm_and_audits_actual_bf16_rounding(scope):
    masked = torch.zeros(8, 3, dtype=torch.bfloat16)
    clean = torch.full_like(masked, 2)
    clean[1:5] = 1
    source, d = runner.matched_state(clean, masked, groups(), scope)
    assert source.dtype == torch.bfloat16 and d["match_valid"]
    assert d["relative_error"] <= 0.001 and 0 < d["scale"] < 1
    indices = list(groups()[scope])
    assert torch.all(source[sorted(set(range(8)) - set(indices))] == 0)
    assert (
        float((source[indices].double() - masked[indices].double()).norm()) == d["actual_edit_norm"]
    )
    assert torch.equal(
        clean,
        torch.where(
            torch.arange(8)[:, None].expand(8, 3).ge(1)
            & torch.arange(8)[:, None].expand(8, 3).lt(5),
            torch.ones_like(clean),
            torch.full_like(clean, 2),
        ),
    )
    _, zero = runner.matched_state(masked, masked, groups(), scope)
    assert not zero["match_valid"] and zero["zero_target"]
    with pytest.raises(ValueError, match="BF16"):
        runner.matched_state(clean.float(), masked, groups(), scope)
    with pytest.raises(ValueError, match="preregistered"):
        runner.matched_state(clean, masked, groups(), "image_question")


@pytest.mark.parametrize(
    "field,value",
    [
        ("layer", 1),
        ("scopes", ["prefix"]),
        ("magnitude_matched_scopes", []),
        ("magnitude_relative_tolerance", 0.01),
        ("cohort_images", 25),
        ("max_screen_images", 201),
        ("benchmark_cells", 82),
        ("test_split_used", True),
        ("parity_atol", 0.001),
        ("forecast_buffer", 1.1),
        ("execution_budget_seconds", 14401),
    ],
)
def test_protocol_cannot_drift(tmp_path, field, value):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({**config(), field: value}))
    with pytest.raises(ValueError):
        runner.load_config(p)


@pytest.mark.parametrize(
    "field,value",
    [
        ("study", "experiment-a3-token-scope-v1-a100"),
        ("approved", False),
        ("allow_full_four_gpu_host", False),
        ("visible_gpu_count", 4),
        ("max_hours", 5),
    ],
)
def test_previous_or_incomplete_approval_cannot_authorize_a4(tmp_path, field, value):
    p = tmp_path / "approval.json"
    p.write_text(json.dumps({**approval(), field: value}))
    with pytest.raises(ValueError, match="fresh explicit A4"):
        runner.resource_approval(p)


@pytest.mark.parametrize("images", [0, 10, 24])
def test_pipeline_freezes_fresh_cohort_then_all_fixed_conditions_and_diagnostics(
    monkeypatch, tmp_path, images
):
    cfg = config()
    monkeypatch.setattr(
        runner,
        "load_exposure",
        lambda *a: {
            "excluded_original_images": [f"train:{i}" for i in range(1, 241)],
            "a3_checkpoint": {},
        },
    )
    monkeypatch.setattr(runner, "gpu_preflight", lambda *a: {})
    monkeypatch.setattr(runner, "checkpoint_preflight", lambda: {})
    code = replace(collect_code_provenance(ROOT), git_dirty=False)
    monkeypatch.setattr(runner, "collect_code_provenance", lambda *a: code)
    annotations = [
        SimpleNamespace(identity=f"train:{i}", image_id=i, eligible=True, labels=["lamp broken"])
        for i in range(1, 290)
    ]
    monkeypatch.setattr(
        runner,
        "load_cardd_split",
        lambda root, split: (
            SimpleNamespace(images=annotations, annotation_sha256=cfg["train_annotation_sha256"])
            if split == "train"
            else pytest.fail("test split accessed")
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
        lambda *a: {"measured_cells": 86, "seconds_per_cell": 1, "peak_vram_bytes": 0},
    )
    p = prepared()
    monkeypatch.setattr(
        runner,
        "_pair",
        lambda *a: {"image_sha256": "a" * 64, "clean_prepared": p, "corrupt_prepared": p},
    )

    def recruit(runtime, root, items, excluded, cfg, store, budget):
        assert len(excluded) == 241 and "train:241" in excluded
        assert cfg["replication_images"] == 24 and cfg["max_screen_images"] == 200
        return [selected(f"train:{i}") for i in range(242, 242 + images)]

    monkeypatch.setattr(runner, "recruit", recruit)
    calls = []

    def search(runtime, root, by_id, pairs, output, budget, *, stage="P", scopes=runner.SCOPES):
        cohort = json.loads((output / "selected.json").read_text())
        assert cohort["frozen_before_scientific_patches"] and len(pairs) == images
        calls.append((stage, scopes))
        return []

    monkeypatch.setattr(runner, "search", search)
    exposure, permission = tmp_path / "exposure.json", tmp_path / "permission.json"
    exposure.write_text("{}")
    permission.write_text(json.dumps(approval()))
    args = SimpleNamespace(
        config=ROOT / "configs/experiment-a4-v1-a100.json",
        exposure_source=exposure,
        resource_approval=permission,
        dataset_root=tmp_path / "data",
        output=tmp_path / "run",
        reservation_ends_at=(datetime.now(UTC) + timedelta(hours=3)).isoformat(),
    )
    if not images:
        with pytest.raises(ValueError, match="no qualifying"):
            runner.run(args)
        assert not calls and not (args.output / "completed.json").exists()
    else:
        runner.run(args)
        assert calls == [("P", runner.SCOPES), ("M", runner.MATCHED)]
        assert (
            json.loads((args.output / "admission-bounded-study.json").read_text())["cells"] == 1712
        )
        changed = json.loads((args.output / "selected.json").read_text())
        changed["pairs"][0]["base_image_id"] = "train:1"
        (args.output / "selected.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="cohort"):
            runner.run(args)


def synthetic_row(p, scope, stage="P", recovered=False, parsed=True):
    gen = {
        "parse_success": parsed,
        "predicted_labels": ["dent"] + (["lamp broken"] if recovered else []),
        "generated_text": json.dumps({"labels": ["dent"] + (["lamp broken"] if recovered else [])})
        if parsed
        else "PRIVATE_INVALID",
        "private_note": "PRIVATE_OUTPUT",
        "prepared_input_sha256": "masked",
    }
    row = {
        "base_image_id": p["base_image_id"],
        "prompt_id": p["prompt_id"],
        "status": "completed",
        "condition": "corrupted" if scope == "masked" else f"{stage}:0:{scope}",
        "stage": stage,
        "site": None,
        "generation": gen,
        "lamp_reported": bool(parsed and recovered),
        "label_metrics": label_metrics(
            gen,
            p["true_labels"],
            p["clean"]["predicted_labels"],
            p["corrupted"]["predicted_labels"],
        ),
        "next_token": {
            "max_abs_logit_error": 1.0,
            "rms_logit_error": 0.1,
            "kl_clean_to_changed": 0.2,
            "argmax_equal": False,
        },
        "scores": {
            family: {"text": family, "log_likelihood": -2.0, "trace": {"calls": []}}
            for family in ("annotated", "clean_report")
        },
        "paired_annotation_margin": 0.0,
        "paired_clean_report_margin": 0.0,
        "prefill_trace": {"calls": []},
    }
    clean, masked = torch.ones(8, 3, dtype=torch.bfloat16), torch.zeros(8, 3, dtype=torch.bfloat16)
    if scope != "masked":
        site = RestorationSite.from_prepared(prepared(), 0, scope)
        source = clean
        if stage == "M":
            source, row["magnitude_matching"] = runner.matched_state(clean, masked, groups(), scope)

        def trace(length):
            blocks = nn.ModuleList([nn.Identity()])
            with restoration_hooks(blocks, [site], clean_states={0: source}) as t:
                blocks[0](torch.zeros(1, length, 3, dtype=torch.bfloat16))
            return _trace_summary(t)

        row.update(site=asdict(site), prefill_trace=trace(8))
        row["generation"]["trace"] = trace(10)
        for score in row["scores"].values():
            score["trace"] = trace(11)
    return row


def test_reports_preserve_photo_weighting_missing_invalid_and_matched_outcomes(tmp_path):
    pairs = [selected(), selected(prompt="closed_v2"), selected("train:b")]
    cohort = {"pairs": pairs, "original_images": 2, "frozen_before_scientific_patches": True}
    rows = [synthetic_row(p, "masked") for p in pairs]
    rows += [synthetic_row(p, "image", recovered=i == 0) for i, p in enumerate(pairs)]
    rows += [synthetic_row(p, "prefix", recovered=True) for p in pairs]
    table = aggregate(rows, cohort)
    image = next(r for r in table if r["scope"] == "image")
    assert image["recovery_fraction"] == {"mean": 0.25, "median": 0.25}
    assert image["eligible_pairs"] == 3 and image["restored_images"] == 1
    missing = next(r for r in table if r["scope"] == "image_question")
    assert missing["incomplete_pairs"] == 3 and missing["recovery_fraction"]["mean"] is None
    invalid = synthetic_row(pairs[0], "image_question", recovered=True, parsed=False)
    result = aggregate([*rows, invalid], cohort)
    r = next(r for r in result if r["scope"] == "image_question")
    assert (
        r["parse_failures"] == 1 and r["restored_pairs"] == 0 and r["collateral_valid_pairs"] == 0
    )
    paired = paired_comparisons(rows, cohort)
    assert paired["image_fails_prefix_succeeds"]["eligible_pairs"] == 2
    assert paired["image_fails_prefix_succeeds"]["original_images"] == 2
    comparison = next(r for r in paired["comparisons"] if r["scope"] == "image")
    assert comparison["outcomes"] == {"both_recovered": 1, "reference_only": 2}
    assert comparison["recovery_difference"] == {"mean": -0.75, "median": -0.75}


def test_safe_report_reconstructs_magnitude_and_native_edits_and_renders_all_views(tmp_path):
    p = selected()
    cohort = {"pairs": [p], "original_images": 1, "frozen_before_scientific_patches": True}
    rows = [synthetic_row(p, "masked")]
    rows += [
        synthetic_row(p, s, stage, recovered=True)
        for stage, scopes in [("P", runner.SCOPES), ("M", runner.MATCHED)]
        for s in scopes
    ]
    run = tmp_path / "run"
    (run / "cells").mkdir(parents=True)
    (run / "states").mkdir()
    native = run / "states" / (stable_hash([p["base_image_id"], p["prompt_id"], 0]) + ".pt")
    torch.save(
        {
            "clean": {0: torch.ones(8, 3, dtype=torch.bfloat16)},
            "corrupted": {0: torch.zeros(8, 3, dtype=torch.bfloat16)},
        },
        native,
    )
    native.with_suffix(".json").write_text(
        json.dumps(
            {
                "sha256": sha256_file(native),
                "clean_input_sha256": "clean",
                "corrupted_input_sha256": "masked",
            }
        )
    )
    for i, r in enumerate(rows):
        (run / "cells" / f"{i}.json").write_text(json.dumps(r))
    (run / "selected.json").write_text(json.dumps(cohort))
    (run / "protocol.json").write_text(
        json.dumps(
            {
                "config": config(),
                "code": {},
                "config_sha256": "a" * 64,
                "exposure_source_sha256": "b" * 64,
                "excluded_original_images": ["train:PRIVATE"],
            }
        )
    )
    (run / "engineering.json").write_text(
        json.dumps(
            {
                "base_image_id": "train:PRIVATE",
                "examples": {"closed_v1": {"groups": p["token_groups"]}},
            }
        )
    )
    result = build_report(run, tmp_path / "report")
    assert result["numerical_audit"]["native_prefill_edits_recomputed"] == 11
    assert "PRIVATE" not in (tmp_path / "report/aggregate.json").read_text()
    assert "train:" not in (tmp_path / "report/aggregate.json").read_text()
    for name in ["lamp-recovery", "other-labels", "answer-scores", "token-groups"]:
        assert (tmp_path / f"report/{name}.png").is_file()
        assert (tmp_path / f"report/{name}.svg").is_file()
    rows[-1]["magnitude_matching"]["scale"] += 1e-13
    assert audit_records(run, rows, cohort)["native_prefill_edits_recomputed"] == 11
    rows[-1]["magnitude_matching"]["scale"] += 0.1
    with pytest.raises(ValueError, match="magnitude metadata"):
        audit_records(run, rows, cohort)


def test_failed_measurements_remain_immutable_and_protocol_resume_rejects_drift(tmp_path):
    budget = ExecutionBudget(tmp_path, config(), datetime.now(UTC) + timedelta(hours=1))
    store = CellStore(tmp_path / "cells")

    def fail():
        raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError, match="synthetic failure"):
        runner._once(store, ["train:a", "closed_v1", "P:0:image_question"], budget, fail)
    assert store.rows()[0]["status"] == "failed"
    with pytest.raises(RuntimeError, match="previous cell failed"):
        runner._once(store, ["train:a", "closed_v1", "P:0:image_question"], budget, lambda: {})
    runner.freeze(tmp_path / "protocol.json", {"code": "a"})
    with pytest.raises(ValueError, match="incompatible resume"):
        runner.freeze(tmp_path / "protocol.json", {"code": "b"})
    budget.finish("completed")


def test_bf16_rounding_that_misses_norm_target_is_explicitly_unmatched():
    masked = torch.zeros(8, 3, dtype=torch.bfloat16)
    clean = torch.full_like(masked, 16)
    clean[1:5] = 1
    _, diagnostic = runner.matched_state(clean, masked, groups(), "prefix")
    assert not diagnostic["match_valid"] and diagnostic["relative_error"] > 0.001


def test_all_scopes_and_scaled_sources_execute_and_resume_as_immutable_cells(monkeypatch, tmp_path):
    p = selected()
    clean_prepared, masked_prepared = prepared(), prepared()
    pair = {
        "image_sha256": "a" * 64,
        "clean_prepared": clean_prepared,
        "corrupt_prepared": masked_prepared,
    }
    monkeypatch.setattr(runner, "_pair", lambda *a: pair)
    monkeypatch.setattr(
        runner, "prepared_input_hash", lambda item: "clean" if item is clean_prepared else "masked"
    )
    clean = torch.ones(8, 3, dtype=torch.bfloat16)
    masked = torch.zeros_like(clean)

    def capture(runtime, pair, layers, directory, key, budget):
        directory.mkdir(exist_ok=True)
        torch.save(
            {"clean": {0: clean}, "corrupted": {0: masked}},
            directory / (stable_hash(list(key)) + ".pt"),
        )
        return torch.ones(5), {0: clean}

    monkeypatch.setattr(runner, "capture_pair", capture)
    monkeypatch.setattr(
        runner, "measure_baseline", lambda *a: {**synthetic_row(p, "masked"), "condition": a[-1]}
    )

    def measure(runtime, pair, selected, candidates, logits, site, states, baseline, stage):
        row = synthetic_row(p, site.scope, stage, recovered=True)
        assert set(states) == {0}
        return row

    monkeypatch.setattr(runner, "measure_pair", measure)
    budget = ExecutionBudget(tmp_path, config(), datetime.now(UTC) + timedelta(hours=1))
    for stage, scopes in [("P", runner.SCOPES), ("M", runner.MATCHED)]:
        results = runner.search(
            None,
            tmp_path,
            {p["base_image_id"]: None},
            [p],
            tmp_path,
            budget,
            stage=stage,
            scopes=scopes,
        )
        assert len(results) == len(scopes)
        assert all(r["site"]["layer"] == 0 for r in results)
    assert len(CellStore(tmp_path / "cells").rows()) == 13
    monkeypatch.setattr(runner, "measure_pair", lambda *a: pytest.fail("immutable cell rerun"))
    runner.search(None, tmp_path, {p["base_image_id"]: None}, [p], tmp_path, budget)
    p["token_groups"]["image_question"] = [1]
    with pytest.raises(ValueError, match="token groups changed"):
        runner.search(None, tmp_path, {p["base_image_id"]: None}, [p], tmp_path, budget)
    budget.finish("completed")


def test_complete_86_cell_engineering_gate_runs_all_native_modes_and_scaled_controls(
    monkeypatch, tmp_path
):
    import vlm_jspace.restoration_scope_run as a3

    p = prepared()
    pair = {"clean_prepared": p, "corrupt_prepared": p, "alignment": {"passed": True}}
    clean = torch.ones(8, 3, dtype=torch.bfloat16)
    masked = torch.zeros_like(clean)
    for module in (runner, a3):
        monkeypatch.setattr(module, "_pair", lambda *a: pair)

    def prefill(runtime, prepared, *, layers=(), **kwargs):
        return torch.zeros(5), {layer: masked for layer in layers}, {}

    monkeypatch.setattr(a3, "prefill", prefill)
    monkeypatch.setattr(runner, "prefill", prefill)

    def capture(runtime, pair, layers, directory, key, budget):
        directory.mkdir(exist_ok=True)
        torch.save(
            {
                "clean": {layer: clean for layer in layers},
                "corrupted": {layer: masked for layer in layers},
            },
            directory / (stable_hash(list(key)) + ".pt"),
        )
        return torch.zeros(5), {layer: clean for layer in layers}

    monkeypatch.setattr(a3, "capture_pair", capture)

    def assess(
        runtime,
        pair,
        prompt,
        candidates,
        logits,
        site=None,
        states=None,
        *,
        clean=False,
        zero=False,
    ):
        if site:

            def trace(length):
                blocks = nn.ModuleList([nn.Identity() for _ in range(28)])
                with restoration_hooks(blocks, [site], clean_states=states, zero=zero) as t:
                    blocks[site.layer](torch.zeros(1, length, 3, dtype=torch.bfloat16))
                return _trace_summary(t)

            initial, generated = trace(8), trace(10)
        else:
            initial = generated = {"calls": []}
        return {
            "prefill_trace": initial,
            "generation": {"generated_token_ids": [1], "trace": generated},
            "scores": {},
            "next_token": {"max_abs_logit_error": 0},
            "peak_vram_bytes": 0,
        }

    monkeypatch.setattr(a3, "_assess", assess)
    monkeypatch.setattr(runner, "_assess", assess)

    def measure(runtime, pair, selected, candidates, logits, site, states, baseline, stage):
        return assess(runtime, pair, selected["prompt_id"], candidates, logits, site, states)

    monkeypatch.setattr(runner, "measure_pair", measure)
    budget = ExecutionBudget(tmp_path, config(), datetime.now(UTC) + timedelta(hours=1))
    qa = runner.engineering(
        None,
        tmp_path,
        SimpleNamespace(identity="train:engineering", labels=["lamp broken"]),
        config(),
        tmp_path,
        budget,
    )
    assert qa["passed"] and qa["measured_cells"] == 86
    assert len(qa["parity"]) == 58 and len(qa["final_next_token"]) == 2
    assert len(CellStore(tmp_path / "engineering-magnitude").rows()) == 4
    for example in qa["examples"].values():
        assert set(runner.SCOPES).issubset(example["groups"])
    budget.finish("completed")
