"""A6 authorization, immutable reconstruction, paired endpoints and bounded execution."""

import argparse
import json
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_restoration_groups import prepared, synthetic_row
from test_restoration_spatial import pair as selected_pair
from torch import nn

import vlm_jspace.compact_report as report
import vlm_jspace.compact_run as runner
from vlm_jspace.artifacts import (
    atomic_write_json,
    collect_code_provenance,
    sha256_file,
    stable_hash,
)
from vlm_jspace.compact_data import A5_ARCHIVE, A5_PRODUCER, partitions, save_numerical
from vlm_jspace.models.restoration import restoration_hooks
from vlm_jspace.restoration_sites import _trace_summary
from vlm_jspace.restoration_sites_run import CellStore, ExecutionBudget

ROOT = Path(__file__).resolve().parents[1]


def config():
    return runner.load_config(ROOT / "configs/experiment-a6-v1-h100.json")


def authorized():
    return {
        "study": runner.STUDY,
        "approved": True,
        "max_hours": 4,
        "max_project_service_units": 16,
        "reserved_gpu_count": 1,
        "visible_gpu_count": 1,
        "execution_queues": 1,
        "a5_resources_released_verified": True,
    }


def followup_parent(tmp_path):
    directory = tmp_path / "parent"
    pairs = []
    for i in range(12):
        for prompt in runner.PROMPTS:
            p = selected_pair(f"train:new{i}", prompt)
            eligible = i < 8 and (prompt == "closed_v1" or i < 2)
            if eligible:
                pairs.append(p)
            atomic_write_json(
                directory / "screen" / (stable_hash([i, prompt]) + ".json"),
                {**p, "eligible": eligible, "status": "completed"},
            )
    atomic_write_json(
        directory / "selected.json",
        {"pairs": pairs, "original_images": 8, "frozen_before_compact_outcomes": True},
    )
    manifest = {
        "parent_archive_sha256": runner.PARENT_ARCHIVE,
        "parent_gpu_producer": "379af7280f7631517082d77e6a3555ae036100ee",
        "parent_outcomes_known": True,
        "new_blind_confirmation": False,
        "files": {
            p.relative_to(directory).as_posix(): sha256_file(p)
            for p in [directory / "selected.json", *sorted((directory / "screen").glob("*.json"))]
        },
    }
    atomic_write_json(directory / "manifest.json", manifest)
    followup = runner.load_config(ROOT / "configs/experiment-a6-jspace-v1-h100.json")
    followup["parent_manifest_sha256"] = sha256_file(directory / "manifest.json")
    return directory, followup


def test_followup_cannot_reuse_original_approval_or_silently_raise_frozen_fit_cap(tmp_path):
    followup = runner.load_config(ROOT / "configs/experiment-a6-jspace-v1-h100.json")
    assert followup["fit_cap_seconds"] == 2700 and config()["fit_cap_seconds"] == 1200
    p = tmp_path / "approval.json"
    p.write_text(json.dumps(authorized()))
    with pytest.raises(ValueError, match="fresh explicit"):
        runner.approval(p, runner.FOLLOWUP_STUDY)
    p.write_text(
        json.dumps(
            {
                **authorized(),
                "study": runner.FOLLOWUP_STUDY,
                "max_fit_seconds": 2700,
                "a6_resources_released_verified": True,
            }
        )
    )
    assert runner.approval(p, runner.FOLLOWUP_STUDY)["max_fit_seconds"] == 2700
    approved = json.loads(p.read_text())
    for remaining in (0, 2701, float("nan")):
        p.write_text(json.dumps({**approved, "remaining_fit_seconds": remaining}))
        with pytest.raises(ValueError, match="fresh explicit"):
            runner.approval(p, runner.FOLLOWUP_STUDY)
    p.write_text(json.dumps({**config(), "fit_cap_seconds": 2700}))
    with pytest.raises(ValueError, match="frozen"):
        runner.load_config(p)


def test_parent_cohort_inventory_hashes_and_known_outcomes_are_enforced(tmp_path):
    directory, followup = followup_parent(tmp_path)
    cohort, manifest = runner.parent_material(directory, followup)
    assert len(cohort["pairs"]) == 10 and manifest["new_blind_confirmation"] is False
    changed = directory / "selected.json"
    changed.write_text("{}")
    with pytest.raises(ValueError, match="record changed"):
        runner.parent_material(directory, followup)


def test_full_transport_auditor_rejects_transpose_and_context_mean_errors(monkeypatch, tmp_path):
    transport = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    head = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    gain = torch.tensor([2.0, 3.0])
    indices = torch.randperm(3, generator=torch.Generator().manual_seed(17))
    rows = head * gain
    dictionaries = {
        method: value / value.norm(dim=1, keepdim=True)
        for method, value in (("ordinary", rows), ("jspace", rows @ transport))
    }
    files = {tmp_path / "transport.pt": {"matrix": transport}}
    files.update(
        {tmp_path / f"transport-contexts/{i}.pt": {"matrix": transport.clone()} for i in range(4)}
    )
    files[tmp_path / "transport-probes.pt"] = {"rows": transport.repeat(2, 4, 1, 1)}
    files[tmp_path / "dictionary-audit.pt"] = {
        "indices": indices,
        "unembedding_rows": head[indices],
        "final_norm_gain": gain,
    }
    monkeypatch.setattr(report, "load_artifact", lambda p: files[p])
    result = report.audit_full_transport(tmp_path, dictionaries)
    assert result["maximum_dictionary_sample_error"] == 0
    wrong = rows @ transport.T
    with pytest.raises(ValueError, match="orientation"):
        report.audit_full_transport(
            tmp_path, {**dictionaries, "jspace": wrong / wrong.norm(dim=1, keepdim=True)}
        )
    files[tmp_path / "transport-probes.pt"]["rows"][1, 0, 0, 0] += 0.1
    with pytest.raises(ValueError, match="probe replay"):
        report.audit_full_transport(tmp_path, dictionaries)
    files[tmp_path / "transport-probes.pt"]["rows"] = transport.repeat(2, 4, 1, 1)
    files[tmp_path / "transport-contexts/3.pt"]["matrix"] += 0.1
    with pytest.raises(ValueError, match="context mean"):
        report.audit_full_transport(tmp_path, dictionaries)


@pytest.mark.parametrize(
    "key,value",
    [
        ("site", "image"),
        ("budgets", [25, 100]),
        ("parity_atol", 0.01),
        ("fit_cap_seconds", 7200),
        ("cohort_images", 100),
        ("test_split_used", True),
        ("forecast_buffer", 1.0),
    ],
)
def test_frozen_protocol_rejects_outcome_search_and_relaxed_tolerances(tmp_path, key, value):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({**config(), key: value}))
    with pytest.raises(ValueError):
        runner.load_config(p)


@pytest.mark.parametrize(
    "change",
    [
        {"study": "experiment-a5-spatial-restoration-v1-h100"},
        {"max_project_service_units": 0},
        {"max_hours": 5},
        {"reserved_gpu_count": 4},
        {"a5_resources_released_verified": False},
    ],
)
def test_a5_approval_cannot_authorize_a6(tmp_path, change):
    p = tmp_path / "approval.json"
    p.write_text(json.dumps({**authorized(), **change}))
    with pytest.raises(ValueError, match="fresh explicit A6"):
        runner.approval(p)
    p.write_text(json.dumps(authorized()))
    assert runner.approval(p)["approved"]


def test_source_partition_is_image_disjoint_complete_and_not_prompt_split():
    pairs = [
        {"base_image_id": f"train:{i}", "prompt_id": p}
        for i in range(24)
        for p in ("closed_v1", "closed_v2")
    ]
    split = partitions(pairs)
    assert len(split["fit"]) == 16 and len(split["development"]) == 8
    assert not set(split["fit"]) & set(split["development"])
    assert split == partitions(list(reversed(pairs)))
    with pytest.raises(ValueError):
        partitions([{"base_image_id": "test:PRIVATE"}] * 24)


def test_training_source_checks_hashes_and_image_separation(tmp_path):
    source = {
        "revision": runner.REVISION,
        "a5_archive_sha256": A5_ARCHIVE,
        "a5_producer": A5_PRODUCER,
        "site": "lamp_region",
        "partition": {
            "fit": [f"train:{i}" for i in range(16)],
            "development": [f"train:{i}" for i in range(16, 24)],
        },
        "excluded_original_images": [f"train:{i}" for i in range(367)],
        "engineering_image": "train:100",
    }
    p = tmp_path / "source.json"
    p.write_text(json.dumps(source))
    basis = tmp_path / "svd.pt"
    torch.save(
        {
            "vectors": torch.eye(25, 3584, dtype=torch.float64),
            "fit_images": source["partition"]["fit"],
        },
        basis,
    )
    c = {**config(), "source_sha256": sha256_file(p), "svd_sha256": sha256_file(basis)}
    assert runner.training_material(tmp_path, c)[1].shape == (25, 3584)
    source["partition"]["development"][0] = source["partition"]["fit"][0]
    p.write_text(json.dumps(source))
    c["source_sha256"] = sha256_file(p)
    with pytest.raises(ValueError, match="lineage"):
        runner.training_material(tmp_path, c)


def test_saved_component_bytes_and_meanings_are_immutable(tmp_path):
    p = tmp_path / "components.pt"
    value = {"vectors": torch.eye(3), "coefficients": torch.ones(2, 3), "indices": [0, 1, 2]}
    digest = save_numerical(p, value)
    assert save_numerical(p, value) == digest
    assert report.load_artifact(p)["indices"] == [0, 1, 2]
    with pytest.raises(ValueError, match="immutable"):
        save_numerical(p, {**value, "coefficients": torch.zeros(2, 3)})
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        report.load_artifact(p)


def fake_result(p, condition, recovered=False, valid=True):
    r = synthetic_row(p, "masked", recovered=recovered, parsed=valid)
    r["condition"] = condition
    r["generation"]["generated_token_ids"] = [1] if recovered else [0]
    r["cell_key"] = [p["base_image_id"], p["prompt_id"], condition]
    return r


def test_compact_engineering_uses_real_scope_adapter_and_native_bf16_hooks(monkeypatch, tmp_path):
    import vlm_jspace.restoration_scope_run as scope

    clean_input, masked_input = prepared(), prepared()
    pair = {"clean_prepared": clean_input, "corrupt_prepared": masked_input}
    clean = torch.arange(24).reshape(8, 3).to(torch.bfloat16)
    masked = torch.zeros_like(clean)
    reference = {"generation": {"generated_token_ids": [1]}, "scores": {}}

    def spatial(*args):
        store = CellStore(tmp_path / "engineering")
        for prompt in config()["prompts"]:
            store.put(["qa", prompt, "masked"], {**reference, "status": "completed"})
        return {"passed": True, "measured_cells": 64, "peak_vram_bytes": 0}

    monkeypatch.setattr(runner, "spatial_engineering", spatial)
    monkeypatch.setattr(runner, "_pair", lambda *a: pair)
    monkeypatch.setattr(runner, "pair_mapping", lambda *a: selected_pair()["mapping"])
    monkeypatch.setattr(runner, "answer_candidates", lambda *a: {})

    def prefill(runtime, value, *, layers=(), **kwargs):
        return torch.zeros(5), {i: clean if value is clean_input else masked for i in layers}, {}

    monkeypatch.setattr(runner, "prefill", prefill)
    calls = []

    def assess(runtime, pair, prompt, candidates, logits, site, states, *, zero):
        assert zero is False
        calls.append(states)

        def trace(length):
            blocks = nn.ModuleList([nn.Identity()])
            with restoration_hooks(blocks, [site], clean_states=states) as t:
                actual = blocks[0](torch.zeros(1, length, 3, dtype=torch.bfloat16))
                expected = torch.zeros_like(actual)
                if states is not None:
                    expected[0, list(site.positions)] = states[0][list(site.positions)]
                assert torch.equal(actual, expected)
            return _trace_summary(t)

        return {
            **reference,
            "prefill_trace": trace(8),
            "generation": {**reference["generation"], "trace": trace(11)},
            "peak_vram_bytes": 0,
        }

    monkeypatch.setattr(scope, "_assess", assess)
    budget = ExecutionBudget(tmp_path, config(), datetime.now(UTC) + timedelta(hours=1))
    qa = runner.engineering(
        None, tmp_path, SimpleNamespace(labels=["lamp broken"]), config(), tmp_path, budget
    )
    assert qa["passed"] and qa["measured_cells"] == 70
    assert len(qa["compact_identity"]) == 4 and len(calls) == 6
    assert sum(value is None for value in calls) == 2
    assert len(CellStore(tmp_path / "compact-engineering").rows()) == 6


def test_actual_hooked_compact_search_retains_blocked_jspace_and_resumes(monkeypatch, tmp_path):
    p = selected_pair()
    p["mapping"]["positions"]["lamp_region"] = [1, 2]
    pair = {"image_sha256": p["image_sha256"], "corrupt_prepared": prepared()}
    monkeypatch.setattr(runner, "_pair", lambda *a: pair)
    monkeypatch.setattr(runner, "pair_mapping", lambda *a: p["mapping"])
    monkeypatch.setattr(runner, "answer_candidates", lambda *a: {})

    def capture(runtime, pair, layers, directory, key, budget):
        directory.mkdir(exist_ok=True)
        clean = torch.arange(24).reshape(8, 3).to(torch.bfloat16)
        torch.save(
            {"clean": {0: clean}, "corrupted": {0: torch.zeros_like(clean)}},
            directory / (stable_hash(key) + ".pt"),
        )
        return torch.zeros(1), {0: clean}

    monkeypatch.setattr(runner, "capture_pair", capture)
    monkeypatch.setattr(
        runner,
        "measure_baseline",
        lambda runtime, pair, p, c, logits, condition: fake_result(
            p, condition, recovered=condition == "clean"
        ),
    )
    calls = []

    def measure(runtime, pair, p, c, logits, site, states, baseline, stage):
        calls.append(states[0].clone())
        result = fake_result(
            p, "temporary", recovered=bool(states[0][list(site.positions)].count_nonzero())
        )
        result["site"] = asdict(site)

        def trace(length):
            blocks = nn.ModuleList([nn.Identity()])
            original = torch.zeros(1, length, 3, dtype=torch.bfloat16)
            with restoration_hooks(blocks, [site], clean_states=states) as t:
                actual = blocks[0](original)
                outside = sorted(set(range(length)) - set(site.positions))
                assert torch.equal(actual[:, outside], original[:, outside])
            return _trace_summary(t)

        result["prefill_trace"] = trace(8)
        result["generation"]["trace"] = trace(11)
        for value in result["scores"].values():
            value["trace"] = trace(13)
        return result

    monkeypatch.setattr(runner, "measure_pair", measure)
    budget = ExecutionBudget(tmp_path, config(), datetime.now(UTC) + timedelta(hours=4))
    args = (
        None,
        tmp_path,
        {p["base_image_id"]: None},
        {"pairs": [p]},
        torch.eye(3, dtype=torch.float64),
        {"ordinary": torch.eye(3)},
        tmp_path,
        budget,
        config(),
    )
    runner.search(*args)
    rows = CellStore(tmp_path / "cells").rows()
    assert len(rows) == 29 and sum(r["status"] == "unavailable" for r in rows) == 8
    assert all("jspace" in r["method"] for r in rows if r["status"] == "unavailable")
    assert len(list((tmp_path / "components").glob("*.pt"))) == 16
    previous = len(calls)
    runner.search(*args)
    assert len(calls) == previous
    assert all(
        torch.equal(s[[0, 3, 4, 5, 6, 7]], torch.zeros(6, 3, dtype=torch.bfloat16)) for s in calls
    )


def test_photo_weighting_paired_outcomes_missing_arms_and_invalid_json():
    pairs = [
        selected_pair("train:a"),
        selected_pair("train:a", "closed_v2"),
        selected_pair("train:b"),
    ]
    cohort = {"pairs": pairs, "original_images": 2}
    rows = [fake_result(p, "C:0:svd_k1", recovered=i == 0) for i, p in enumerate(pairs)]
    rows += [fake_result(p, "C:0:native", recovered=True) for p in pairs]
    target = next(r for r in report.aggregate(rows, cohort) if r["method"] == "svd" and r["k"] == 1)
    assert target["recovery"]["mean"] == 0.25
    paired = next(
        r for r in report.paired_outcomes(rows, cohort) if r["method"] == "svd" and r["k"] == 1
    )
    assert paired["recovery_difference_vs_native"]["mean"] == -0.75
    rows[0] = fake_result(pairs[0], "C:0:svd_k1", recovered=True, valid=False)
    target = next(r for r in report.aggregate(rows, cohort) if r["method"] == "svd" and r["k"] == 1)
    assert (
        target["invalid_json"] == 1
        and target["recovery"]["mean"] == 0
        and target["unannotated_added"]["mean"] is None
    )
    rows[0] = {
        "cell_key": rows[0]["cell_key"],
        "base_image_id": "train:a",
        "condition": "C:0:svd_k1",
        "status": "unavailable",
        "reason": "fixture",
    }
    target = next(r for r in report.aggregate(rows, cohort) if r["method"] == "svd" and r["k"] == 1)
    assert target["unavailable_pairs"] == 1 and target["recovery"]["mean"] is None
    assert (
        next(
            r for r in report.paired_outcomes(rows, cohort) if r["method"] == "svd" and r["k"] == 1
        )["observed_pairs"]
        == 2
    )


def test_report_has_six_measurement_figures_without_private_rows(monkeypatch, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    p = selected_pair("train:PRIVATE")
    rows = [
        fake_result(p, "C:0:" + runner.name(m, k), recovered=m == "native")
        for m, k in runner.conditions()
    ]
    rows += [fake_result(p, "corrupted")]
    (run / "protocol.json").write_text(
        json.dumps({"config": {"study": runner.STUDY}, "code": {"git_commit": "fixture"}})
    )
    (run / "dictionaries.json").write_text(json.dumps({"jspace_status": {"status": "blocked"}}))
    monkeypatch.setattr(
        report,
        "audit_records",
        lambda *a: (
            {"synthetic_fixture": True},
            rows,
            {"pairs": [p], "original_images": 1},
            {"profiles": {"full_delta": [1.0, 2.0], "svd": [0.5, 1.0]}, "support_stability": []},
        ),
    )
    result = report.build_report(run, tmp_path, tmp_path / "report")
    assert not result["run_completed"] and not result["part_b_executed"]
    assert len(list((tmp_path / "report").glob("*.png"))) == 6
    for path in (tmp_path / "report").iterdir():
        if path.suffix in {".json", ".md", ".svg"}:
            assert "PRIVATE" not in path.read_text()


def test_fresh_approval_is_checked_before_gpu_or_private_output(monkeypatch, tmp_path):
    p = tmp_path / "approval.json"
    p.write_text(json.dumps({**authorized(), "study": "experiment-a5-spatial-restoration-v1-h100"}))
    monkeypatch.setattr(runner, "gpu_preflight", lambda *a: pytest.fail("GPU must not be reached"))
    args = argparse.Namespace(
        config=ROOT / "configs/experiment-a6-v1-h100.json",
        resource_approval=p,
        output=tmp_path / "output",
    )
    with pytest.raises(ValueError, match="fresh explicit A6"):
        runner.run(args)
    assert not args.output.exists()


@pytest.mark.parametrize("followup", [False, True])
def test_orchestration_freezes_fitting_and_confirmation_before_science(
    monkeypatch, tmp_path, followup
):
    events = []
    p = selected_pair("train:new")
    fit = [f"train:fit{i}" for i in range(16)]
    source = {
        "partition": {"fit": fit, "development": [f"train:dev{i}" for i in range(8)]},
        "excluded_original_images": [*fit, *[f"train:old{i}" for i in range(351)]],
        "engineering_image": "train:old0",
        "checkpoint": {},
    }
    fitting = [{**selected_pair(identity), "image_sha256": "photo"} for identity in fit[:4]]
    a5 = tmp_path / "a5"
    a5.mkdir()
    (a5 / "selected.json").write_text(json.dumps({"pairs": fitting}))
    source["a5_cohort_sha256"] = sha256_file(a5 / "selected.json")
    approved = tmp_path / "approval.json"
    approved.write_text(json.dumps(authorized()))
    parent = None
    if followup:
        parent, followup_config = followup_parent(tmp_path)
        monkeypatch.setattr(runner, "load_config", lambda *a: followup_config)
        approved.write_text(
            json.dumps(
                {
                    **authorized(),
                    "study": runner.FOLLOWUP_STUDY,
                    "max_fit_seconds": 2700,
                    "remaining_fit_seconds": 1300,
                    "a6_resources_released_verified": True,
                }
            )
        )
    ann = [
        SimpleNamespace(identity=i, eligible=True, labels=["lamp broken"])
        for i in [source["engineering_image"], *fit, p["base_image_id"]]
    ]
    monkeypatch.setattr(
        runner, "training_material", lambda *a: (source, torch.eye(25, 3584, dtype=torch.float64))
    )
    monkeypatch.setattr(
        runner,
        "collect_code_provenance",
        lambda *a: replace(collect_code_provenance(ROOT), git_dirty=False),
    )
    monkeypatch.setattr(runner, "gpu_preflight", lambda *a: {"synthetic_fixture": True})
    monkeypatch.setattr(runner, "checkpoint_preflight", lambda: {})
    monkeypatch.setattr(
        runner,
        "load_cardd_split",
        lambda *a: SimpleNamespace(
            annotation_sha256=config()["train_annotation_sha256"], images=ann
        ),
    )
    monkeypatch.setattr(
        runner,
        "ExperimentRuntime",
        lambda *a: SimpleNamespace(
            dtype=torch.bfloat16,
            architecture=SimpleNamespace(decoder_blocks=[None] * 28),
            processor=None,
        ),
    )
    monkeypatch.setattr(
        runner,
        "processor_contract",
        lambda *a: {"implementation_sha256": config()["processor_source_sha256"]},
    )
    monkeypatch.setattr(runner, "verify_vision_order", lambda: {"fixture": True})

    def gate(*a):
        events.append("gate")
        return {"passed": True, "measured_cells": 70, "seconds_per_cell": 0.01}

    monkeypatch.setattr(runner, "engineering", gate)

    def dictionaries(*a):
        events.append("fit")
        if followup:
            assert a[4]["fit_cap_seconds"] == 1300
            assert followup_config["fit_cap_seconds"] == 2700
            assert (a[2] / "selected.json").exists()
            return {"ordinary": torch.eye(3), "jspace": torch.eye(3)}, {"status": "fitted"}
        return {"ordinary": torch.eye(3)}, {"status": "blocked"}

    monkeypatch.setattr(runner, "build_dictionaries", dictionaries)
    monkeypatch.setattr(
        runner, "_pair", lambda *a: {"image_sha256": "photo", "clean_prepared": prepared()}
    )
    monkeypatch.setattr(runner, "prepared_input_hash", lambda *a: "clean")

    def capture(runtime, pair, layers, directory, key, budget):
        directory.mkdir()
        torch.save(
            {"corrupted": {0: torch.zeros(8, 3, dtype=torch.bfloat16)}},
            directory / (stable_hash(key) + ".pt"),
        )
        return None, {0: torch.ones(8, 3, dtype=torch.bfloat16)}

    monkeypatch.setattr(runner, "capture_pair", capture)
    monkeypatch.setattr(runner, "pair_mapping", lambda *a: p["mapping"])
    monkeypatch.setattr(runner, "component_payloads", lambda *a: {})

    def recruit(*a):
        assert not followup
        events.append("recruit")
        return [p]

    monkeypatch.setattr(runner, "recruit", recruit)

    def search(*args):
        assert (args[6] / "selected.json").exists() and (args[6] / "fit-contexts.json").exists()
        events.append("science")

    monkeypatch.setattr(runner, "search", search)
    args = argparse.Namespace(
        config=ROOT / "configs/experiment-a6-v1-h100.json",
        resource_approval=approved,
        output=tmp_path / "run",
        training_artifacts=tmp_path / "training",
        a5_run=a5,
        dataset_root=tmp_path / "data",
        reservation_ends_at=(datetime.now(UTC) + timedelta(hours=3, minutes=55)).isoformat(),
        a6_parent=parent,
    )
    runner.run(args)
    assert events == (
        ["gate", "fit", "science"] if followup else ["gate", "fit", "recruit", "science"]
    )
    assert (args.output / "completed.json").exists()


def test_full_dictionary_build_keeps_fit_metadata_and_matrix_sidecar_separate(
    monkeypatch, tmp_path
):
    class Tokens(list):
        all_special_ids = []

    head = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    runtime = SimpleNamespace(
        model=SimpleNamespace(get_output_embeddings=lambda: SimpleNamespace(weight=head)),
        processor=SimpleNamespace(tokenizer=Tokens([0, 1, 2])),
        architecture=SimpleNamespace(final_norm=SimpleNamespace(weight=torch.ones(2))),
        device=torch.device("cpu"),
    )
    transport = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    fit = {"status": "fitted", "complete": True}
    calls = []

    def fitted(*args, **kwargs):
        calls.append(True)
        return transport, fit

    monkeypatch.setattr(runner, "fit_transport", fitted)
    followup = runner.load_config(ROOT / "configs/experiment-a6-jspace-v1-h100.json")
    budget = SimpleNamespace(check=lambda: None, remaining=lambda: 10000)
    dictionaries, metadata = runner.build_dictionaries(runtime, [], tmp_path, budget, followup)
    assert metadata == fit and set(dictionaries) == {"ordinary", "jspace"}
    assert json.loads((tmp_path / "transport-fit.json").read_text()) == fit
    assert torch.equal(report.load_artifact(tmp_path / "transport.pt")["matrix"], transport)
    assert (tmp_path / "dictionary-audit.pt").exists()
    restored, replay_metadata = runner.build_dictionaries(runtime, [], tmp_path, budget, followup)
    assert len(calls) == 1 and replay_metadata == fit
    assert all(torch.equal(restored[key], value) for key, value in dictionaries.items())
