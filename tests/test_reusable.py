"""A7 CPU safeguards and a 192-cell synthetic protocol replay; no model or licensed data."""

import copy
import inspect
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from test_restoration_sites import prepared
from torch import nn

import vlm_jspace.reusable_report as report
import vlm_jspace.reusable_run as runner
from vlm_jspace.artifacts import sha256_file
from vlm_jspace.checkpoints import PINNED_QWEN_7B
from vlm_jspace.compact_diagnostic import grouped_mean
from vlm_jspace.compact_report import load_artifact, replay_bf16
from vlm_jspace.followup_sparse import tensor_material_sha256
from vlm_jspace.models.restoration import RestorationSite, RestorationTrace, restoration_hooks
from vlm_jspace.restoration_sites import _trace_summary
from vlm_jspace.restoration_sites_run import CellStore
from vlm_jspace.reusable import (
    FROZEN,
    application,
    controls,
    forecast,
    load_config,
    load_prototype,
    select_cohort,
    validate_prototype,
    verify_traces,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prototype():
    vector = torch.randn(3584, generator=torch.Generator().manual_seed(17)).double()
    return {
        "direction": vector,
        "direction_sha256": tensor_material_sha256(vector),
        "training_images": [f"train:fit{i}" for i in range(16)],
        "model_id": PINNED_QWEN_7B.model_id,
        "model_revision": PINNED_QWEN_7B.model_revision,
        "processor_revision": PINNED_QWEN_7B.processor_revision,
        "source_layer": 0,
        "training_norm_per_token": 3.0,
        "k": 25,
        "spatial_policy": "all_image_no_annotation_at_inference",
        "direction_source": "training_only_mean_delta_projected_svd",
        "deployment_validated": False,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("layer", 19),
        ("prototype_k", 10),
        ("site", "lamp_region"),
        ("control_seeds", [4, 5, 6]),
        ("test_split_used", True),
        ("norm_relative_tolerance", 0.01),
        ("parity_atol", 1e-4),
        ("positive_photographs", 10),
        ("negative_photographs", 0),
        ("training_norm_per_token", 1.0),
        ("scientific_cells", 200),
        ("revision", "other"),
        ("seed", True),
    ],
)
def test_frozen_design_cannot_silently_change(tmp_path, field, value):
    assert load_config(ROOT / "configs/experiment-a7-v1-h100.json") == FROZEN
    p = tmp_path / "config.json"
    p.write_text(json.dumps({**FROZEN, field: value}))
    with pytest.raises(ValueError, match="frozen"):
        load_config(p)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_revision", "other"),
        ("source_layer", 1),
        ("k", 10),
        ("training_norm_per_token", 0),
        ("training_norm_per_token", float("nan")),
        ("direction_sha256", "other"),
        ("training_images", ["test:1"] * 16),
    ],
)
def test_prototype_misuse_rejected(prototype, field, value):
    validate_prototype(prototype)
    with pytest.raises(ValueError):
        validate_prototype({**prototype, field: value})


def test_corrupted_prototype_file_rejected_before_loading(tmp_path):
    p = tmp_path / "prototype.pt"
    p.write_bytes(b"not the frozen training artifact")
    with pytest.raises(ValueError, match="changed"):
        load_prototype(p)


def test_rank_one_source_controls_and_no_donor_interface(prototype):
    p = prepared()
    base = torch.zeros(8, 3584, dtype=torch.bfloat16)
    source, app = application(base, p, prototype=prototype, evaluation_image="train:new")
    assert app["intended_broadcast_rank"] == 1 and app["actual_bf16_rank"] == 1
    assert app["norm_match_valid"] and app["norm_relative_error"] <= 0.001
    assert torch.equal(source[[0, 5, 6, 7]], base[[0, 5, 6, 7]])
    state = torch.random.get_rng_state().clone()
    first = controls()
    assert torch.equal(state, torch.random.get_rng_state())
    for key, v in first.items():
        assert torch.equal(v, controls()[key])
        _, matched = application(
            base,
            p,
            prototype=prototype,
            evaluation_image="train:new",
            control_direction=v,
            norm_target=app["applied_bf16_edit_norm"],
        )
        assert matched["norm_match_valid"]
    assert not {"labels", "clean", "donor", "annotations"} & set(
        inspect.signature(application).parameters
    )
    with pytest.raises(TypeError):
        application(
            base, p, prototype=prototype, evaluation_image="train:new", labels=["lamp broken"]
        )
    with pytest.raises(ValueError, match="disjoint"):
        application(base, p, prototype=prototype, evaluation_image="train:fit1")
    with pytest.raises(ValueError, match="magnitude"):
        application(base, p, prototype=prototype, evaluation_image="train:new", norm_target=1)


def test_scopes_zero_identity_and_generated_positions(prototype):
    p = prepared()
    base = torch.zeros(8, 3584, dtype=torch.bfloat16)
    source, _ = application(base, p, prototype=prototype, evaluation_image="train:new")
    blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
    site = RestorationSite.from_prepared(p, 0, "image")
    for length in [8, 9, 14]:
        hidden = torch.zeros(1, length, 3584, dtype=torch.bfloat16)
        with restoration_hooks(blocks, [site], clean_states={0: source}) as trace:
            actual = blocks[0](hidden)
        assert torch.equal(actual[:, list(site.positions)], source[list(site.positions)][None])
        assert torch.equal(actual[:, 8:], hidden[:, 8:])
        assert trace.max_unselected_error == trace.max_state_error == 0
        assert trace.calls[0]["generated_positions_checked"] == length - 8
        with restoration_hooks(blocks, [site], zero=True):
            assert torch.equal(blocks[0](hidden), hidden)
    assert all(not block._forward_hooks for block in blocks)
    bad = replace(
        p, model_inputs={**p.model_inputs, "input_ids": p.model_inputs["input_ids"][:, :7]}
    )
    with pytest.raises(ValueError):
        application(base, bad, prototype=prototype, evaluation_image="train:new")


def test_native_bf16_rounding_is_saved_without_claiming_realized_rank_one(prototype):
    base = torch.randn(8, 3584, generator=torch.Generator().manual_seed(71)).bfloat16()
    source, metadata = application(
        base, prepared(), prototype=prototype, evaluation_image="train:new"
    )
    assert metadata["intended_broadcast_rank"] == 1
    assert metadata["actual_bf16_rank"] > 1
    assert metadata["norm_match_valid"]
    for direction in controls().values():
        control, matched = application(
            base,
            prepared(),
            prototype=prototype,
            evaluation_image="train:new",
            control_direction=direction,
            norm_target=metadata["applied_bf16_edit_norm"],
        )
        assert matched["norm_match_valid"] and matched["norm_relative_error"] <= 0.001
        assert torch.equal(control[[0, 5, 6, 7]], base[[0, 5, 6, 7]])
    assert torch.equal(source[[0, 5, 6, 7]], base[[0, 5, 6, 7]])


def test_training_only_cohort_strata_and_additional_exclusions():
    items = [
        SimpleNamespace(
            identity=f"train:{i}",
            split="train",
            eligible=True,
            labels=["lamp broken"] if i < 20 else ["dent"],
        )
        for i in range(40)
    ]
    excluded = {"train:0", "train:1", "train:21"}
    chosen = select_cohort(items, excluded)
    assert len(chosen) == 16 and not {a.identity for a in chosen} & excluded
    assert sum("lamp broken" in a.labels for a in chosen) == 8
    assert [a.identity for a in chosen] == [
        a.identity for a in select_cohort(list(reversed(items)), excluded)
    ]
    with pytest.raises(ValueError, match="insufficient"):
        select_cohort(items, {a.identity for a in items[:18]})
    with pytest.raises(ValueError, match="training"):
        select_cohort([SimpleNamespace(split="test")], set())


def test_approval_binds_source_inputs_exposure_review_and_zero_fit(tmp_path):
    config = ROOT / "configs/experiment-a7-v1-h100.json"
    (tmp_path / "manifest.json").write_text("{}")
    p = tmp_path / "approval.json"
    good = {
        "study": runner.STUDY,
        "approved": True,
        "reserved_gpu_count": 1,
        "visible_gpu_count": 1,
        "execution_queues": 1,
        "max_model_fit_seconds": 0,
        "a6_resources_released_verified": True,
        "additional_exposure_reviewed": True,
        "final_test_untouched": True,
        "producer_commit": "a" * 40,
        "prepared_manifest_sha256": sha256_file(tmp_path / "manifest.json"),
        "config_sha256": sha256_file(config),
        "max_hours": 1,
        "max_project_service_units": 4,
        "scientific_reviewer": "Synthetic reviewer",
    }
    p.write_text(json.dumps(good))
    assert runner.approval(p, tmp_path, config, "a" * 40)["approved"]
    for change in [
        {"approved": False},
        {"additional_exposure_reviewed": False},
        {"producer_commit": "b" * 40},
        {"max_model_fit_seconds": 1},
        {"max_hours": 5},
        {"prepared_manifest_sha256": "wrong"},
    ]:
        p.write_text(json.dumps({**good, **change}))
        with pytest.raises(ValueError, match="authorization"):
            runner.approval(p, tmp_path, config, "a" * 40)


def test_failed_cells_and_resume_do_not_repeat_outcomes(tmp_path):
    store = CellStore(tmp_path)
    budget = SimpleNamespace(check=lambda: None)
    key = ["train:one", "closed_v1", "prototype"]

    def fail():
        raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError, match="synthetic"):
        runner.persist(store, key, budget, {}, fail)
    assert store.get(key)["status"] == "failed"
    with pytest.raises(RuntimeError, match="immutable"):
        runner.persist(store, key, budget, {}, lambda: {})


@pytest.fixture
def synthetic_assessment(monkeypatch):
    calls = []
    runtime = SimpleNamespace(
        prepare=lambda *_: prepared(),
        architecture=SimpleNamespace(
            decoder_blocks=nn.ModuleList([nn.Identity() for _ in range(28)])
        ),
    )

    def prefill(runtime, p, *, layers=(), **kwargs):
        return (
            torch.zeros(16),
            {layer: torch.zeros(8, 3584, dtype=torch.bfloat16) for layer in layers},
            {},
        )

    def assess(runtime, image, prompt, p, answers, reference, site, source, zero=False):
        calls.append(1)

        def trace(length):
            if site is None:
                return _trace_summary(RestorationTrace())
            with restoration_hooks(
                runtime.architecture.decoder_blocks,
                [site],
                clean_states={0: source} if source is not None else None,
                zero=zero,
            ) as t:
                runtime.architecture.decoder_blocks[0](
                    torch.zeros(1, length, 3584, dtype=torch.bfloat16)
                )
            return _trace_summary(t)

        labels = ["lamp broken"] if source is not None and float(source[1, 0]) > 0 else []
        generation = {
            "predicted_labels": labels,
            "parse_success": True,
            "parse_error": None,
            "generated_text": json.dumps({"labels": labels}),
            "generated_token_ids": [1 if labels else 0],
            "trace": trace(11),
        }
        scores = {
            name: {
                "text": text,
                "log_likelihood": -len(text) * 0.1,
                "token_ids": [1] * len(text),
                "token_log_likelihoods": [-0.1] * len(text),
                "trace": trace(14),
            }
            for name, text in answers.items()
        }
        return {
            "generation": generation,
            "scores": scores,
            "prefill_trace": trace(8),
            "next_token": {"max_abs_logit_error": 0},
            "prepared_input_sha256": runner.prepared_input_hash(p),
            "margin": scores["with_lamp"]["log_likelihood"]
            - scores["without_lamp"]["log_likelihood"],
        }

    monkeypatch.setattr(runner, "prefill", prefill)
    monkeypatch.setattr(runner, "assess", assess)
    return runtime, calls


def test_full_192_cell_cpu_dry_run_replay_resume_and_aggregation(
    tmp_path, prototype, synthetic_assessment
):
    runtime, calls = synthetic_assessment
    cohort = {
        "photographs": [
            {
                "base_image_id": f"train:new{i}",
                "stratum": "positive" if i < 8 else "negative",
                "labels": ["lamp broken", "dent"] if i < 8 else ["dent"],
            }
            for i in range(16)
        ]
    }
    random = controls()
    budget = SimpleNamespace(check=lambda: None)
    image = Image.new("RGB", (56, 56))
    for entry in cohort["photographs"]:
        for prompt in runner.PROMPTS:
            runner.execute_pair(runtime, image, entry, prompt, prototype, random, tmp_path, budget)
    store = CellStore(tmp_path / "cells")
    rows = store.rows()
    assert len(rows) == len(calls) == 192
    result = report.aggregate(rows, cohort)
    assert result["status_counts"] == {"completed": 192}
    assert result["primary"]["photos"] == 8
    assert all(r["lamp_reporting"]["photos"] == 8 for r in result["table"])
    report.render(result, tmp_path)
    assert (tmp_path / "lamp-reporting.png").stat().st_size > 1000
    assert (tmp_path / "lamp-reporting.svg").stat().st_size > 1000
    # Replay rounding independently of the production source constructor.
    for r in rows:
        if r["condition"] in ("baseline", "sham"):
            continue
        key = r["cell_key"]
        from vlm_jspace.artifacts import stable_hash

        inputs = load_artifact(tmp_path / "inputs" / (stable_hash(key[:2]) + ".pt"))
        saved = load_artifact(tmp_path / "edits" / (stable_hash(key) + ".pt"))
        direction = (
            prototype["direction"] if r["condition"] == "prototype" else random[r["condition"]]
        )
        app = r["application"]
        _, checked = replay_bf16(
            inputs["baseline_state"],
            inputs["positions"],
            direction.expand(4, -1),
            saved["applied_rows"],
            app["scale"],
            app["norm_target"],
        )
        assert checked["source_sha256"] == app["source_sha256"]
        assert report.traces(r, checked["applied_bf16_edit_norm"]) > 0
    runner.execute_pair(
        runtime, image, cohort["photographs"][0], "closed_v1", prototype, random, tmp_path, budget
    )
    assert len(calls) == 192
    invalid = copy.deepcopy(rows)
    invalid[0]["generation"]["parse_success"] = False
    assert (
        sum(r["counts"].get("invalid_json", 0) for r in report.aggregate(invalid, cohort)["table"])
        == 1
    )
    missing = report.aggregate(rows[:-1], cohort)
    assert missing["status_counts"]["missing"] == 1
    assert any(r["lamp_reporting"]["mean"] is None for r in missing["table"])
    with pytest.raises(ValueError, match="duplicate"):
        report.aggregate([*rows, rows[0]], cohort)


def test_actual_trace_tampering_and_nonfinite_norm_rejected(
    prototype, synthetic_assessment, tmp_path
):
    runtime, _ = synthetic_assessment
    entry = {"base_image_id": "train:new", "labels": ["dent"], "stratum": "negative"}
    rows = runner.execute_pair(
        runtime,
        Image.new("RGB", (56, 56)),
        entry,
        "closed_v1",
        prototype,
        controls(),
        tmp_path,
        SimpleNamespace(check=lambda: None),
    )
    for field, value in [
        ("layer", 1),
        ("positions", [5]),
        ("unselected_max_state_error", 1),
        ("actual_edit_norms", [float("nan")]),
        ("actual_edit_norms", []),
        ("generated_positions_checked", 90),
    ]:
        changed = copy.deepcopy(rows[2])
        changed["generation"]["trace"]["calls"][0][field] = value
        with pytest.raises(ValueError):
            verify_traces(changed, changed["application"]["applied_bf16_edit_norm"])
        with pytest.raises(ValueError):
            report.traces(changed, changed["application"]["applied_bf16_edit_norm"])


def test_photo_aggregation_and_planning_do_not_invent_gpu_measurements():
    assert (
        grouped_mean(
            [
                {"base_image_id": "a", "x": 1},
                {"base_image_id": "a", "x": 1},
                {"base_image_id": "b", "x": 0},
            ],
            "x",
        )
        == 0.5
    )
    estimate = forecast()
    assert estimate["scientific_cells"] == 192 and estimate["engineering_cells"] == 18
    assert estimate["total_planning_seconds"] == 2812.5
    assert estimate["measured_a7_gpu_runtime"] is False
    assert report.interval([0.0] * 8)["ci95"] == [0.0, 0.0]
    for rate in [0, -1, float("nan")]:
        with pytest.raises(ValueError):
            forecast(rate)


def test_full_independent_artifact_audit_and_tamper_detection(
    tmp_path, prototype, synthetic_assessment, monkeypatch
):
    """Exercise the real audit; only model/processor/git boundaries are synthetic."""
    from vlm_jspace.artifacts import stable_hash
    from vlm_jspace.compact_data import save_numerical

    transformers = pytest.importorskip("transformers")
    runtime, _ = synthetic_assessment
    directory = tmp_path / "run"
    prep = directory / "prepared"
    prep.mkdir(parents=True)
    old = sorted([*prototype["training_images"], *(f"train:old{i}" for i in range(363))])
    monkeypatch.setitem(FROZEN, "exposure_content_sha256", stable_hash(old))
    (prep / "config.json").write_text(json.dumps(FROZEN))
    (prep / "prototype.pt").write_bytes(b"synthetic pinned-loader boundary")
    monkeypatch.setattr(runner, "load_prototype", lambda _: prototype)
    save_numerical(prep / "controls.pt", controls())
    checkpoint = {"revision": PINNED_QWEN_7B.model_revision, "synthetic": True}
    cohort = {"selected_before_inference": True, "photographs": []}
    annotations = []
    for i in range(16):
        path = tmp_path / f"photo{i}.png"
        Image.new("RGB", (56, 56), (i, 0, 0)).save(path)
        labels = ["lamp broken", "dent"] if i < 8 else ["dent"]
        cohort["photographs"].append(
            {
                "base_image_id": f"train:new{i}",
                "labels": labels,
                "stratum": "positive" if i < 8 else "negative",
                "image_sha256": sha256_file(path),
            }
        )
        annotations.append(
            SimpleNamespace(
                identity=f"train:new{i}",
                relative_path=Path(path.name),
                labels=labels,
                split="train",
                eligible=True,
            )
        )
    order = {a.identity: i for i, a in enumerate(select_cohort(annotations, set(old)))}
    cohort["photographs"].sort(key=lambda r: order[r["base_image_id"]])
    (prep / "cohort.json").write_text(json.dumps(cohort))
    (prep / "lineage.json").write_text(
        json.dumps(
            {
                "checkpoint": checkpoint,
                "train_annotation_sha256": FROZEN["train_annotation_sha256"],
                "excluded_original_images": old,
            }
        )
    )
    (prep / "exposure.json").write_text(json.dumps({"excluded_original_images": old}))
    (prep / "additional-exposure.json").write_text(json.dumps({"excluded_original_images": []}))
    manifest = {
        "study": runner.STUDY,
        "config_sha256": sha256_file(prep / "config.json"),
        "files": {p.name: sha256_file(p) for p in prep.iterdir()},
    }
    (prep / "manifest.json").write_text(json.dumps(manifest))
    (directory / "checkpoint.json").write_text(json.dumps(checkpoint))
    module = b"synthetic source inventory boundary"
    import hashlib

    protocol = {
        "prepared_manifest_sha256": sha256_file(prep / "manifest.json"),
        "config": FROZEN,
        "prompts": runner.PROMPTS,
        "decoding": runner.DECODING,
        "code": {
            "git_commit": "synthetic",
            "git_dirty": False,
            "dependency_lock_hash": hashlib.sha256(b"lock").hexdigest(),
        },
        "source_modules": {"reusable.py": hashlib.sha256(module).hexdigest()},
    }
    (directory / "protocol.json").write_text(json.dumps(protocol))

    def git(args):
        if "ls-tree" in args:
            return b"src/vlm_jspace/reusable.py\n"
        return b"lock" if args[-1].endswith(":uv.lock") else module

    monkeypatch.setattr(report.subprocess, "check_output", git)
    monkeypatch.setattr(
        report,
        "load_cardd_split",
        lambda *_: SimpleNamespace(
            annotation_sha256=FROZEN["train_annotation_sha256"], images=annotations
        ),
    )
    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(
            decode=lambda ids, **_: json.dumps({"labels": ["lamp broken"] if ids[0] else []}),
            encode=lambda text, **_: [1] * len(text),
        )
    )
    monkeypatch.setattr(report, "load_qwen_processor", lambda _: processor)
    monkeypatch.setattr(report, "prepare_qwen_input", lambda *a, **kw: prepared())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: None)
    budget = SimpleNamespace(check=lambda: None)
    for entry in cohort["photographs"]:
        for prompt in runner.PROMPTS:
            runner.execute_pair(
                runtime,
                Image.new("RGB", (56, 56)),
                entry,
                prompt,
                prototype,
                controls(),
                directory,
                budget,
            )
    for prompt in runner.PROMPTS:
        runner.execute_pair(
            runtime,
            Image.new("RGB", (56, 56)),
            {"base_image_id": "train:qa", "labels": ["dent"], "stratum": "engineering"},
            prompt,
            prototype,
            controls(),
            directory / "engineering",
            budget,
            engineering=True,
        )
    (directory / "engineering.json").write_text(json.dumps({"passed": True, "measured_cells": 18}))
    result = report.audit(directory, tmp_path)
    assert result["independent_replay_passed"] and result["edits_reconstructed"] == 128
    assert result["protected_hook_calls_checked"] > 0
    cell = next((directory / "cells").glob("*.json"))
    original = cell.read_text()
    changed = json.loads(original)
    changed["true_labels"] = ["scratch"]
    cell.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="input/scope"):
        report.audit(directory, tmp_path)
    cell.write_text(original)
    input_file = next((directory / "inputs").glob("*.pt"))
    input_file.rename(input_file.with_suffix(".hidden"))
    with pytest.raises(ValueError, match="lacks saved"):
        report.audit(directory, tmp_path)
    input_file.with_suffix(".hidden").rename(input_file)
    path = next((directory / "edits").glob("*.pt"))
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="changed"):
        report.audit(directory, tmp_path)


def test_unattainable_matches_are_preserved_without_assessment(
    tmp_path, prototype, synthetic_assessment, monkeypatch
):
    runtime, calls = synthetic_assessment
    original = runner.application

    def impossible(*args, **kwargs):
        source, metadata = original(*args, **kwargs)
        return source, {**metadata, "norm_match_valid": False}

    monkeypatch.setattr(runner, "application", impossible)
    rows = runner.execute_pair(
        runtime,
        Image.new("RGB", (56, 56)),
        {"base_image_id": "train:new", "stratum": "negative", "labels": ["dent"]},
        "closed_v1",
        prototype,
        controls(),
        tmp_path,
        SimpleNamespace(check=lambda: None),
    )
    assert [r["status"] for r in rows] == ["completed"] * 2 + ["unavailable"] * 4
    assert len(calls) == 2
    assert len(list((tmp_path / "edits").glob("*.pt"))) == 4


def test_nonfinite_scoring_is_a_failure_before_persistence(monkeypatch):
    monkeypatch.setattr(runner, "prefill", lambda *a, **kw: (torch.zeros(2), {}, {}))
    monkeypatch.setattr(runner, "generate", lambda *a, **kw: {})
    monkeypatch.setattr(
        runner,
        "score_answers",
        lambda *a, **kw: {
            "annotated": {"log_likelihood": float("nan"), "token_log_likelihoods": [float("nan")]}
        },
    )
    with pytest.raises(ValueError, match="nonfinite"):
        runner.assess(
            None, Image.new("RGB", (1, 1)), "closed_v1", prepared(), {}, torch.zeros(2), None, None
        )
