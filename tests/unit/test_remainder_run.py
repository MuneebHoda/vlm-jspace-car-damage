"""Synthetic-only construction, replay gates and immutable workload checks."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from vlm_jspace.artifacts import sha256_file, stable_hash
from vlm_jspace.compact_data import save_numerical
from vlm_jspace.models.restoration import RestorationSite
from vlm_jspace.remainder_run import (
    _parent_files,
    construct_edits,
    execute_pair,
    protect_parents,
    remote_only,
    validate_preparation,
    verify_approval,
)
from vlm_jspace.remainder_study import FROZEN, NEW_CONDITIONS, load_config, planned_assessments
from vlm_jspace.restoration_early_run import freeze
from vlm_jspace.restoration_sites_run import CellStore


def test_frozen_workload_and_no_fit_or_test_access(tmp_path):
    assert planned_assessments() == 3232
    config = tmp_path / "config.json"
    config.write_text(json.dumps(FROZEN))
    assert load_config(config) == FROZEN
    for field, value in [("k", 10), ("test_split_used", True), ("new_dictionary_fitting", True)]:
        config.write_text(json.dumps({**FROZEN, field: value}))
        with pytest.raises(ValueError, match="frozen"):
            load_config(config)


def test_remainder_uses_natural_component_and_protects_other_rows():
    base = torch.zeros((4, 3), dtype=torch.bfloat16)
    native = torch.tensor([[3, 4, 0], [0, 0, 0], [6, 0, 8], [0, 0, 0]], dtype=torch.bfloat16)
    component = torch.tensor([[3, 0, 0], [6, 0, 0]], dtype=torch.float64)
    edits = construct_edits(base, native, [0, 2], component, 2.0)
    assert set(edits) == set(NEW_CONDITIONS)
    assert torch.equal(edits["natural_j"][0][[0, 2]].double(), component)
    assert torch.equal(
        edits["natural_remainder"][0][[0, 2]].double(),
        torch.tensor([[0, 4, 0], [0, 0, 8]], dtype=torch.float64),
    )
    for source, application in edits.values():
        assert torch.equal(source[[1, 3]], base[[1, 3]])
        assert application["decomposition_identity_max_abs_error"] <= 1e-12
        assert application["natural_edit_norm"] > 0
    for name in ("matched_remainder", "matched_full"):
        application = edits[name][1]
        assert application["norm_match_valid"]
        assert abs(application["applied_bf16_edit_norm"] - 2.0) / 2.0 <= 0.001


def test_one_shot_full_restoration_uses_delta_even_when_recomposition_loses_a_value():
    base = torch.tensor([[0.0], [2.0]], dtype=torch.bfloat16)
    native = torch.tensor([[2.0**-60], [4.0]], dtype=torch.bfloat16)
    component = torch.ones((1, 1), dtype=torch.float64)
    delta = native[[0]].double() - base[[0]].double()
    assert torch.equal(component + (delta - component), torch.zeros_like(delta))

    edits = construct_edits(base, native, [0], component, float(delta.norm()))

    assert torch.equal(edits["matched_full"][0][[0]], native[[0]])
    assert torch.equal(edits["matched_full"][0][[1]], base[[1]])
    assert edits["matched_full"][1]["scale"] == 1.0
    assert edits["matched_full"][1]["decomposition_identity_max_abs_error"] == float(delta.norm())


def test_zero_remainder_is_explicit_unavailable_match():
    base = torch.zeros((2, 2), dtype=torch.bfloat16)
    native = torch.ones_like(base)
    edits = construct_edits(base, native, [0, 1], native.double(), 1.0)
    application = edits["matched_remainder"][1]
    assert application["norm_match_valid"] is False
    assert application["norm_relative_error"] == 1.0
    assert application["natural_edit_norm"] == 0
    assert application["scale"] == 0
    assert edits["natural_remainder"][1]["applied_bf16_edit_norm"] == 0


def test_storage_and_execution_guards_precede_private_io(tmp_path, monkeypatch):
    for output, parent in [
        (tmp_path, tmp_path),
        (tmp_path / "new", tmp_path),
        (tmp_path, tmp_path / "old"),
    ]:
        with pytest.raises(ValueError, match="separate"):
            protect_parents(output, parent)
    protect_parents(tmp_path / "new", tmp_path / "old")
    monkeypatch.setattr("vlm_jspace.remainder_run.platform.system", lambda: "Darwin")
    with pytest.raises(RuntimeError, match="Chameleon"):
        remote_only()
    with pytest.raises(ValueError, match="--execute"):
        verify_approval(SimpleNamespace(execute=False))


def test_approval_binds_source_inputs_workload_and_budget(tmp_path, monkeypatch):
    import vlm_jspace.remainder_run as runner

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "manifest.json").write_text("{}")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(FROZEN))
    source = {"reviewed.py": "synthetic-hash"}
    monkeypatch.setattr(runner, "source_inventory", lambda: source)
    now = datetime.now(UTC)
    approval = {
        "study": FROZEN["study"],
        "approved": True,
        "gpu_count": 1,
        "max_physical_assessments": 3232,
        "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
        "producer_source_sha256": stable_hash(source),
        "config_sha256": sha256_file(config),
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "lease_starts_at": (now - timedelta(minutes=1)).isoformat(),
        "lease_ends_at": (now + timedelta(hours=2)).isoformat(),
        "max_h100_hours": 4,
        "max_service_units": 16,
        "h100_service_units_per_hour": 4,
    }
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(approval))
    args = SimpleNamespace(execute=True, resource_approval=path, config=config, prepared=prepared)
    assert verify_approval(args)[0] == approval
    for field, bad in [
        ("gpu_count", 2),
        ("producer_source_sha256", "other"),
        ("max_physical_assessments", 3233),
        ("max_service_units", 8),
        ("max_h100_hours", 1),
        ("max_h100_hours", float("nan")),
        ("new_dictionary_fitting", True),
    ]:
        path.write_text(json.dumps({**approval, field: bad}))
        with pytest.raises(ValueError):
            verify_approval(args)


@pytest.mark.parametrize("changed_helper", [True, False])
def test_parent_helper_mismatch_and_incomplete_grid_stop_preparation(
    tmp_path, monkeypatch, changed_helper
):
    import vlm_jspace.remainder_run as runner

    protocol = {
        "code": {"git_commit": FROZEN["a8_producer"], "git_dirty": False},
        "prompts": runner.PROMPTS,
        "decoding": runner.DECODING,
        "source_modules": {
            name: "same"
            for name in (
                "checkpoints.py",
                "experiments.py",
                "compact.py",
                "followup_regions.py",
                "models/hooks.py",
                "models/qwen_vl.py",
                "models/restoration.py",
                "models/spatial.py",
                "restoration_sites.py",
                "reusable_run.py",
            )
        },
    }
    freeze(tmp_path / "protocol.json", protocol)
    freeze(
        tmp_path / "pilot/completed.json",
        {"photos": 24, "logical_cells": 624, "test_split_used": False},
    )
    cohorts = {
        stage: [{"base_image_id": f"train:{stage}:{i}"} for i in range(n)]
        for stage, n in [("pilot", 24), ("evaluation", 200)]
    }
    monkeypatch.setattr(runner, "verify_a8_preparation", lambda *_: (cohorts, {}))

    def digest(path):
        if path == tmp_path / "protocol.json":
            return FROZEN["a8_protocol_sha256"]
        if path == tmp_path / "prepared/manifest.json":
            return FROZEN["a8_prepared_sha256"]
        return "changed" if changed_helper else "same"

    monkeypatch.setattr(runner, "sha256_file", digest)
    with pytest.raises(ValueError, match="helper changed" if changed_helper else "cell grid"):
        _parent_files(tmp_path, tmp_path / "materials")


def test_prepared_parent_and_source_tampering_are_rejected(tmp_path, monkeypatch):
    import vlm_jspace.remainder_run as runner

    prepared, parent, materials = (tmp_path / name for name in ("prepared", "parent", "materials"))
    for directory in (prepared, parent, materials):
        directory.mkdir()
    (parent / "cells.json").write_text("synthetic original")
    (materials / "dictionary.bin").write_bytes(b"synthetic")
    parents = {
        "a8": {"cells.json": sha256_file(parent / "cells.json")},
        "materials": {"dictionary.bin": sha256_file(materials / "dictionary.bin")},
    }
    source = {"reviewed.py": "synthetic digest"}
    cohorts = {"pilot": [], "evaluation": []}
    for name, value in [
        ("config.json", FROZEN),
        ("parents.json", parents),
        ("source.json", source),
        ("cohorts.json", cohorts),
        ("storage.json", {}),
    ]:
        freeze(prepared / name, value)
    freeze(
        prepared / "manifest.json",
        {
            "study": FROZEN["study"],
            "config_sha256": sha256_file(prepared / "config.json"),
            "files": {p.name: sha256_file(p) for p in prepared.iterdir()},
            "max_physical_assessments": 3232,
            "model_inference_performed": False,
            "test_split_used": False,
            "a8_archive_sha256": FROZEN["a8_archive_sha256"],
            "producer_source_sha256": stable_hash(source),
        },
    )
    monkeypatch.setattr(runner, "source_inventory", lambda: source)
    monkeypatch.setattr(runner, "_parent_files", lambda *_: (cohorts, parents))
    config = prepared / "config.json"
    assert validate_preparation(prepared, parent, materials, config) == cohorts
    (parent / "cells.json").write_text("tampered parent")
    with pytest.raises(ValueError, match="artifact changed"):
        validate_preparation(prepared, parent, materials, config)
    (parent / "cells.json").write_text("synthetic original")
    monkeypatch.setattr(runner, "source_inventory", lambda: {"reviewed.py": "changed"})
    with pytest.raises(ValueError, match="source changed"):
        validate_preparation(prepared, parent, materials, config)


def _synthetic_pair(tmp_path, monkeypatch, *, mismatch=False, unrepresentable=False):
    import vlm_jspace.remainder_run as runner

    parent, output = tmp_path / "parent", tmp_path / "new"
    dataset = tmp_path / "synthetic"
    dataset.mkdir()
    image_path = dataset / "synthetic.png"
    Image.new("RGB", (1, 1), (255, 255, 255)).save(image_path)
    key = ["train:synthetic", "closed_v1"]
    base = torch.zeros((3, 3), dtype=torch.bfloat16)
    native = torch.tensor([[1, 2, 0], [2, 0, 1], [0, 0, 0]], dtype=torch.bfloat16)
    coefficients = torch.tensor([[1.0], [2.0]])
    if unrepresentable:
        base = torch.full((3, 3), 1024, dtype=torch.bfloat16)
        native = (base.double() + torch.tensor([[8, 8, 0], [8, 0, 8], [0, 0, 0]])).to(
            torch.bfloat16
        )
        coefficients = torch.tensor([[8.0], [8.0]])
    site = RestorationSite(0, "image", (0, 1), 3)
    mapping = {"positions": {"lamp_region": [0, 1]}}
    state_path = parent / "states" / f"{stable_hash(key)}.pt"
    save_numerical(state_path, {"clean": native, "masked": base})
    freeze(
        parent / "pairs" / f"{stable_hash(key)}.json",
        {
            "mapping": mapping,
            "mask": {},
            "site": json.loads(json.dumps(asdict(site))),
            "clean_input_sha256": "clean",
            "masked_input_sha256": "masked",
        },
    )
    save_numerical(
        parent / "components" / f"{stable_hash([*key, 'jspace_ols', 25])}.pt",
        {
            "indices": [0],
            "coefficients": coefficients,
            "base_image_id": key[0],
            "prompt_id": key[1],
            "method": "jspace_ols",
            "k": 25,
        },
    )

    def answer(token):
        return {
            "generation": {"generated_token_ids": [token]},
            "scores": {"annotated": {"log_likelihood": -1.0}},
            "next_token": {"max_abs_logit_error": 0.0},
        }

    store = CellStore(parent / "cells")
    for name, token in [("clean", 1), ("masked", 2), ("native", 3)]:
        store.put([*key, name], {**answer(token), "status": "completed"})
    store.put(
        [*key, "svd_k25"],
        {"application": {"norm_target": 0.1 if unrepresentable else 1.0}, "status": "completed"},
    )
    monkeypatch.setattr(
        runner, "annotation_masks", lambda *_: (Image.new("L", (1, 1), 255), None, {})
    )
    monkeypatch.setattr(runner, "aligned_rope", lambda *_: None)
    monkeypatch.setattr(runner, "map_regions", lambda *_, **__: mapping)
    monkeypatch.setattr(runner, "region_site", lambda *_: site)
    monkeypatch.setattr(runner, "prepared_input_hash", lambda p: p.kind)
    monkeypatch.setattr(
        runner,
        "prefill",
        lambda _, p, **__: (torch.zeros(3), {0: native if p.kind == "clean" else base}, None),
    )
    monkeypatch.setattr(runner, "verify_traces", lambda *_: None)
    observed = []

    def assess_fake(runtime, image, prompt, prepared, answers, reference, site, source, zero):
        if prepared.kind == "clean":
            token = 999 if mismatch else 1
        elif source is not None and torch.equal(source, native):
            token = 3  # A native recovery failure must remain a valid matched reference.
        elif source is None:
            token = 2
        else:
            assert torch.equal(source[2], base[2])
            token = 4
        observed.append(token)
        return answer(token)

    monkeypatch.setattr(runner, "assess", assess_fake)
    runtime = SimpleNamespace(
        processor=None,
        prepare=lambda image, _: SimpleNamespace(
            kind="clean" if image.getpixel((0, 0))[0] == 255 else "masked"
        ),
    )
    entry = {
        "base_image_id": key[0],
        "image_sha256": sha256_file(image_path),
        "labels": ["lamp broken"],
        "focal_class": "lamp broken",
    }
    return (
        runtime,
        SimpleNamespace(relative_path=Path("synthetic.png"), labels=("lamp broken",)),
        entry,
        key[1],
        dataset,
        parent,
        output,
        torch.tensor([[1.0, 0.0, 0.0]]),
        SimpleNamespace(check=lambda: None),
    ), observed


def test_fake_runtime_runs_four_arms_and_keeps_native_failures(tmp_path, monkeypatch):
    args, observed = _synthetic_pair(tmp_path, monkeypatch)
    execute_pair(*args, pilot=True)
    rows = CellStore(args[6] / "cells").rows()
    assert len(rows) == 9 and len(observed) == 9
    assert {row["condition"] for row in rows if row["condition"] in NEW_CONDITIONS} == set(
        NEW_CONDITIONS
    )
    assert next(row for row in rows if row["condition"] == "native")["generation"][
        "generated_token_ids"
    ] == [3]
    execute_pair(*args, pilot=True)
    assert len(observed) == 9  # Immutable completed cells are resumed without inference.


def test_reference_mismatch_stops_before_new_inference_and_stays_failed(tmp_path, monkeypatch):
    args, observed = _synthetic_pair(tmp_path, monkeypatch, mismatch=True)
    with pytest.raises(ValueError, match="parity"):
        execute_pair(*args, pilot=False)
    rows = CellStore(args[6] / "cells").rows()
    assert len(rows) == 1 and rows[0]["condition"] == "clean" and rows[0]["status"] == "failed"
    assert len(observed) == 1
    with pytest.raises(RuntimeError, match="immutable"):
        execute_pair(*args, pilot=False)
    assert len(observed) == 1


def test_nonzero_unrepresentable_matches_are_unavailable_without_assessment(tmp_path, monkeypatch):
    args, observed = _synthetic_pair(tmp_path, monkeypatch, unrepresentable=True)
    execute_pair(*args, pilot=False)
    rows = CellStore(args[6] / "cells").rows()
    assert len(rows) == 7 and len(observed) == 5
    for name in ("matched_remainder", "matched_full"):
        row = next(r for r in rows if r["condition"] == name)
        assert row["status"] == "unavailable"
        assert row["physical_assessment"] is False
        assert row["application"]["natural_edit_norm"] > 0
        assert row["application"]["applied_bf16_edit_norm"] == 0
        assert row["application"]["norm_relative_error"] == 1
    execute_pair(*args, pilot=False)
    assert len(observed) == 5
