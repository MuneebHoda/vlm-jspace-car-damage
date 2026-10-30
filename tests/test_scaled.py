"""A8 solver, independent-photo statistics and frozen sampling safeguards."""

import copy
import json

import pytest
import torch

from vlm_jspace.compact import reconstruct, signed_pursuit
from vlm_jspace.scaled_solvers import orthogonal_least_squares, support_geometry
from vlm_jspace.scaled_study import (
    CLASSES,
    FROZEN,
    grouped,
    load_config,
    paired_interval,
    precision_plan,
    select_cohorts,
    wilson,
)


def test_ols_corrects_correlation_selection_on_coherent_atoms():
    dictionary = torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.19**0.5, 0.0], [0.0, 0.8, 0.6]])
    target = torch.tensor([[10.0, 1.0, 0.0], [-10.0, -1.0, 0.0]])
    omp = signed_pursuit(target, dictionary, budgets=(1, 2))
    ols = orthogonal_least_squares(target, dictionary, budgets=(1, 2))
    assert omp[2]["indices"] == [0, 2]
    assert ols[2]["indices"] == [0, 1]
    assert float((target - reconstruct(ols[2])).norm()) < 1e-10
    assert float((target - reconstruct(omp[2])).norm()) > 0.5
    assert bool(ols[2]["coefficients"].lt(0).any())
    assert ols[1]["indices"] == ols[2]["indices"][:1]
    geometry = support_geometry(ols[2], torch.eye(3))
    assert geometry["maximum_atom_coherence"] == pytest.approx(0.9)


def test_ols_step_matches_independent_exhaustive_refit():
    generator = torch.Generator().manual_seed(28)
    atoms = torch.randn(9, 5, generator=generator)
    atoms /= atoms.norm(dim=1, keepdim=True)
    target = torch.randn(4, 5, generator=generator)
    result = orthogonal_least_squares(target, atoms, budgets=(1, 2, 3))
    previous = []
    for k in (1, 2, 3):
        errors = []
        for index in range(len(atoms)):
            if index in previous:
                continue
            vectors = atoms[[*previous, index]].double()
            coeff = torch.linalg.lstsq(
                vectors.T, target.double().T, rcond=1e-6, driver="gelsd"
            ).solution.T
            errors.append((float((target.double() - coeff @ vectors).square().sum()), index))
        assert result[k]["indices"][-1] == min(errors)[1]
        previous = result[k]["indices"]


def test_ols_zero_and_dependent_dictionary_do_not_invent_rank():
    atoms = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    result = orthogonal_least_squares(torch.tensor([[2.0, 0.0]]), atoms, budgets=(1, 5))
    assert result[5]["indices"] == [0]
    assert orthogonal_least_squares(torch.zeros(2, 2), atoms, budgets=(1,))[1]["indices"] == []
    for bad in [torch.ones(3, 2), torch.full((3, 2), float("nan"))]:
        with pytest.raises(ValueError, match="unit"):
            orthogonal_least_squares(torch.ones(2, 2), bad, budgets=(1,))


def entries():
    return [
        {
            "base_image_id": f"train:{label}:{i}",
            "image_sha256": f"{label}:{i}",
            "labels": [label],
            "eligible": True,
            "valid_focal_masks": [label],
        }
        for label in CLASSES
        for i in range(110)
    ]


def test_224_photo_selection_is_disjoint_deterministic_and_outcome_free():
    data = entries()
    data[0]["image_sha256"] = data[1]["image_sha256"]
    excluded = {data[0]["base_image_id"]}
    selected = select_cohorts(data, excluded)
    assert selected == select_cohorts(list(reversed(data)), excluded)
    assert len(selected["pilot"]) == 24 and len(selected["evaluation"]) == 200
    allrows = selected["pilot"] + selected["evaluation"]
    assert len({r["image_sha256"] for r in allrows}) == 224
    assert not {r["base_image_id"] for r in allrows} & excluded
    assert data[1]["base_image_id"] not in {r["base_image_id"] for r in allrows}
    assert [
        sum(r["focal_class"] == label for r in selected["evaluation"]) for label in CLASSES
    ] == [80, 60, 60]
    for rows in selected.values():
        assert all(
            "lamp broken" not in r["labels"] for r in rows if r["focal_class"] != "lamp broken"
        )
    with pytest.raises(ValueError, match="do not shrink"):
        select_cohorts(data[:70], set())
    bad = copy.deepcopy(data)
    bad[0]["base_image_id"] = "test:1"
    with pytest.raises(ValueError, match="TRAIN"):
        select_cohorts(bad, set())


def test_grouped_uncertainty_preserves_photos_and_missing_denominators():
    rows = [
        {"base_image_id": "a", "x": 1},
        {"base_image_id": "a", "x": 0},
        {"base_image_id": "b", "x": 0},
        {"base_image_id": "b", "x": 0},
    ]
    assert grouped(rows, "x") == grouped(rows * 5, "x") == {"a": 0.5, "b": 0}
    result = paired_interval(grouped(rows, "x"), {"a": 0, "b": 0}, 2)
    assert result["mean"] == 0.25 and result["photos"] == 2
    incomplete = paired_interval({"a": 0.5}, {"a": 0}, 2)
    assert incomplete["mean"] is None and incomplete["missing_photos"] == 1
    assert incomplete["worst_case_full_cohort_bounds"] == [-0.25, 0.75]
    assert wilson(0, 0) is None
    assert wilson(1, 1)[1] == pytest.approx(1)
    with pytest.raises(ValueError):
        wilson(2, 1)
    p = precision_plan()
    assert p["binomial_worst_case_ci95_width"]["200"] < p["binomial_worst_case_ci95_width"]["8"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("evaluation_photographs", 10),
        ("source_layer", 22),
        ("norm_relative_tolerance", 0.01),
        ("frozen_test_used", True),
        ("status", "draft"),
    ],
)
def test_frozen_a8_design_rejects_drift(tmp_path, key, value):
    p = tmp_path / "config.json"
    p.write_text(json.dumps(FROZEN))
    assert load_config(p) == FROZEN
    p.write_text(json.dumps({**FROZEN, key: value}))
    with pytest.raises(ValueError, match="frozen"):
        load_config(p)


def test_independent_greedy_audit_rejects_wrong_selection():
    from vlm_jspace.scaled_report import audit_selection

    atoms = torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.19**0.5, 0.0], [0.0, 0.8, 0.6]])
    target = torch.tensor([[10.0, 1.0, 0.0]])
    for ols, solver in [(False, signed_pursuit), (True, orthogonal_least_squares)]:
        payload = solver(target, atoms, budgets=(2,))[2]
        audit_selection(target, atoms, payload, ols=ols)
        with pytest.raises(ValueError, match="winner"):
            audit_selection(target, atoms, {"indices": [2, 0]}, ols=ols)


def test_forecast_requires_full_pilot_and_never_shrinks_cohort():
    from vlm_jspace.scaled_run import forecast

    timings = [{"focal_class": label, "core_seconds": 20.0} for label in CLASSES for _ in range(16)]
    result = forecast(timings, 10001)
    assert result["forecast_evaluation_seconds"] == 10000
    assert result["admitted"] and result["evaluation_photos"] == 200
    assert not forecast(timings, 9999)["admitted"]
    with pytest.raises(ValueError, match="complete"):
        forecast(timings[:-1], 999999)


def test_report_keeps_failed_invalid_and_absent_cells_in_photo_denominators(tmp_path):
    from vlm_jspace.artifacts import atomic_write_json
    from vlm_jspace.scaled_report import aggregate, photo_values

    cohort = [
        {"base_image_id": f"train:{i}", "focal_class": "dent", "labels": ["dent"]} for i in range(2)
    ]
    atomic_write_json(tmp_path / "prepared/cohorts.json", {"evaluation": cohort})
    for prompt in FROZEN["prompts"]:
        atomic_write_json(
            tmp_path / "evaluation/cells" / (prompt + ".json"),
            {
                "base_image_id": "train:0",
                "prompt_id": prompt,
                "condition": "jspace_ols_k25",
                "cell_key": ["train:0", prompt, "jspace_ols_k25"],
                "status": "completed",
                "generation": {"parse_success": True, "predicted_labels": ["dent"]},
            },
        )
    result, _ = aggregate(tmp_path, stage="evaluation")
    row = next(r for r in result["behavior"] if r["condition"] == "jspace_ols_k25")
    assert row["metrics"]["target_report"]["mean"] == 0.5
    assert row["statuses"] == {"completed": 2, "missing": 2}
    assert row["both_prompt_reports"] == 1
    assert result["primary"]["mean"] is None
    assert result["primary"]["missing_photos"] == 2
    assert photo_values([{"base_image_id": "a", "x": 1}], "x") == {}


def test_scaled_pair_resume_and_sham_alias_with_real_bf16_artifacts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PIL import Image

    from vlm_jspace import scaled_run as run
    from vlm_jspace.artifacts import sha256_file
    from vlm_jspace.models.restoration import RestorationSite
    from vlm_jspace.restoration_sites_run import CellStore

    torch.set_num_threads(2)
    photo = tmp_path / "photo.png"
    Image.new("RGB", (4, 4), "white").save(photo)
    annotation = SimpleNamespace(relative_path=photo.name, labels=["dent"])
    entry = {
        "base_image_id": "train:mock",
        "image_sha256": sha256_file(photo),
        "labels": ["dent"],
        "focal_class": "dent",
    }
    mask = Image.new("L", (4, 4), 255)
    monkeypatch.setattr(run, "annotation_masks", lambda *a: (mask, mask, {}))
    monkeypatch.setattr(run, "aligned_rope", lambda *a: {})
    monkeypatch.setattr(run, "map_regions", lambda *a, **k: {"positions": {"lamp_region": [0, 1]}})
    monkeypatch.setattr(run, "region_site", lambda *a: RestorationSite(0, "image", (0, 1), 3))
    monkeypatch.setattr(run, "prepared_input_hash", lambda p: p)
    monkeypatch.setattr(run, "verify_traces", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    native = torch.randn(3, 32, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    base = torch.zeros_like(native)
    monkeypatch.setattr(
        run,
        "prefill",
        lambda runtime, prepared, **kw: (
            torch.zeros(1, 4),
            {0: native if prepared == "clean" else base},
            {},
        ),
    )
    runtime = SimpleNamespace(
        processor=None, prepare=lambda im, p: "clean" if im.getpixel((0, 0))[0] == 255 else "masked"
    )
    calls = []

    def assess(*args):
        calls.append(1)
        return {
            "generation": {"generated_token_ids": [1], "parse_success": True},
            "scores": {"x": {"log_likelihood": 0.0}},
            "next_token": {"max_abs_logit_error": 0.0},
        }

    monkeypatch.setattr(run, "assess", assess)
    basis = torch.eye(32, dtype=torch.float64)[:25]
    atoms = torch.eye(32)
    budget = SimpleNamespace(check=lambda: None)
    output = tmp_path / "run"
    args = (
        runtime,
        annotation,
        entry,
        "closed_v1",
        tmp_path,
        output,
        basis,
        {"jspace": atoms, "ordinary": atoms},
        basis,
        budget,
        False,
    )
    run.execute_pair(*args)
    rows = CellStore(output / "cells").rows()
    assert len(calls) == 10 and len(rows) == 11
    sham = next(r for r in rows if r["condition"] == "sham")
    assert sham["cell_key"][-1] == "sham" and sham["reused_from"][-1] == "masked"
    assert not sham["physical_assessment"]
    assert all(r["focal_class"] == "dent" for r in rows)
    run.execute_pair(*args)
    assert len(calls) == 10
    edit = next((output / "edits").glob("*.pt"))
    edit.write_bytes(b"changed")
    with pytest.raises((ValueError, EOFError), match="hash|saved"):
        run.execute_pair(*args)
