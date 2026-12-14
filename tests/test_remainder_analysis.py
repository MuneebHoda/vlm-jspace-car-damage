"""Synthetic saved-record joins; never load CarDD, an LLM, or cloud artifacts."""

import argparse
import copy
import json
from pathlib import Path

import pytest
import torch

from vlm_jspace import remainder_analysis as analysis
from vlm_jspace.artifacts import sha256_file, stable_hash
from vlm_jspace.compact import applied_quality, bf16_source, metrics
from vlm_jspace.experiments import PROMPTS


def cell(predicted, *, status="completed"):
    return {"status": status, "generation": {"parse_success": True, "predicted_labels": predicted}}


def pair(identity="train:synthetic", prompt="closed_v1", focal="lamp broken"):
    return {
        "base_image_id": identity,
        "prompt_id": prompt,
        "focal_class": focal,
        "labels": [focal, "scratch"],
        "image_sha256": "photo",
        "state_sha256": "state",
        "clean_input_sha256": "clean",
        "masked_input_sha256": "masked",
        "mapping": {"positions": {"lamp_region": [0]}},
        "alignment": {"verified": True},
        "site": {"layer": 0, "scope": "image", "positions": [0]},
    }


def test_join_preserves_recovery_with_collateral_and_new_vs_existing_disagreements():
    records = {
        "clean": cell(["lamp broken", "scratch", "dent"]),
        "masked": cell(["scratch", "crack"]),
        "native": cell(["scratch"]),
        "j": cell(["lamp broken", "dent", "glass shatter"]),
    }
    result = analysis.joined_pair(pair(), records, tuple(records))
    assert result["conditional_eligible"]
    assert result["native_stratum"] == "native_failure"
    m = result["methods"]["j"]
    assert m["eligible_recovery"] == 1
    assert m["correct_non_target_lost"] == ["scratch"]
    assert m["eligible_recovery_with_loss"] == 1
    assert m["eligible_recovery_without_loss"] == 0
    assert m["new_unannotated_vs_clean"] == ["glass shatter"]
    assert m["new_unannotated_vs_masked"] == ["dent", "glass shatter"]
    assert m["already_clean_unannotated"] == ["dent"]


@pytest.mark.parametrize(
    "clean,masked,expected",
    [
        (True, False, "clean_positive_masked_negative"),
        (True, True, "clean_positive_masked_positive"),
        (False, False, "clean_negative_masked_negative"),
        (False, True, "clean_negative_masked_positive"),
    ],
)
def test_every_baseline_stratum_remains(clean, masked, expected):
    records = {
        "clean": cell(["lamp broken"] if clean else []),
        "masked": cell(["lamp broken"] if masked else []),
        "native": cell([]),
    }
    joined = analysis.joined_pair(pair(), records, (*records, "missing"))
    assert joined["baseline_stratum"] == expected
    assert joined["methods"]["missing"]["status"] == "missing"
    assert joined["methods"]["missing"]["correct_non_target_lost"] is None


def test_photo_weighting_overlap_profiles_and_safe_label_transitions():
    rows = []
    for identity, reports in (("train:a", [1, 0]), ("train:b", [0, 0])):
        for prompt, report in zip(PROMPTS, reports, strict=True):
            rows.append(
                analysis.joined_pair(
                    pair(identity, prompt),
                    {
                        "clean": cell(["lamp broken", "scratch"]),
                        "masked": cell(["scratch"]),
                        "native": cell([]),
                        "left": cell(["lamp broken"] if report else []),
                        "right": cell([]),
                    },
                    ("clean", "masked", "native", "left", "right"),
                )
            )
    result = analysis.aggregate(rows, ("clean", "masked", "native", "left", "right"))
    table = next(
        r
        for r in result["tables"]
        if r["class"] == r["stratum"] == "all" and r["condition"] == "left"
    )
    assert table["metrics"]["target_report"]["mean"] == 0.25
    assert table["metrics"]["target_report"]["photos"] == 2
    overlap = next(
        o
        for o in result["pairwise_overlaps"]
        if o["class"] == "lamp broken"
        and o["stratum"] == "all"
        and o["left"] == "left"
        and o["right"] == "right"
    )
    assert overlap["pair_outcomes"] == {"left_only": 1, "neither": 3}
    assert overlap["photo_mean_outcome_profiles"] == {"left=0.5,right=0": 1, "left=0,right=0": 1}
    transition = next(
        t
        for t in result["label_transitions"]
        if t["class"] == "all"
        and t["condition"] == "left"
        and t["reference"] == "clean"
        and t["label"] == "scratch"
    )
    assert transition["transitions"] == {"annotated:1_to_0": 4}
    assert "train:a" not in json.dumps(result)


def test_missing_primary_is_null_with_full_cohort_bounds():
    rows = []
    for identity in ("train:a", "train:b"):
        for prompt in PROMPTS:
            records = {
                "clean": cell(["lamp broken"]),
                "masked": cell([]),
                "native": cell([]),
                "matched_j": cell(["lamp broken"]),
                "matched_remainder": cell([]),
            }
            if identity == "train:b" and prompt == "closed_v2":
                records["matched_remainder"] = {"status": "unavailable"}
            rows.append(analysis.joined_pair(pair(identity, prompt), records, tuple(records)))
    result = analysis.aggregate(rows, tuple(records))
    primary = result["primary"]
    assert primary["planned_photos"] == 2 and primary["missing_photos"] == 1
    assert primary["mean"] is None and primary["ci95"] is None
    assert primary["complete_case_mean"] == 1
    assert primary["worst_case_full_cohort_bounds"] == [0, 1]


@pytest.mark.parametrize("field", ["mapping", "clean_input_sha256", "focal_class", "state_sha256"])
def test_cross_study_compatibility_rejects_mismatched_pairs(field):
    left, right = pair(), copy.deepcopy(pair())
    right[field] = "changed"
    with pytest.raises(ValueError, match="differ"):
        analysis.compatible_pair(left, right)


def test_cross_study_exact_tensor_material_accepts_different_serialization():
    left, right = pair(), pair()
    left["native_material_sha256"] = right["native_material_sha256"] = {"clean": "c", "masked": "m"}
    right["state_sha256"] = "different-zip-bytes"
    analysis.compatible_pair(left, right)


def test_a9_guard_runs_before_any_read(monkeypatch, tmp_path):
    def reject():
        raise RuntimeError("Chameleon only")

    monkeypatch.setattr(analysis, "remote_only", reject)
    with pytest.raises(RuntimeError, match="Chameleon"):
        analysis.analyze(
            argparse.Namespace(
                a8_run=tmp_path / "absent",
                materials=tmp_path,
                output=tmp_path / "new",
                a9_run=tmp_path / "a9",
                remainder_run=None,
            )
        )


def test_remainder_analysis_checks_original_config_bytes_and_prepared_copy(tmp_path, monkeypatch):
    from vlm_jspace import remainder_run
    from vlm_jspace.remainder_study import FROZEN

    config_path = (
        Path(remainder_run.__file__).resolve().parents[2]
        / "configs/experiment-a10-remainder-v1.json"
    )
    run, parent, materials, output = (tmp_path / name for name in ("run", "a8", "materials", "out"))
    prepared = run / "prepared"
    prepared.mkdir(parents=True)
    parent.mkdir()
    (parent / "protocol.json").write_text("{}")
    source, cohorts, parents = {}, {}, {"a8": {}, "materials": {}}
    for name, value in (
        ("config", FROZEN),
        ("cohorts", cohorts),
        ("parents", parents),
        ("source", source),
        ("storage", {}),
    ):
        (prepared / f"{name}.json").write_text(json.dumps(value, sort_keys=True))
    config_copy = prepared / "config.json"
    assert sha256_file(config_copy) != sha256_file(config_path)
    manifest = {
        "study": FROZEN["study"],
        "config_sha256": sha256_file(config_path),
        "files": {p.name: sha256_file(p) for p in prepared.iterdir()},
        "max_physical_assessments": 3232,
        "model_inference_performed": False,
        "test_split_used": False,
        "a8_archive_sha256": FROZEN["a8_archive_sha256"],
        "producer_source_sha256": stable_hash(source),
    }
    manifest_path = prepared / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    (run / "protocol.json").write_text(
        json.dumps(
            {
                "parent_protocol_sha256": sha256_file(parent / "protocol.json"),
                "prepared_manifest_sha256": sha256_file(manifest_path),
                "prompts": analysis.PROMPTS,
                "decoding": analysis.DECODING,
                "config": FROZEN,
                "code": {"source_sha256": stable_hash(source)},
            }
        )
    )
    monkeypatch.setattr(remainder_run, "_parent_files", lambda *_: (cohorts, parents))
    monkeypatch.setattr(remainder_run, "source_inventory", lambda: source)
    reports = []
    monkeypatch.setattr(analysis, "write_report", lambda _, name, *args: reports.append(name))
    analysis.analyze_remainder(run, parent, materials, output, [], {})
    assert reports == ["remainder"]

    config_copy.write_bytes(config_path.read_bytes())
    with pytest.raises(ValueError, match="frozen parent artifact changed"):
        analysis.analyze_remainder(run, parent, materials, output, [], {})


def save_tensor(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    path.with_suffix(".json").write_text(json.dumps({"sha256": sha256_file(path)}))


def test_saved_records_checks_actual_state_and_applied_norm_without_images(tmp_path):
    conditions = ("clean", "masked", "native")
    entry = {
        k: v
        for k, v in pair().items()
        if k in ("base_image_id", "focal_class", "labels", "image_sha256")
    }
    save_tensor(tmp_path / "prepared/random-basis.pt", {"vectors": torch.eye(2).double()})
    for prompt in PROMPTS:
        p = pair(prompt=prompt)
        stem = stable_hash([entry["base_image_id"], prompt])
        state = tmp_path / "evaluation/states" / (stem + ".pt")
        base, native = (
            torch.zeros(1, 2, dtype=torch.bfloat16),
            torch.ones(1, 2, dtype=torch.bfloat16),
        )
        save_tensor(state, {"clean": native, "masked": base})
        p["state_sha256"] = sha256_file(state)
        pair_path = tmp_path / "evaluation/pairs" / (stem + ".json")
        pair_path.parent.mkdir(parents=True, exist_ok=True)
        pair_path.write_text(json.dumps(p))
        for condition in conditions:
            key = [entry["base_image_id"], prompt, condition]
            row = {
                **cell(["lamp broken"] if condition != "masked" else []),
                **entry,
                "prompt_id": prompt,
                "condition": condition,
                "cell_key": key,
                "true_labels": entry["labels"],
                "input_state_sha256": p["state_sha256"],
                "site": None if condition == "clean" else p["site"],
                "application": {},
            }
            if condition == "native":
                edit_path = tmp_path / "evaluation/edits" / (stable_hash(key) + ".pt")
                save_tensor(edit_path, {"applied_rows": native})
                row["application"] = {
                    "artifact_sha256": sha256_file(edit_path),
                    "applied_bf16_edit_norm": float(native.double().norm()),
                }
            path = tmp_path / "evaluation/cells" / (stable_hash(key) + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(row))
    rows, _ = analysis.saved_records(tmp_path, [entry], conditions, stage="evaluation")
    assert len(rows) == 2 and all(r["conditional_eligible"] for r in rows)
    target = next((tmp_path / "evaluation/cells").glob("*.json"))
    row = json.loads(target.read_text())
    row["input_state_sha256"] = "wrong"
    target.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="input state"):
        analysis.saved_records(tmp_path, [entry], conditions, stage="evaluation")


def test_saved_scaling_replay_detects_changed_multiplier_with_same_actual_norm(tmp_path):
    test_saved_records_checks_actual_state_and_applied_norm_without_images(tmp_path)
    for path in (tmp_path / "evaluation/cells").glob("*.json"):
        row = json.loads(path.read_text())
        state = (
            tmp_path
            / "evaluation/states"
            / (stable_hash([row["base_image_id"], row["prompt_id"]]) + ".pt")
        )
        row["input_state_sha256"] = sha256_file(state)
        path.write_text(json.dumps(row))
    dictionary = torch.eye(2, dtype=torch.float64)
    materials = tmp_path / "materials"
    save_tensor(materials / "dictionaries/jspace.pt", {"dictionary": dictionary})
    for prompt in PROMPTS:
        identity = "train:synthetic"
        state = analysis.load_artifact(
            tmp_path / "evaluation/states" / (stable_hash([identity, prompt]) + ".pt")
        )
        base, native = state["masked"], state["clean"]
        delta = native.double() - base.double()
        edit = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        vectors, coefficients = dictionary[:1], torch.ones(1, 1, dtype=torch.float64)
        unscaled, _ = bf16_source(base, [0], edit)
        component_key = [identity, prompt, "jspace_ols", 25]
        save_tensor(
            tmp_path / "evaluation/components" / (stable_hash(component_key) + ".pt"),
            {
                "base_image_id": identity,
                "prompt_id": prompt,
                "method": "jspace_ols",
                "k": 25,
                "indices": [0],
                "coefficients": coefficients,
                "quality": metrics(delta, edit, vectors, coefficients),
                "unscaled_bf16_quality": applied_quality(delta, unscaled, base, [0]),
            },
        )
        source, application = bf16_source(base, [0], edit, norm_target=0.5)
        key = [identity, prompt, "jspace_ols_k25"]
        edit_path = tmp_path / "evaluation/edits" / (stable_hash(key) + ".pt")
        save_tensor(edit_path, {"applied_rows": source})
        application["artifact_sha256"] = sha256_file(edit_path)
        row = {
            **cell(["lamp broken"]),
            "base_image_id": identity,
            "prompt_id": prompt,
            "condition": key[-1],
            "cell_key": key,
            "focal_class": "lamp broken",
            "true_labels": ["lamp broken", "scratch"],
            "site": pair()["site"],
            "input_state_sha256": sha256_file(
                tmp_path / "evaluation/states" / (stable_hash([identity, prompt]) + ".pt")
            ),
            "application": application,
        }
        (tmp_path / "evaluation/cells" / (stable_hash(key) + ".json")).write_text(json.dumps(row))
    entry = {
        k: v
        for k, v in pair().items()
        if k in ("base_image_id", "focal_class", "labels", "image_sha256")
    }
    conditions = ("clean", "masked", "native", "jspace_ols_k25")
    rows, _ = analysis.saved_records(
        tmp_path, [entry], conditions, stage="evaluation", materials=materials
    )
    assert rows[0]["methods"]["jspace_ols_k25"]["application"]["scale"] == 0.5
    target = (
        tmp_path
        / "evaluation/cells"
        / (stable_hash(["train:synthetic", "closed_v1", "jspace_ols_k25"]) + ".json")
    )
    row = json.loads(target.read_text())
    row["application"]["scale"] = 0.8
    target.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="round|component"):
        analysis.saved_records(
            tmp_path, [entry], conditions, stage="evaluation", materials=materials
        )


def test_a9_uses_behavior_cells_and_writes_matched_a8_cohort(monkeypatch, tmp_path):
    calls = []
    a8, a9, materials, output = (tmp_path / name for name in ("a8", "a9", "materials", "out"))
    for folder in (a8, a9, materials):
        folder.mkdir()
    for folder in (a8, a9):
        for name in ("checkpoint.json", "processor.json"):
            (folder / name).write_text("{}")
    monkeypatch.setattr(analysis, "remote_only", lambda: None)
    monkeypatch.setattr(analysis, "verify_protocol", lambda *args, **kwargs: [])

    def saved(*args, **kwargs):
        calls.append(kwargs["stage"])
        return [], {}

    monkeypatch.setattr(analysis, "saved_records", saved)
    monkeypatch.setattr(analysis, "write_report", lambda out, name, *args: calls.append(name))
    monkeypatch.setattr(analysis, "cross_study", lambda *args: calls.append("matched-cross-study"))
    analysis.analyze(
        argparse.Namespace(
            a8_run=a8, a9_run=a9, materials=materials, output=output, remainder_run=None
        )
    )
    assert calls == ["evaluation", "a8", "behavior", "a9", "a8-on-a9-cohort", "matched-cross-study"]


def test_cross_study_preserves_different_baseline_eligibility_and_actual_overlap(tmp_path):
    names = ("clean", "masked", "native", "svd_k25", "ordinary_k25", "random_k25", "jspace_ols_k25")
    old, new = [], []
    for prompt in PROMPTS:
        records = {name: cell(["lamp broken"]) for name in names}
        records["masked"] = cell([])
        old.append(analysis.joined_pair(pair(prompt=prompt), records, names))
        records["masked"] = cell(["lamp broken"])
        records["original_jspace_k25"] = cell([])
        new.append(
            analysis.joined_pair(pair(prompt=prompt), records, (*names[:-1], "original_jspace_k25"))
        )
    analysis.cross_study(tmp_path, old, new, 2)
    result = json.loads((tmp_path / "a8-a9-matched-aggregate.json").read_text())
    assert result["cross_study"]["compatible_photos"] == 1
    assert result["cross_study"]["a8_eligible_pairs"] == 2
    assert result["cross_study"]["a9_eligible_pairs"] == 0
    overlap = next(
        o
        for o in result["pairwise_overlaps"]
        if o["class"] == o["stratum"] == "all" and o["left"] == "a8:jspace_ols_k25"
    )
    assert overlap["pair_outcomes"] == {"left_only": 2}
    assert overlap["photo_mean_outcome_profiles"] == {"left=1,right=0": 1}
    assert "train:synthetic" not in json.dumps(result)
