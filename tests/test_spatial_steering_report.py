"""Synthetic A11 reporting checks; no photographs, weights or inference."""

import copy
import json
import math
from pathlib import Path

import pytest
import torch

import vlm_jspace.spatial_steering_report as report
from vlm_jspace.experiments import PROMPTS, parse_prediction
from vlm_jspace.reusable_report import interval, traces
from vlm_jspace.reusable_run import candidates
from vlm_jspace.spatial_steering import CONDITIONS


def records():
    cohort = {
        "photographs": [
            {
                "base_image_id": f"train:synthetic-{i}",
                "stratum": "positive" if i < 8 else "negative",
                "labels": ["dent", "lamp broken"] if i < 8 else ["scratch"],
            }
            for i in range(16)
        ]
    }
    rows = []
    for photo in cohort["photographs"]:
        for prompt in PROMPTS:
            for condition in CONDITIONS:
                labels = ["dent"] if photo["stratum"] == "positive" else ["scratch"]
                if condition in (report.TARGET, report.RANDOM):
                    labels = [*labels, "lamp broken"]
                if condition == report.TARGET and photo["stratum"] == "positive":
                    labels = ["lamp broken", "crack"]
                rows.append(
                    {
                        "cell_key": [photo["base_image_id"], prompt, condition],
                        "base_image_id": photo["base_image_id"],
                        "prompt_id": prompt,
                        "condition": condition,
                        "stratum": photo["stratum"],
                        "true_labels": photo["labels"],
                        "status": "completed",
                        "generation": {"parse_success": True, "predicted_labels": labels},
                        "application": {
                            "applied_bf16_edit_norm": 2.0,
                            "norm_target": 2.0,
                            "requested_norm": 2.0,
                            "scale": 0.3,
                            "bf16_rounding_l2": 0.001,
                            "norm_relative_error": 0.0,
                            "norm_match_valid": True,
                            "token_count": 4,
                            "support_annotation_negative": condition == report.WRONG,
                        },
                    }
                )
    return cohort, rows


def cell(rows, photo=0, prompt="closed_v1", condition=report.TARGET):
    return next(r for r in rows if r["cell_key"] == [f"train:synthetic-{photo}", prompt, condition])


def test_full_inventory_photo_primary_collateral_and_safe_exports():
    cohort, rows = records()
    result = report.aggregate(rows, cohort)
    assert result["scientific_cells_planned"] == 192
    assert result["status_counts"] == {"completed": 192}
    assert result["primary"]["mean"] == 1
    assert result["primary"]["complete_photos"] == 8
    assert result["primary"]["planned_prompt_pairs"] == 16
    assert len(result["table"]) == 12
    target = next(
        t for t in result["table"] if t["stratum"] == "positive" and t["condition"] == report.TARGET
    )
    assert target["joint_outcomes"]["target_recovery"] == 16
    assert target["joint_outcomes"]["recovery_with_both_collateral"] == 16
    assert target["label_transitions"]["dent"]["correct_nonlamp_lost"] == 16
    assert target["label_transitions"]["crack"]["new_unannotated"] == 16
    assert target["norm_accounting"]["scale"]["mean"] == 0.3
    assert "train:" not in json.dumps(result)
    assert "synthetic-" not in json.dumps(result)
    assert all(len(p["comparisons"]) == 15 for p in result["pairwise"])
    assert result["pairwise"][0]["comparisons"][0]["planned_prompt_pairs"] == 16
    assert result["annotation_free_wrong_control_sensitivity"]["complete_photos"] == 8


def test_uncertainty_resamples_photos_after_averaging_prompts():
    cohort, rows = records()
    for i in range(8):
        for q, prompt in enumerate(PROMPTS):
            row = cell(rows, i, prompt)
            row["generation"]["predicted_labels"] = ["lamp broken"] if i + q < 4 else []
    result = report.aggregate(rows, cohort)
    expected = [1, 1, 1, 0.5, 0, 0, 0, 0]
    assert result["primary"]["mean"] == interval(expected)["mean"]
    assert result["primary"]["ci95"] == interval(expected)["ci95"]
    assert result["primary"]["complete_photos"] == 8


def test_missing_prompt_nulls_full_cohort_and_retains_bounds():
    cohort, rows = records()
    rows.remove(cell(rows))
    result = report.aggregate(rows, cohort)
    assert result["status_counts"] == {"completed": 191, "missing": 1}
    assert result["primary"]["mean"] is None
    assert result["primary"]["complete_photos"] == 7
    assert result["primary"]["complete_photo_descriptive"]["mean"] == 1
    assert result["primary"]["worst_best_case_bounds"] == [15 / 16, 1]


def test_invalid_output_scored_explicitly_and_baseline_collateral_undefined():
    cohort, rows = records()
    cell(rows)["generation"]["parse_success"] = False
    cell(rows, condition="baseline")["generation"]["parse_success"] = False
    result = report.aggregate(rows, cohort)
    assert result["primary"]["mean"] == 15 / 16
    target = next(
        t for t in result["table"] if t["stratum"] == "positive" and t["condition"] == report.TARGET
    )
    assert target["counts"]["invalid_json"] == 1
    assert target["counts"]["collateral_pair_undefined"] == 1
    assert target["counts"]["valid_collateral_pairs"] == 15
    assert target["joint_outcomes"]["target_recovery"] == 15
    assert target["photo_metrics"]["target_recovery"]["mean"] is None


def test_already_baseline_unannotated_is_not_newly_introduced():
    change = report.transition(
        {"lamp broken", "dent"},
        {"dent", "scratch", "tire flat"},
        {"lamp broken", "scratch", "crack"},
    )
    assert change["new_unannotated"] == ["crack"]
    assert change["unannotated_already_baseline"] == ["scratch"]
    assert change["correct_nonlamp_lost"] == ["dent"]
    assert change["removed"] == ["dent", "tire flat"]
    assert change["recovery_with_both_collateral"]
    assert not change["recovery_without_either_collateral"]


def test_negative_induction_is_separate_from_recovery():
    cohort, rows = records()
    result = report.aggregate(rows, cohort)
    target = next(
        t for t in result["table"] if t["stratum"] == "negative" and t["condition"] == report.TARGET
    )
    assert target["joint_outcomes"]["target_recovery"] == 0
    assert target["joint_outcomes"]["negative_lamp_induction"] == 16
    assert target["label_transitions"]["lamp broken"]["new_unannotated"] == 16


def test_primary_retains_baseline_successes_without_recovery_eligibility():
    cohort, rows = records()
    for i in range(8):
        for prompt in PROMPTS:
            cell(rows, i, prompt, "baseline")["generation"]["predicted_labels"] = [
                "dent",
                "lamp broken",
            ]
    result = report.aggregate(rows, cohort)
    assert result["primary"]["mean"] == 1
    assert result["primary"]["complete_photos"] == 8
    target = next(
        row
        for row in result["table"]
        if row["stratum"] == "positive" and row["condition"] == report.TARGET
    )
    assert target["joint_outcomes"]["target_recovery"] == 0


@pytest.mark.parametrize("status", ["failed", "unavailable"])
def test_failed_and_unrepresentable_matches_are_retained(status):
    cohort, rows = records()
    row = cell(rows)
    row["status"] = status
    row["application"]["norm_match_valid"] = False
    row["application"]["norm_relative_error"] = 0.05
    result = report.aggregate(rows, cohort)
    assert result["status_counts"][status] == 1
    assert result["primary"]["mean"] is None
    target = next(
        t for t in result["table"] if t["stratum"] == "positive" and t["condition"] == report.TARGET
    )
    assert target["counts"]["unrepresentable_norm_match"] == 1
    assert target["norm_accounting"]["norm_relative_error"]["maximum"] == 0.05


def test_all_missing_is_not_a_zero_scientific_result():
    cohort, _ = records()
    result = report.aggregate([], cohort)
    assert result["status_counts"] == {"missing": 192}
    assert result["primary"]["mean"] is None
    assert result["primary"]["worst_best_case_bounds"] == [-1, 1]
    assert all(t["lamp_reporting_bounds"] == [0, 1] for t in result["table"])
    text = report.report_text({**result, "audit": {"engineering_gate_passed": False}})
    assert "scientific study has not started" in text


@pytest.mark.parametrize("tamper", ["duplicate", "unexpected", "test_photo", "truth", "stratum"])
def test_inventory_rejects_tampered_identity(tamper):
    cohort, rows = records()
    if tamper == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif tamper == "unexpected":
        rows[0]["cell_key"][2] = "new_layer"
    elif tamper == "test_photo":
        cohort["photographs"][0]["base_image_id"] = "test:protected"
    elif tamper == "truth":
        rows[0]["true_labels"] = ["scratch"]
    else:
        rows[0]["stratum"] = "negative"
    with pytest.raises(ValueError):
        report.aggregate(rows, cohort)


def test_score_replay_and_tamper():
    text = '{"labels":["lamp broken"]}'
    labels, valid, error = parse_prediction(text)
    scores = {
        name: {
            "text": answer,
            "token_ids": [1, 2],
            "token_log_likelihoods": [-1.0, -2.0],
            "log_likelihood": -3.0,
        }
        for name, answer in candidates(["lamp broken"]).items()
    }
    row = {
        "generation": {
            "generated_text": text,
            "predicted_labels": labels,
            "parse_success": valid,
            "parse_error": error,
        },
        "scores": scores,
        "margin": 0,
    }
    report._score_audit(row, ["lamp broken"])
    changed = copy.deepcopy(row)
    changed["scores"]["with_lamp"]["log_likelihood"] = -5
    with pytest.raises(ValueError, match="likelihood"):
        report._score_audit(changed, ["lamp broken"])
    changed = copy.deepcopy(row)
    changed["generation"]["predicted_labels"] = []
    with pytest.raises(ValueError, match="parsing"):
        report._score_audit(changed, ["lamp broken"])


def test_trace_replay_rejects_unselected_generated_or_norm_changes():
    call = {
        "layer": 0,
        "positions": [1, 2],
        "sequence_length": 5,
        "generated_positions_checked": 1,
        "unselected_max_state_error": 0,
        "dtype": "torch.bfloat16",
        "actual_edit_norms": [2.0],
    }
    trace = {"calls": [call], "max_state_error": 0, "max_unselected_error": 0, "verified_calls": 1}
    row = {
        "site": {"layer": 0, "scope": "image", "positions": [1, 2], "prefix_length": 4},
        "prefill_trace": copy.deepcopy(trace),
        "generation": {"trace": copy.deepcopy(trace)},
        "scores": {"annotated": {"trace": copy.deepcopy(trace)}},
    }
    assert traces(row, 2.0) == 3
    changed = copy.deepcopy(row)
    changed["generation"]["trace"]["calls"][0]["generated_positions_checked"] = 0
    with pytest.raises(ValueError, match="protection"):
        traces(changed, 2.0)
    with pytest.raises(ValueError, match="norm"):
        traces(row, 4.0)


def test_comparative_figure_and_concise_report(tmp_path: Path):
    cohort, rows = records()
    result = report.aggregate(rows, cohort)
    report.render(result, tmp_path)
    assert (tmp_path / "comparative.png").stat().st_size > 1000
    assert (tmp_path / "comparative.svg").stat().st_size > 1000
    text = report.report_text(result)
    assert "Exploratory" in text and "8/8" in text
    assert "train:" not in text
    assert "A10 is not an input" in text


def test_norm_nonfinite_rejected():
    cohort, rows = records()
    cell(rows)["application"]["scale"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        report.aggregate(rows, cohort)


def test_bf16_replay_detects_saved_row_tamper():
    from vlm_jspace.compact import bf16_source
    from vlm_jspace.compact_report import replay_bf16

    state = torch.zeros(5, 4, dtype=torch.bfloat16)
    edit = torch.ones(2, 4, dtype=torch.float64)
    source, app = bf16_source(state, [1, 3], edit, norm_target=3.0)
    rebuilt, measured = replay_bf16(
        state, [1, 3], edit, source[[1, 3]], app["scale"], app["norm_target"]
    )
    assert torch.equal(source, rebuilt)
    assert measured["source_sha256"] == app["source_sha256"]
    assert measured["bf16_rounding_l2"] == app["bf16_rounding_l2"]
    with pytest.raises(ValueError, match="round"):
        replay_bf16(state, [1, 3], edit, source[[1, 3]] + 1, app["scale"], app["norm_target"])


def test_private_photo_ledger_keeps_paired_outcomes_separate():
    cohort, rows = records()
    ledger = report.photo_outcomes(rows, cohort)
    assert len(ledger) == 16
    assert ledger[0]["base_image_id"] == "train:synthetic-0"
    assert ledger[0]["target_minus_wrong_photo_mean"] == 1
    assert ledger[0]["prompts"]["closed_v1"][report.TARGET]["collateral"][
        "correct_nonlamp_lost"
    ] == ["dent"]
    assert "train:" not in json.dumps(report.aggregate(rows, cohort))


def test_independent_saved_collection_replay_and_scope_tamper(tmp_path):
    from test_restoration_sites import prepared

    from vlm_jspace.artifacts import stable_hash
    from vlm_jspace.compact import bf16_source
    from vlm_jspace.compact_data import save_numerical
    from vlm_jspace.experiments import prepared_input_hash
    from vlm_jspace.followup_sparse import tensor_material_sha256
    from vlm_jspace.reusable import controls

    p = prepared()
    state = torch.zeros(8, 3584, dtype=torch.bfloat16)
    direction = torch.ones(3584, dtype=torch.float64)
    random = controls()["random_1"]
    prototype = {
        "direction_sha256": tensor_material_sha256(direction),
        "direction_source": "training_only_mean_delta_projected_svd",
        "training_norm_per_token": math.sqrt(3584),
    }
    for vector in (direction, random):
        digest = tensor_material_sha256(vector)
        save_numerical(tmp_path / "directions" / f"{digest}.pt", {"direction": vector})
    photo = {"base_image_id": "train:replay", "labels": ["lamp broken"], "stratum": "positive"}
    geometry = {photo["base_image_id"]: {}}
    text = '{"labels":["lamp broken"]}'
    labels, valid, error = parse_prediction(text)
    for prompt in PROMPTS:
        pair = [photo["base_image_id"], prompt]
        inputs = {
            "baseline_state": state,
            "positions": [1, 2, 3, 4],
            "prefix_length": 8,
            **{"input__" + name: value for name, value in p.model_inputs.items()},
        }
        assert report._input_digest(inputs) == prepared_input_hash(p)
        input_sha = save_numerical(tmp_path / "inputs" / (stable_hash(pair) + ".pt"), inputs)
        mapping = {
            "positions": dict(
                zip(
                    CONDITIONS,
                    [[], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2], [3, 4], [1, 2]],
                    strict=True,
                )
            ),
            "unavailable": {},
        }
        mapping["selection_sha256"] = stable_hash(mapping)
        mapping["prepared_input_sha256"] = prepared_input_hash(p)
        geometry[photo["base_image_id"]][prompt] = mapping
        target_norm = None
        for condition in CONDITIONS:
            key = [*pair, condition]
            positions = mapping["positions"][condition] or [1, 2, 3, 4]
            app = {}
            norm = 0.0
            if condition not in ("baseline", "sham"):
                vector = random if condition == report.RANDOM else direction
                target = (
                    target_norm if condition == report.RANDOM else math.sqrt(3584 * len(positions))
                )
                source, app = bf16_source(
                    state, positions, vector.expand(len(positions), -1), norm_target=target
                )
                assert app["norm_match_valid"]
                norm = app["applied_bf16_edit_norm"]
                app.update(
                    token_count=len(positions),
                    support_token_count=len(positions),
                    requested_norm=target,
                    direction_norm=float(vector.double().norm()),
                    pre_rounding_scaled_edit_norm=abs(app["scale"])
                    * float(vector.double().expand(len(positions), -1).norm()),
                    baseline_state_sha256=tensor_material_sha256(state),
                    direction_sha256=tensor_material_sha256(vector),
                    direction_source=prototype["direction_source"],
                    random_control_seed=1 if condition == report.RANDOM else None,
                )
                if condition == report.TARGET:
                    target_norm = norm
                app["artifact_sha256"] = save_numerical(
                    tmp_path / "edits" / (stable_hash(key) + ".pt"),
                    {"applied_rows": source[positions], "application": app},
                )
            call = {
                "layer": 0,
                "positions": positions,
                "sequence_length": 8,
                "generated_positions_checked": 0,
                "unselected_max_state_error": 0,
                "dtype": "torch.bfloat16",
                "actual_edit_norms": [norm],
            }
            trace = {
                "calls": [call],
                "max_state_error": 0,
                "max_unselected_error": 0,
                "verified_calls": 1,
            }
            scores = {
                name: {
                    "text": answer,
                    "token_ids": [1],
                    "token_log_likelihoods": [-1.0],
                    "log_likelihood": -1.0,
                    "trace": trace,
                }
                for name, answer in candidates(photo["labels"]).items()
            }
            row = {
                "cell_key": key,
                "status": "completed",
                "application": app,
                "input_artifact_sha256": input_sha,
                "prepared_input_sha256": prepared_input_hash(p),
                "selection_sha256": mapping["selection_sha256"],
                "site": {"layer": 0, "scope": "image", "positions": positions, "prefix_length": 8},
                "generation": {
                    "generated_text": text,
                    "generated_token_ids": [1],
                    "predicted_labels": labels,
                    "parse_success": valid,
                    "parse_error": error,
                    "trace": trace,
                },
                "scores": scores,
                "margin": 0,
                "prefill_trace": trace,
                "next_token": {"max_abs_logit_error": 0},
            }
            path = tmp_path / "cells" / (stable_hash(key) + ".json")
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(row))
    result = report._replay_collection(tmp_path, [photo], geometry, prototype, random)
    assert result["edits_reconstructed"] == 8
    assert result["protected_hook_calls_checked"] == 50
    path = (
        tmp_path
        / "cells"
        / (stable_hash([photo["base_image_id"], "closed_v1", report.WRONG]) + ".json")
    )
    row = json.loads(path.read_text())
    row["site"]["positions"] = [1, 2]
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="scope") as error:
        report._replay_collection(tmp_path, [photo], geometry, prototype, random)
    assert f"condition={report.WRONG}" in str(error.value)
    assert f"private_cell_key={row['cell_key']!r}" in str(error.value)


def test_legacy_run_fails_closed_before_preparation_validation(tmp_path, monkeypatch):
    (tmp_path / "protocol.json").write_text(json.dumps({"study": report.STUDY}))

    def preparation(*args):
        pytest.fail("legacy run entered preparation validation")

    monkeypatch.setattr(report, "prepared_material", preparation)
    with pytest.raises(ValueError, match="legacy A11 lacks saved exact inference directions"):
        report.audit(tmp_path)
