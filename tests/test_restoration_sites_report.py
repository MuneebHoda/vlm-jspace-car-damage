"""Keep reporting denominators, failed sites and privacy boundaries explicit."""

import json

from vlm_jspace.restoration_sites_report import build_report, summarize


def measured(identity, prompt, gain, restored=False):
    return {
        "cell_key": [identity, prompt, "A:19:pre_generation"],
        "base_image_id": identity,
        "prompt_id": prompt,
        "condition": "A:19:pre_generation",
        "stage": "A",
        "status": "completed",
        "site": {"layer": 19, "scope": "pre_generation"},
        "lamp_reported": restored,
        "margin_gain": gain,
        "annotated_ll_gain": gain,
        "next_token_kl_gain": 0.1,
        "next_token": {"max_abs_logit_error": 0.3},
        "prefill_trace": {"max_state_error": 0},
    }


def test_scores_average_within_image_and_failed_attempts_keep_their_denominator():
    rows = [
        measured("train:1", "closed_v1", 0),
        measured("train:1", "closed_v2", 0),
        measured("train:2", "closed_v1", 1.2),
    ]
    rows.append({**rows[0], "status": "failed", "failure_reason": "synthetic"})
    table = summarize(rows)
    assert table[0]["mean_paired_margin_gain_nats"] == 0.6
    assert table[0]["completed_pairs"] == 3 and table[0]["attempted_pairs"] == 4
    assert table[0]["independent_images"] == 2
    assert table[0]["interpretation"] == "score_improvement_without_generation"
    failed = summarize([{**rows[0], "status": "failed", "failure_reason": "synthetic"}])[0]
    assert (
        failed["interpretation"] == "failed_without_measurement" and failed["completed_pairs"] == 0
    )
    assert failed["mean_annotated_ll_gain_nats"] is None


def test_aggregate_and_heatmap_exclude_individual_material_and_mark_partial_run(tmp_path):
    run, output = tmp_path / "private", tmp_path / "safe"
    (run / "cells").mkdir(parents=True)
    (run / "screen").mkdir()
    (run / "protocol.json").write_text(json.dumps({"config": {"study": "synthetic-report-test"}}))
    row = {**measured("train:1", "closed_v1", 0, restored=True), "generated_text": "PRIVATE_ANSWER"}
    (run / "cells" / "cell.json").write_text(json.dumps(row))
    (run / "screen" / "screen.json").write_text(
        json.dumps({"cell_key": ["train:1", "closed_v1"], "eligible": True})
    )
    report = build_report(run, output)
    assert not report["run_completed"] and report["screening"]["screened_images"] == 1
    assert report["table"][0]["restored_pairs"] == 1
    assert (output / "restoration-sites.png").is_file() and (
        output / "restoration-sites.svg"
    ).is_file()
    text = (output / "aggregate.json").read_text() + (output / "README.md").read_text()
    assert "train:1" not in text and "PRIVATE_ANSWER" not in text
    assert "not tested" in (output / "restoration-sites.svg").read_text()
