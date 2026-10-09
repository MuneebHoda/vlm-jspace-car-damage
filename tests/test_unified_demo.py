from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from vlm_jspace.artifacts import sha256_file
from vlm_jspace.presentation import CASE_SELECTION_RULE, build_presentation_metadata
from vlm_jspace.unified_demo import PROMPTS, _case_metadata, build, refresh_site, render_workbench

RESULTS = Path(__file__).resolve().parents[1] / "results/h100-followup-2026-10-02"


@pytest.fixture
def aggregate() -> dict:
    return json.loads((RESULTS / "aggregate.json").read_text())


def case_payload(aggregate: dict) -> dict:
    """Synthetic case records exercise packaging; never contribute cohort measurements."""
    row = {
        "identity": "validation:synthetic-package-case",
        "focal_class": "lamp broken",
        "images": {
            key: f"assets/fixture-{key}.jpg" for key in ("clean", "target_gray", "control_gray")
        },
        "cells": {
            f"{prompt}:{condition}": {
                "condition": condition,
                "prompt_id": prompt,
                "focal_class": "lamp broken",
                "status": "completed",
                "parse_success": True,
                "predicted_labels": ["lamp broken"] if condition == "clean" else [],
            }
            for prompt in ("closed_v1", "closed_v2")
            for condition in (
                "clean",
                "target_gray",
                "control_gray",
                "corrupted",
                "jspace",
                "full_clean_state",
            )
        },
    }
    return {"aggregate": aggregate, "regions": [row], "restoration": [row]}


def evidence_html(payload: dict) -> str:
    return '<script type="application/json" id="evidence">' + json.dumps(payload) + "</script>"


def write_case_photos(root: Path) -> None:
    (root / "assets").mkdir(parents=True, exist_ok=True)
    for name in ("clean", "target_gray", "control_gray"):
        (root / f"assets/fixture-{name}.jpg").write_bytes(b"synthetic file-existence fixture")


def test_unified_bundle_preserves_evidence_and_excludes_qa_and_secrets(tmp_path: Path) -> None:
    research, followup = tmp_path / "research", tmp_path / "followup"
    research.mkdir()
    (research / "images").mkdir()
    (research / "demo/qa").mkdir(parents=True)
    (research / "index.html").write_text("<html><style></style><main>Saved case</main></html>")
    (research / "images/case.html").write_text("<html><style></style>All layers</html>")
    (research / "demo/qa/secret.json").write_text('{"password":"never-publish"}')
    (research / "LOGIN.txt").write_text("never-publish")
    (research / "metrics.json").write_text('{"measured":42}')
    (followup / "assets").mkdir(parents=True)
    (followup / "index.html").write_text("<html><head></head>Frozen case</html>")
    (followup / "assets/aggregate.json").write_text('{"test_split_used":false}')
    (followup / "demo-provenance.json").write_text(
        json.dumps(
            {
                "test_split_used": False,
                "aggregate_sha256": sha256_file(followup / "assets/aggregate.json"),
            }
        )
    )
    args = SimpleNamespace(
        research_report=research,
        followup_demo=followup,
        steering_artifacts=tmp_path / "no-steering",
        restoration_artifacts=tmp_path / "no-restoration",
        jlens_artifacts=tmp_path / "no-text",
        dataset_root=tmp_path / "no-dataset",
        output=tmp_path / "unified",
    )
    summary = build(args)
    assert summary["research_detail_pages"] == 1
    assert (
        gzip.decompress((args.output / "assets/research/images/case.html.gz").read_bytes())
        .decode()
        .endswith("All layers</html>")
    )
    assert json.loads(
        gzip.decompress((args.output / "assets/research/metrics.json.gz").read_bytes())
    ) == {"measured": 42}
    assert (
        "/assets/embedded.js"
        in gzip.decompress((args.output / "assets/followup/index.html.gz").read_bytes()).decode()
    )
    assert not any(
        "secret" in str(path) or path.name == "LOGIN.txt" for path in args.output.rglob("*")
    )
    catalog = json.loads((args.output / "file-sha256.json").read_text())
    assert all(sha256_file(args.output / path) == expected for path, expected in catalog.items())
    with pytest.raises(ValueError, match="new private"):
        build(args)
    args.output = tmp_path / "mismatch"
    (followup / "assets/aggregate.json").write_text('{"test_split_used":false,"changed":true}')
    with pytest.raises(ValueError, match="frozen aggregate"):
        build(args)


def test_refresh_changes_only_presentation_and_keeps_recorded_assets(tmp_path: Path) -> None:
    site = tmp_path / "site"
    (site / "assets/followup").mkdir(parents=True)
    original = b"<html><head></head>Saved scientific records</html>"
    (site / "assets/followup/index.html.gz").write_bytes(gzip.compress(original))
    (site / "assets/shared.css").write_text("original theme")
    (site / "index.html").write_text(
        render_workbench({"aggregate": {}, "figures": [], "replays": {}})
    )
    (site / "unified-provenance.json").write_text('{"research_record_count":16926}')
    files = [p for p in site.rglob("*") if p.is_file()]
    (site / "file-sha256.json").write_text(
        json.dumps({str(p.relative_to(site)): sha256_file(p) for p in files})
    )
    before = sha256_file(site / "assets/followup/index.html.gz")

    summary = refresh_site(site, tmp_path / "missing-reports")

    assert summary["steps"] == ["read", "hide", "restore"]
    assert sha256_file(site / "assets/followup/index.html.gz") == before
    text = (site / "index.html").read_text()
    assert "__PRESENT_SCRIPT__" not in text and "__PRESENT_STYLE__" not in text
    assert "Saved experiment replay — no model running." in text
    assert "not_measured" in text
    assert (
        json.loads((site / "unified-provenance.json").read_text())["research_record_count"] == 16926
    )
    catalog = json.loads((site / "file-sha256.json").read_text())
    assert all(sha256_file(site / path) == expected for path, expected in catalog.items())
    (site / "index.html").write_text(text + "local change")
    with pytest.raises(ValueError, match="preserve changes"):
        refresh_site(site, tmp_path)


def test_portable_entry_inlines_assets_and_escapes_payload() -> None:
    text = render_workbench({"aggregate": {}, "figures": [], "notes": "</script><img src=x>"})
    assert "__DATA__" not in text and "__PRESENT_STYLE__" not in text
    assert "<img src=x>" not in text
    assert "#demo/read" in text
    assert "file:" in text
    assert "no model running" in text


def test_presentation_prompts_match_recorded_experiment_contract() -> None:
    from vlm_jspace.experiments import PROMPTS as experiment_prompts

    assert PROMPTS == experiment_prompts


def test_bundled_portable_metadata_matches_frozen_reports_and_contains_no_case_records() -> None:
    path = Path(__file__).resolve().parents[1] / "src/vlm_jspace/demo_assets/presentation.json"
    payload = json.loads(path.read_text())
    metadata = build_presentation_metadata(
        json.loads((RESULTS / "aggregate.json").read_text()),
        omitted_comparators=json.loads(
            (RESULTS / "probes-refined-omitted-lamp-comparators.json").read_text()
        ),
        region_audit=json.loads((RESULTS / "region-reporting-cohort-audit.json").read_text()),
        restoration_outcomes=json.loads(
            (RESULTS / "restoration-final-arm-outcomes.json").read_text()
        ),
        prompts=PROMPTS,
    )
    assert payload["presentation"] == metadata
    assert payload["presentation"]["case_selection_rule"] == CASE_SELECTION_RULE
    assert payload["prompts"] == PROMPTS
    assert all(row["status"] == "schematic" for row in metadata["cases"].values())
    text = json.dumps(payload)
    for field in ("image_id", "base_image_id", "predicted_labels", "j_token_ids"):
        assert f'"{field}":' not in text


def test_build_exports_private_cases_separately_with_exact_prompt_and_stage_source(
    tmp_path: Path,
    aggregate: dict,
) -> None:
    research, followup = tmp_path / "research", tmp_path / "followup"
    research.mkdir()
    (research / "index.html").write_text("<html><style></style>Saved research viewer</html>")
    write_case_photos(followup)
    (followup / "index.html").write_text(evidence_html(case_payload(aggregate)))
    (followup / "assets/aggregate.json").write_text(json.dumps(aggregate))
    (followup / "demo-provenance.json").write_text(
        json.dumps(
            {
                "test_split_used": False,
                "aggregate_sha256": sha256_file(followup / "assets/aggregate.json"),
            }
        )
    )
    args = SimpleNamespace(
        research_report=research,
        followup_demo=followup,
        presentation_reports=RESULTS,
        steering_artifacts=tmp_path / "no-steering",
        restoration_artifacts=tmp_path / "no-restoration",
        jlens_artifacts=tmp_path / "no-text",
        dataset_root=tmp_path / "no-dataset",
        output=tmp_path / "unified",
    )
    build(args)
    html = (args.output / "index.html").read_text()
    match = re.search(
        r'<script type="application/json" id="workbench-data">(.*?)</script>', html, re.S
    )
    assert match
    portable = json.loads(match[1])
    assert "validation:synthetic-package-case" not in html
    assert "fixture-clean.jpg" not in html
    assert portable["presentation"]["metrics"]["restore_jspace"]["denominator"] == 48
    assert all(row["status"] == "schematic" for row in portable["presentation"]["cases"].values())
    private = json.loads(
        gzip.decompress((args.output / "assets/presentation-cases.json.gz").read_bytes())
    )
    for step, stage in (("hide", "regions"), ("restore", "restoration")):
        row = private["cases"][step]
        assert row["identity"] == "validation:synthetic-package-case"
        assert row["prompt"]["text"] == PROMPTS[row["prompt_id"]]
        assert row["prompt"]["is_excerpt"] is False
        assert row["source"]["manifest_sha256"] == aggregate["sources"][stage]["manifest_sha256"]
        assert "metrics" not in row and "exact_value" not in row and "denominator" not in row
        assert (args.output / "assets/followup" / row["images"]["clean"]).is_file()


@pytest.mark.parametrize("failure", ["missing", "traversal", "absolute", "remote", "symlink"])
def test_optional_case_photos_fail_closed_without_exposing_unsafe_references(
    tmp_path: Path,
    aggregate: dict,
    failure: str,
) -> None:
    assets = tmp_path / "followup"
    write_case_photos(assets)
    payload = case_payload(aggregate)
    row = payload["regions"][0]
    if failure == "missing":
        (assets / row["images"]["target_gray"]).unlink()
    elif failure == "traversal":
        row["images"]["target_gray"] = "../secret.jpg"
    elif failure == "absolute":
        row["images"]["target_gray"] = str(tmp_path / "secret.jpg")
    elif failure == "remote":
        row["images"]["target_gray"] = "https://example.invalid/photo.jpg"
    else:
        outside = tmp_path / "secret.jpg"
        outside.write_bytes(b"private outside file")
        target = assets / row["images"]["target_gray"]
        target.unlink()
        target.symlink_to(outside)
    cases = _case_metadata(aggregate, evidence_html(payload), assets)["cases"]
    for step in ("hide", "restore"):
        assert cases[step]["status"] == "schematic"
        assert "identity" not in cases[step] and "images" not in cases[step]


def test_optional_case_export_retains_exclusions_without_treating_them_as_zero_results(
    tmp_path: Path,
    aggregate: dict,
) -> None:
    write_case_photos(tmp_path)
    payload = case_payload(aggregate)
    row = payload["regions"][0]
    row["cells"]["closed_v1:control_gray"]["status"] = "ineligible"
    row["cells"]["closed_v2:jspace"]["norm_matching_eligible"] = False
    original = json.dumps(payload)
    cases = _case_metadata(aggregate, evidence_html(payload), tmp_path)["cases"]
    assert cases["hide"]["status"] == "schematic"
    assert cases["restore"]["status"] == "schematic"
    assert json.dumps(payload) == original
    assert "predicted_labels" not in json.dumps(cases)


@pytest.mark.parametrize(
    "text",
    [
        "<html>No optional case records</html>",
        '<script type="application/json" id="evidence">{broken</script>',
    ],
)
def test_missing_or_corrupt_optional_case_script_keeps_schematic_mode(
    tmp_path: Path,
    aggregate: dict,
    text: str,
) -> None:
    cases = _case_metadata(aggregate, text, tmp_path)["cases"]
    assert all(row["status"] == "schematic" for row in cases.values())


def test_read_case_uses_only_adjacent_saved_research_records_and_existing_photo(
    tmp_path: Path,
    aggregate: dict,
) -> None:
    assets = tmp_path / "site/assets/followup"
    write_case_photos(assets)
    payload = case_payload(aggregate)
    case = payload["restoration"][0]
    case["annotation_labels"] = ["lamp broken"]
    case["cells"]["closed_v1:clean"]["predicted_labels"] = ["scratch"]
    original = {
        "run_id": "baseline-20261001T212817Z-b3557c0e",
        "base_image_id": case["identity"],
        "image_id": case["identity"],
        "condition": "original",
        "prompt_id": "closed_v1",
        "split": "validation",
        "model_revision": aggregate["model_revision"],
        "processor_revision": aggregate["model_revision"],
        "parse_success": True,
        "true_labels": ["lamp broken"],
        "predicted_labels": ["scratch"],
        "generated_text": '{"labels": ["scratch"]}',
        "prepared_input_sha256": "original-input",
        "image_sha256": "original-photo",
    }
    research = assets.parent / "research"
    research.mkdir()
    path = research / "records.json.gz"
    path.write_bytes(gzip.compress(json.dumps([original]).encode()))
    result = _case_metadata(aggregate, evidence_html(payload), assets)["cases"]["read"]
    assert result["status"] == "recorded"
    assert result["records"]["clean"]["generated_text"] == original["generated_text"]
    assert result["blank_control"]["status"] == "Not measured"
    assert result["per_image_probe"]["value"] is None
    assert result["prompt"]["text"] == PROMPTS["closed_v1"]
    (assets / case["images"]["clean"]).unlink()
    assert (
        _case_metadata(aggregate, evidence_html(payload), assets)["cases"]["read"]["status"]
        == "schematic"
    )
    write_case_photos(assets)
    path.write_bytes(gzip.compress(b"broken optional records JSON"))
    assert (
        _case_metadata(aggregate, evidence_html(payload), assets)["cases"]["read"]["status"]
        == "schematic"
    )
    outside = tmp_path / "outside-records.json.gz"
    outside.write_bytes(gzip.compress(json.dumps([original]).encode()))
    path.unlink()
    path.symlink_to(outside)
    assert (
        _case_metadata(aggregate, evidence_html(payload), assets)["cases"]["read"]["status"]
        == "schematic"
    )
