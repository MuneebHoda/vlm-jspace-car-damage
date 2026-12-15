"""Exact collateral accounting from synthetic saved labels; no model or dataset."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "label_audit", Path(__file__).resolve().parents[1] / "scripts/chameleon_a10_label_audit.py"
)
assert SPEC and SPEC.loader
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def parsed(labels, *, valid=True, status="completed"):
    return {"predicted_labels": labels if valid else None, "parse_valid": valid, "status": status}


def row(identity="train:synthetic-a", prompt="closed_v1", *, eligible=True):
    return {
        "base_image_id": identity,
        "prompt_id": prompt,
        "focal_class": "lamp broken",
        "true_labels": ["lamp broken", "scratch"],
        "conditional_eligible": eligible,
        "baseline_stratum": "clean_positive_masked_negative"
        if eligible
        else "clean_negative_masked_negative",
        "native_stratum": "native_failure",
        "references": {
            "clean": parsed(
                ["lamp broken", "scratch", "dent", "crack"] if eligible else ["scratch"]
            ),
            "masked": parsed(["scratch", "dent", "tire flat"]),
        },
        "methods": {
            "native": parsed(["scratch"]),
            "j": parsed(["lamp broken", "dent", "crack", "tire flat", "glass shatter"]),
        },
    }


def photos(rows):
    groups = {}
    for item in rows:
        groups.setdefault(item["base_image_id"], []).append(item)
    return [{"base_image_id": identity, "prompts": prompts} for identity, prompts in groups.items()]


def table(result, method="j", stratum="all", focal="all"):
    return next(
        r
        for r in result["tables"]
        if (r["condition"], r["stratum"], r["class"]) == (method, stratum, focal)
    )


def test_new_to_neither_and_either_both_and_exact_joint_losses():
    result = audit.outcome(row(), "j")
    assert result["label_sets"] == {
        "correct_other_label_losses": ["scratch"],
        "new_neither_label_instances": ["glass shatter"],
        "already_either_label_instances": ["crack", "dent", "tire flat"],
        "already_both_label_instances": ["dent"],
    }
    assert result["values"]["recovery_with_correct_other_loss"] == 1
    assert result["values"]["recovery_without_correct_other_loss"] == 0
    assert result["values"]["already_either_label_instances"] == 3
    assert result["values"]["already_both_label_instances"] == 1
    assert result["per_label"]["glass shatter"]["new_neither_label_instances"] == 1
    assert "lamp broken" not in result["per_label"]


def test_complete_recovery_without_other_loss_or_new_neither_is_separate():
    item = row()
    item["methods"]["j"] = parsed(["lamp broken", "scratch", "dent"])
    values = audit.outcome(item, "j")["values"]
    assert values["recovery_without_correct_other_loss"] == 1
    assert values["recovery_with_correct_other_loss"] == 0
    assert values["recovery_without_loss_or_new_neither"] == 1


@pytest.mark.parametrize(
    "kind", ["missing_method", "invalid_method", "invalid_clean", "invalid_masked"]
)
def test_unknown_collateral_is_never_replaced_with_zero(kind):
    item = row()
    if kind == "missing_method":
        del item["methods"]["j"]
    elif kind == "invalid_method":
        item["methods"]["j"] = parsed([], valid=False)
    else:
        item["references"][kind.removeprefix("invalid_")] = parsed([], valid=False)
        item["conditional_eligible"] = False
    values = audit.outcome(item, "j")["values"]
    assert values["new_neither_label_instances"] is None
    assert values["already_either_label_instances"] is None
    if kind != "invalid_masked":
        assert values["correct_other_label_losses"] is None


def test_photo_weighting_unknown_counts_all_strata_and_safe_aggregate():
    rows = [
        row(identity, prompt)
        for identity in ("train:a", "train:b")
        for prompt in ("closed_v1", "closed_v2")
    ]
    rows[1] = row("train:a", "closed_v2", eligible=False)
    for item in rows[2:]:
        item["methods"]["j"] = parsed(["scratch"])
    result, private = audit.audit_photographs(photos(rows), reference_policy="original")
    summary = table(result, stratum="conditional_eligible")
    assert summary["counts"]["conditional_eligible_pairs"] == 3
    assert summary["counts"]["recovery"] == 1
    assert summary["counts"]["recovery_with_correct_other_loss"] == 1
    assert summary["metrics"]["recovery"]["mean"] == 0.5
    assert summary["metrics"]["recovery"]["photos"] == 2
    assert any(r["stratum"] == "native_failure" for r in result["tables"])
    assert "train:a" not in json.dumps(result)
    assert private[0]["base_image_id"] == "train:a"
    rows[0]["methods"]["j"] = parsed([], valid=False)
    result, _ = audit.audit_photographs(photos(rows), reference_policy="original")
    summary = table(result, stratum="conditional_eligible")
    assert summary["counts"]["recovery_unknown_pairs"] == 1
    assert summary["metrics"]["recovery"]["unknown_photos"] == 1
    assert summary["metrics"]["recovery"]["photos"] == 1


def test_cross_study_keeps_original_shared_a8_references():
    item = row()
    item["methods"]["a9:clean"] = parsed(["scratch", "glass shatter"])
    item["methods"]["a9:jspace_ols_k25"] = parsed(["lamp broken", "scratch", "glass shatter"])
    result = audit.outcome(item, "a9:jspace_ols_k25")
    assert result["values"]["new_neither_label_instances"] == 1
    assert result["values"]["recovery_without_correct_other_loss"] == 1


def record(path, identity):
    return {
        "id": identity,
        "sha256": audit.digest(path, "sha256"),
        "sha512": audit.digest(path, "sha512"),
        "bytes": path.stat().st_size,
    }


@pytest.fixture
def archive_inputs(tmp_path, monkeypatch):
    reports = {name: 1 for name in audit.REPORTS}
    monkeypatch.setattr(audit, "REPORTS", reports)
    monkeypatch.setattr(audit, "remote_only", lambda: None)
    source = tmp_path / "source"
    source.mkdir()
    with tarfile.open(tmp_path / "derived.tar.gz", "w:gz") as archive:
        for name in reports:
            path = source / f"{name}.jsonl"
            path.write_text(json.dumps(photos([row(), row(prompt="closed_v2")])[0]) + "\n")
            archive.add(path, arcname=f"derived/saved-record-join/{name}-perphoto-private.jsonl")
    archive = tmp_path / "derived.tar.gz"
    archive_record = record(archive, "original-archive")
    manifest = {
        "study": audit.STUDY,
        "role": "cpu_preparation",
        "status": "completed",
        "producer_source_sha256": audit.SOURCE,
        "config_sha256": audit.CONFIG,
        "model_inference_performed": False,
        "raw_artifact_downloads_allowed": False,
        "gpu_count": 0,
        "test_split_used": False,
        "prepared_manifest_sha256": "e" * 64,
        "derived_preservation": archive_record,
        "files": [
            {"name": f"{name}-aggregate.{ext}"} for name in reports for ext in ("json", "svg")
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cfg = {
        "study": audit.STUDY,
        "role": "cpu_preparation",
        "producer_source_sha256": audit.SOURCE,
        "config_sha256": audit.CONFIG,
        "manifest": record(manifest_path, "original-manifest"),
        "archive": archive_record,
        "prepared_manifest_sha256": "e" * 64,
    }
    return cfg, manifest_path, archive, tmp_path / "new-audit"


def test_archive_streams_only_four_saved_jsonls_and_preserves_original_bytes(archive_inputs):
    cfg, manifest, archive, output = archive_inputs
    before = hashlib.sha256(archive.read_bytes()).hexdigest()
    audit.audit_archive(cfg, manifest, archive, output)
    result = json.loads((output / "label-audit-aggregate.json").read_text())
    assert set(result["reports"]) == set(audit.REPORTS)
    assert (
        result["reports"]["a8-a9-matched"]["reference_policy"] == "cross-study: A8 baseline shared"
    )
    assert result["model_inference_performed"] is False
    assert "train:synthetic" not in json.dumps(result)
    assert len((output / "label-audit-perphoto-private.jsonl").read_text().splitlines()) == 4
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="separate new"):
        audit.audit_archive(cfg, manifest, archive, output)


def test_archive_or_manifest_hash_tampering_stops_before_output(archive_inputs):
    cfg, manifest, archive, output = archive_inputs
    altered = copy.deepcopy(cfg)
    altered["archive"]["sha512"] = "0" * 128
    with pytest.raises(ValueError):
        audit.audit_archive(altered, manifest, archive, output)
    assert not output.exists()
    manifest.write_text("changed manifest")
    with pytest.raises(ValueError, match="bytes differ"):
        audit.audit_archive(cfg, manifest, archive, output)


def test_remote_guard_runs_before_any_private_read(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.platform, "system", lambda: "Darwin")
    with pytest.raises(RuntimeError, match="Chameleon"):
        audit.audit_archive({}, tmp_path / "absent", tmp_path / "absent", tmp_path / "new")
