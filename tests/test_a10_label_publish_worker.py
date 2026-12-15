"""Publication-only synthetic fixtures; no data, inference or cloud requests."""

from __future__ import annotations

import gzip
import importlib.util
import json
import tarfile
from pathlib import Path

import pytest


@pytest.fixture
def worker(tmp_path, monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location(
        "publication_test", directory / "chameleon_a10_label_publish_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPORTS", {name: 1 for name in module.REPORTS})
    return module


def setup(worker, tmp_path, monkeypatch):
    root = tmp_path
    base = root / "enrichment/label-audit"
    (base / "outputs").mkdir(parents=True)
    helper = base / "chameleon_a10_label_audit.py"
    helper.write_text("# synthetic reviewed code\n")
    monkeypatch.setattr(worker, "HELPER", worker.shared.digest(helper))
    prepared = root / "derived/prepared/manifest.json"
    prepared.parent.mkdir(parents=True)
    prepared.write_text("{}\n")
    cfg = {
        "study": worker.shared.STUDY,
        "role": "cpu_enrichment",
        "approved": True,
        "gpu_count": 0,
        "cpu_worker_count": 1,
        "vcpu_count": 16,
        "memory_gib": 32,
        "max_cpu_hours": 2,
        "max_service_units": 0.6,
        "cpu_service_units_per_hour": 0.3,
        "model_inference_allowed": False,
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "producer_source_sha256": worker.SOURCE,
        "config_sha256": worker.CONFIG,
        "helper_sha256": worker.HELPER,
        "export_caps": worker.EXPORT_CAPS,
        "authorization_source": "Approved original CPU publication repair",
        "lease_starts_at": "2026-11-13T17:43:00Z",
        "lease_ends_at": "2026-11-13T19:43:00Z",
        "token_expires_at": "2026-11-14T16:00:00Z",
        "token": "DO-NOT-EXPOSE",
        "image_endpoint": "https://images/v2",
        "lease_id": "original-cpu-lease",
        "root": str(root),
        "source_cpu_archive": {"id": "original-archive"},
        "prepared_manifest_sha256": worker.shared.digest(prepared),
    }
    manifest = {
        "study": cfg["study"],
        "role": "cpu_preparation",
        "status": "completed",
        "lease_id": cfg["lease_id"],
        "producer_source_sha256": worker.SOURCE,
        "config_sha256": worker.CONFIG,
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
        "derived_preservation": cfg["source_cpu_archive"],
        "gpu_count": 0,
        "model_inference_performed": False,
        "test_split_used": False,
    }
    manifest_path = root / "cpu-result-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cfg["source_cpu_manifest"] = {"id": "original-manifest", **worker.record(manifest_path)}
    status = {
        "completed": True,
        "error_type": None,
        "source_cpu_manifest": cfg["source_cpu_manifest"],
        "source_cpu_archive": cfg["source_cpu_archive"],
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
        "helper_sha256": worker.HELPER,
    }
    (base / "audit-status.json").write_text(json.dumps(status))
    aggregate = {
        "study": cfg["study"],
        "source_manifest": cfg["source_cpu_manifest"],
        "source_archive": cfg["source_cpu_archive"],
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
        "producer_source_sha256": worker.SOURCE,
        "config_sha256": worker.CONFIG,
        "model_inference_performed": False,
        "measurement_status": "derived from original saved predictions; no inference",
        "reports": {
            name: {"model_inference_performed": False, "tables": [{"count": 1}]}
            for name in worker.REPORTS
        },
        "padding": "x" * 4096,
    }
    aggregate_path = base / "outputs" / worker.AGGREGATE
    aggregate_path.write_text(json.dumps(aggregate))
    private = base / "outputs" / worker.PRIVATE
    with private.open("w") as stream:
        for report in worker.REPORTS:
            identity = "train:synthetic-private"
            stream.write(
                json.dumps(
                    {
                        "report": report,
                        "base_image_id": identity,
                        "prompts": [
                            {
                                "base_image_id": identity,
                                "prompt_id": prompt,
                                "label_audit": {"x": 1},
                            }
                            for prompt in ("closed_v1", "closed_v2")
                        ],
                    }
                )
                + "\n"
            )
    archive = base.parent / "label-audit-private-results.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for path in sorted(base.rglob("*")):
            if path.is_file():
                output.add(path, arcname="enrichment/" + str(path.relative_to(base)))
    cfg["existing_private_archive"] = {"id": "existing-private", **worker.record(archive)}
    calls = []

    class Images:
        def metadata(self, identity):
            calls.append(("metadata", identity))
            return {
                "vlm_study": cfg["study"],
                "vlm_lease_id": cfg["lease_id"],
                "vlm_kind": {
                    "original-manifest": "cpu-derived-manifest",
                    "existing-private": "cpu-label-audit-archive",
                }[identity],
            }

        def verify_metadata(self, meta, artifact):
            calls.append(("verify", artifact["id"]))

        def publish(self, path, kind):
            calls.append(("publish", kind))
            return {"id": kind, **worker.record(path)}

    return cfg, base, aggregate_path, Images(), calls


def test_existing_complete_outputs_only_are_published_compressed(worker, tmp_path, monkeypatch):
    cfg, base, source, images, calls = setup(worker, tmp_path, monkeypatch)
    original = source.read_bytes()
    manifest = worker.publish(cfg, images)
    assert manifest["private_archive"] == cfg["existing_private_archive"]
    assert manifest["publication_only"] and not manifest["scientific_measurements_recomputed"]
    assert manifest["aggregate_uncompressed"] == worker.record(source)
    assert manifest["files"] == [
        {"name": worker.AGGREGATE, "encoding": "gzip", **worker.record(source)}
    ]
    compressed = base.parent / "label-publication-repair" / (worker.AGGREGATE + ".gz")
    assert gzip.decompress(compressed.read_bytes()) == original == source.read_bytes()
    assert "DO-NOT-EXPOSE" not in json.dumps(manifest)
    assert "train:synthetic-private" not in json.dumps(manifest)
    assert [call for call in calls if call[0] == "publish"] == [
        ("publish", "cpu-label-repair-aggregate"),
        ("publish", "cpu-label-repair-manifest"),
    ]
    assert manifest["aggregate"]["bytes"] < len(original)


def test_changed_outputs_fail_archive_binding_before_publication(worker, tmp_path, monkeypatch):
    cfg, _, source, images, calls = setup(worker, tmp_path, monkeypatch)
    source.write_text("{}")
    with pytest.raises(ValueError, match="member size differs"):
        worker.publish(cfg, images)
    assert not any(call[0] == "publish" for call in calls)


def test_missing_original_private_archive_fails_closed(worker, tmp_path, monkeypatch):
    cfg, base, _, images, calls = setup(worker, tmp_path, monkeypatch)
    (base.parent / "label-audit-private-results.tar.gz").unlink()
    with pytest.raises(ValueError, match="preserved original bytes"):
        worker.publish(cfg, images)
    assert not any(call[0] == "publish" for call in calls)


def test_wrong_source_and_incomplete_cohort_rejected(worker, tmp_path, monkeypatch):
    cfg, _, source, _, _ = setup(worker, tmp_path, monkeypatch)
    changed = dict(cfg, prepared_manifest_sha256="wrong")
    with pytest.raises(ValueError, match="source/report"):
        worker.validate_outputs(changed, source)
    source.with_name(worker.PRIVATE).write_text("")
    with pytest.raises(ValueError, match="cardinality"):
        worker.validate_outputs(cfg, source)


def test_duplicate_private_rows_rejected_without_recomputation(worker, tmp_path, monkeypatch):
    cfg, _, source, _, _ = setup(worker, tmp_path, monkeypatch)
    private = source.with_name(worker.PRIVATE)
    private.write_text(private.read_text() * 2)
    with pytest.raises(ValueError, match="duplicated"):
        worker.validate_outputs(cfg, source)


def test_export_size_caps_are_independent_of_scientific_tolerances(worker, tmp_path, monkeypatch):
    cfg, _, source, images, calls = setup(worker, tmp_path, monkeypatch)
    monkeypatch.setattr(
        worker, "EXPORT_CAPS", {"compressed_bytes": 1, "uncompressed_bytes": 100000}
    )
    with pytest.raises(ValueError, match="compressed aggregate exceeds"):
        worker.publish(cfg, images)
    assert not any(call[0] == "publish" for call in calls)
    monkeypatch.setattr(worker, "EXPORT_CAPS", {"compressed_bytes": 10000, "uncompressed_bytes": 1})
    with pytest.raises(ValueError, match="uncompressed aggregate exceeds"):
        worker.validate_outputs(cfg, source)


def test_only_approved_original_lease_export_caps_allowed(worker, tmp_path, monkeypatch):
    cfg, _, _, _, _ = setup(worker, tmp_path, monkeypatch)
    worker.validate(cfg)
    cfg["export_caps"] = {"compressed_bytes": 1000000000, "uncompressed_bytes": 1000000000}
    with pytest.raises(ValueError, match="original-lease"):
        worker.validate(cfg)


def test_second_publication_attempt_is_rejected(worker, tmp_path, monkeypatch):
    cfg, _, _, images, calls = setup(worker, tmp_path, monkeypatch)
    worker.publish(cfg, images)
    before = list(calls)
    with pytest.raises(ValueError, match="single-attempt"):
        worker.publish(cfg, images)
    assert [call for call in calls[len(before) :] if call[0] == "publish"] == []
