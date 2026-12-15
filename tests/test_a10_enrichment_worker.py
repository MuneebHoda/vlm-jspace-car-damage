"""Synthetic original-lease enrichment; no network, models, data or compute resources."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest


@pytest.fixture
def worker(tmp_path, monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location(
        "a10_enrichment_test", directory / "chameleon_a10_enrichment_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "now", lambda: module.shared.utc("2026-11-13T19:00:00Z"))
    return module


def record(path, identity):
    content = path.read_bytes()
    return {
        "id": identity,
        "sha256": hashlib.sha256(content).hexdigest(),
        "sha512": hashlib.sha512(content).hexdigest(),
        "bytes": len(content),
    }


def config(worker, tmp_path):
    return {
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
        "authorization_source": "Approved original CPU lease postlude",
        "lease_starts_at": "2026-11-13T17:43:00Z",
        "lease_ends_at": "2026-11-13T19:43:00Z",
        "token_expires_at": "2026-11-14T16:00:00Z",
        "token": "DO-NOT-PUBLISH",
        "image_endpoint": "https://images/v2",
        "lease_id": "original-cpu-lease",
        "root": str(tmp_path),
    }


def artifacts(worker, tmp_path):
    cfg = config(worker, tmp_path)
    prepared = tmp_path / "derived/prepared/manifest.json"
    prepared.parent.mkdir(parents=True)
    prepared.write_text('{"synthetic":"prepared"}')
    cfg["prepared_manifest_sha256"] = worker.shared.digest(prepared)
    archive = tmp_path / "a10-cpu-derived-results.tar.gz"
    archive.write_bytes(b"synthetic-original-private-cpu-archive")
    cfg["source_cpu_archive"] = record(archive, "source-archive")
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
        "raw_artifact_downloads_allowed": False,
    }
    path = tmp_path / "cpu-result-manifest.json"
    path.write_text(json.dumps(manifest))
    cfg["source_cpu_manifest"] = record(path, "source-manifest")
    helper = tmp_path / "source-helper.py"
    helper.write_text("# synthetic code only\n")
    cfg["label_code"] = record(helper, "label-code")
    cfg["helper_sha256"] = cfg["label_code"]["sha256"]
    calls = []

    class Images:
        def metadata(self, identity):
            kind = {
                "source-manifest": "cpu-derived-manifest",
                "source-archive": "cpu-derived-archive",
                "label-code": "label-audit-code",
            }[identity]
            return {"vlm_study": cfg["study"], "vlm_kind": kind, "vlm_lease_id": cfg["lease_id"]}

        def verify_metadata(self, meta, rec):
            calls.append(("metadata", rec["id"]))

        def fetch(self, rec, destination):
            assert rec["id"] == "label-code"
            calls.append(("fetch-code", rec["id"]))
            destination.write_bytes(helper.read_bytes())

        def publish(self, path, kind):
            calls.append(("publish", kind))
            return record(path, kind)

    return cfg, Images(), calls


@pytest.mark.parametrize(
    "key,value",
    [
        ("gpu_count", 1),
        ("max_cpu_hours", 3),
        ("max_service_units", 0.7),
        ("model_inference_allowed", True),
    ],
)
def test_only_original_cpu_ceiling_and_no_inference_allowed(worker, tmp_path, key, value):
    cfg = config(worker, tmp_path)
    worker.validate(cfg)
    cfg[key] = value
    with pytest.raises(ValueError, match="original finite CPU"):
        worker.validate(cfg)


def test_work_and_publication_cutoffs_use_original_lease(worker, tmp_path):
    cfg = config(worker, tmp_path)
    assert worker.remaining(cfg) == 38 * 60
    assert worker.remaining(cfg, preservation=True) == 42.5 * 60
    cfg["lease_ends_at"] = (worker.now() + timedelta(minutes=4)).isoformat()
    assert worker.remaining(cfg) < 0 < worker.remaining(cfg, preservation=True)


def test_original_archive_and_manifest_verified_in_place_without_fetch(worker, tmp_path):
    cfg, images, calls = artifacts(worker, tmp_path)
    manifest, archive = worker.inputs(cfg, tmp_path, images)
    assert (
        manifest.name == "cpu-result-manifest.json"
        and archive.name == "a10-cpu-derived-results.tar.gz"
    )
    assert all(call[0] == "metadata" for call in calls)
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="CPU bytes differ"):
        worker.inputs(cfg, tmp_path, images)


def test_pipeline_fetches_only_code_and_uses_existing_offline_cpu_environment(
    worker, tmp_path, monkeypatch
):
    cfg, images, calls = artifacts(worker, tmp_path)
    base = tmp_path / "enrichment/label-audit"
    base.mkdir(parents=True)
    code = tmp_path / "code/source"
    code.mkdir(parents=True)
    monkeypatch.setattr(worker, "verify_source", lambda root: code)
    invocations = []

    def run(argv, **kwargs):
        invocations.append((argv, kwargs))
        out = Path(argv[argv.index("--output") + 1])
        out.mkdir()
        (out / worker.AGGREGATE).write_text('{"safe_count":4}')
        (out / "label-audit-perphoto-private.jsonl").write_text('{"private":"synthetic-photo"}\n')
        return Obj(returncode=0)

    monkeypatch.setattr(worker.subprocess, "run", run)
    worker.pipeline(cfg, tmp_path, base, images)
    assert [call for call in calls if call[0] == "fetch-code"] == [("fetch-code", "label-code")]
    argv, kwargs = invocations[0]
    assert argv[0] == str(tmp_path / "environment/bin/python")
    assert "--archive" in argv and "--manifest" in argv and "--config" in argv
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert kwargs["env"]["HF_HUB_OFFLINE"] == "1" and kwargs["timeout"] <= worker.remaining(cfg)
    assert "DO-NOT-PUBLISH" not in " ".join(argv)


def test_preservation_publishes_private_outputs_before_only_safe_json(worker, tmp_path):
    cfg, images, calls = artifacts(worker, tmp_path)
    base = tmp_path / "enrichment/label-audit"
    (base / "outputs").mkdir(parents=True)
    (base / "outputs" / worker.AGGREGATE).write_text('{"safe_count":4}')
    (base / "outputs/label-audit-perphoto-private.jsonl").write_text(
        '{"private":"synthetic-photo"}\n'
    )
    (base / "helper-private.log").write_text("private log DO-NOT-PUBLISH")
    manifest = worker.preserve(cfg, base, images, completed=True, error_type=None)
    assert [call for call in calls if call[0] == "publish"] == [
        ("publish", "cpu-label-audit-archive"),
        ("publish", "cpu-label-audit-aggregate"),
        ("publish", "cpu-label-audit-manifest"),
    ]
    assert (
        manifest["model_inference_performed"] is False
        and manifest["additional_lease_created"] is False
    )
    assert manifest["source_cpu_archive"] == cfg["source_cpu_archive"]
    assert [f["name"] for f in manifest["files"]] == [worker.AGGREGATE]
    assert "synthetic-photo" not in json.dumps(manifest) and "DO-NOT-PUBLISH" not in json.dumps(
        manifest
    )
    import tarfile

    with tarfile.open(base.parent / "label-audit-private-results.tar.gz") as archive:
        stream = archive.extractfile("enrichment/helper-private.log")
        assert b"DO-NOT-PUBLISH" not in stream.read()


def test_partial_audit_preserves_attempt_without_a_false_aggregate(worker, tmp_path):
    cfg, images, calls = artifacts(worker, tmp_path)
    base = tmp_path / "enrichment/label-audit"
    base.mkdir(parents=True)
    manifest = worker.preserve(cfg, base, images, completed=False, error_type="TimeoutError")
    assert manifest["status"] == "partial" and manifest["aggregate"] is None
    assert [call for call in calls if call[0] == "publish"] == [
        ("publish", "cpu-label-audit-archive"),
        ("publish", "cpu-label-audit-manifest"),
    ]


def test_frozen_source_files_are_verified_without_importing_scientific_code(
    worker, tmp_path, monkeypatch
):
    code = tmp_path / "code/source"
    (code / ".git").mkdir(parents=True)
    (code / ".git/index").write_bytes(b"synthetic index")
    (code / "synthetic.py").write_text("# synthetic source\n")
    files = {"synthetic.py": worker.shared.digest(code / "synthetic.py")}
    source = hashlib.sha256(
        json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(worker, "SOURCE", source)
    (code / "SOURCE_FREEZE.json").write_text(
        json.dumps(
            {"files": files, "producer_source_sha256": source, "config_sha256": worker.CONFIG}
        )
    )
    assert worker.verify_source(tmp_path) == code
    (code / "synthetic.py").write_text("changed")
    with pytest.raises(ValueError, match="source file changed"):
        worker.verify_source(tmp_path)
