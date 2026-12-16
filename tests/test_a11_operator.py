"""CPU checks of A11 resource bounds and private-export boundaries; no cloud."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/chameleon_a11.py"
SPEC = importlib.util.spec_from_file_location("a11_operator_test", PATH)
assert SPEC and SPEC.loader
op = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(op)
START = datetime(2026, 11, 21, 4, 23, tzinfo=UTC)


def host() -> dict[str, Any]:
    return {"reservable": True, "disabled": False, "vcpus": 96, "memory_mb": 500000}


def allocation(start: datetime, end: datetime, cpus: int = 48) -> dict[str, Any]:
    return {
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "usage": {"vcpus": cpus, "memory_mb": 250000},
    }


def test_boundary_capacity_checks_whole_window() -> None:
    end = START + timedelta(hours=1)
    rows = [
        allocation(START - timedelta(minutes=10), START + timedelta(minutes=40)),
        allocation(START + timedelta(minutes=30), end + timedelta(minutes=10)),
    ]
    assert not op.free_window(host(), rows, START, end, 48, 250000)
    rows[1]["start_date"] = rows[0]["end_date"]
    assert op.free_window(host(), rows, START, end, 48, 250000)


@pytest.mark.parametrize("key,value", [("disabled", True), ("reservable", False)])
def test_unreservable_host_rejected(key: str, value: bool) -> None:
    h = host()
    h[key] = value
    assert not op.free_window(h, [], START, START + timedelta(hours=1), 48, 250000)


def test_unknown_usage_fails_closed() -> None:
    row = allocation(START, START + timedelta(hours=1))
    row["usage"].pop("vcpus")
    assert not op.free_window(host(), [row], START, START + timedelta(hours=1), 48, 250000)


def test_endpoint_half_open_overlap() -> None:
    assert not op.overlap(
        START, START + timedelta(hours=1), (START + timedelta(hours=1), START + timedelta(hours=2))
    )


def test_reservation_is_one_hour_one_gpu_and_does_not_modify_a10(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(op, "ROOT", tmp_path)
    monkeypatch.setattr(op, "now", lambda: START - timedelta(hours=2))
    monkeypatch.setattr(op, "verify_stage", lambda: {})
    monkeypatch.setattr(op, "connection", lambda: (object(), "images", "leases"))
    calls = []
    a10 = {
        "name": "vlm-a10",
        "status": "PENDING",
        "start_date": (START - timedelta(hours=5)).isoformat(),
        "end_date": (START - timedelta(minutes=16)).isoformat(),
    }

    def request(*args: Any) -> dict[str, Any]:
        calls.append(args)
        if args[2] == "GET":
            return {"leases": [a10]}
        return {"lease": {**args[4], "id": "owned-a11", "status": "PENDING"}}

    monkeypatch.setattr(op, "request", request)
    result = op.reserve(START)
    assert result["name"] == op.NAME
    body = calls[-1][4]
    assert op.date(body["end_date"]) - op.date(body["start_date"]) == timedelta(hours=1)
    assert body["reservations"][0]["amount"] == 1
    assert [x[2] for x in calls] == ["GET", "POST"]
    assert json.loads((tmp_path / "reservation-intent.json").read_text()) == body


def test_no_duplicate_after_ambiguous_intent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(op, "ROOT", tmp_path)
    op.save("reservation-intent.json", {})
    monkeypatch.setattr(op, "verify_stage", lambda: {})
    monkeypatch.setattr(op, "connection", lambda: (object(), "images", "leases"))
    monkeypatch.setattr(op, "request", lambda *args: {"leases": []})
    with pytest.raises(RuntimeError, match="unresolved"):
        op.reserve(START)


def test_raw_or_large_download_rejected_before_network() -> None:
    with pytest.raises(ValueError, match="export limit"):
        op.small(SimpleNamespace(), "endpoint", {"bytes": 1025}, 1024, kind="aggregate-bundle")
    with pytest.raises(ValueError, match="only result-manifest"):
        op.small(SimpleNamespace(), "endpoint", {"bytes": 10}, 1024, kind="raw-archive")


def test_cloudinit_finite_outbound_worker_no_new_credential(monkeypatch, tmp_path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("chameleon_a11_worker.py", "chameleon_a10_worker.py"):
        (scripts / name).write_text("# synthetic worker\n")
    monkeypatch.setattr(op, "REPO", tmp_path)
    cfg = {"lease_ends_at": (START + timedelta(hours=1)).isoformat()}
    decoded = base64.b64decode(op.cloudinit(cfg)).decode()
    document = json.loads(decoded.split("\n", 1)[1])
    assert len(document["write_files"]) == 3
    commands = document["runcmd"]
    assert any("a11-hard-stop" in json.dumps(c) for c in commands)
    assert any("a11-poweroff" in json.dumps(c) for c in commands)
    assert "application_credentials" not in decoded
    assert "ssh.socket ssh.service" in commands[0][-1]


def test_supervisor_before_window_does_not_access_cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(op, "ROOT", tmp_path)
    op.save(
        "lease.json",
        {"start_date": START.isoformat(), "end_date": (START + timedelta(hours=1)).isoformat()},
    )
    monkeypatch.setattr(op, "verify_stage", lambda: {})
    monkeypatch.setattr(op, "now", lambda: START - timedelta(hours=1))
    assert op.supervise()["status"] == "waiting"


def test_reservation_lock_prevents_concurrent_post(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(op, "ROOT", tmp_path)
    monkeypatch.setattr(op, "verify_stage", lambda: pytest.fail("lock must precede any cloud use"))
    with (tmp_path / "reservation.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="single-reservation lock"):
            op.reserve(START)


def test_frozen_source_digest_is_recomputed_from_member_digests(monkeypatch, tmp_path) -> None:
    repo = tmp_path / "repo"
    private = tmp_path / "private"
    private.mkdir()
    manifest_path = repo / "results/experiment-a11-spatial-selectivity-v1/source-freeze.json"
    manifest_path.parent.mkdir(parents=True)
    (repo / "source.py").write_text("original\n")
    config = repo / op.CONFIG
    config.parent.mkdir(parents=True)
    config.write_text("{}")
    files = {
        name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
        for name in ("source.py", op.CONFIG)
    }
    canonical = json.dumps(
        files, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    source_sha = hashlib.sha256(canonical).hexdigest()
    manifest = {"files": files, "source_sha256": source_sha}
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(op, "REPO", repo)
    monkeypatch.setattr(op, "ROOT", private)
    staged = {"source_sha256": source_sha, "config_sha256": files[op.CONFIG]}
    op.save("staged.json", staged)
    op.save(
        "approval.json",
        {
            "authorization_source": "User: Implement it and schedukt it on the GPU",
            "max_hours": 1,
            "max_service_units": 4,
        },
    )
    assert op.verify_stage() == staged
    # Changing a source and its listed checksum must not retain the old top-level binding.
    (repo / "source.py").write_text("changed\n")
    manifest["files"]["source.py"] = hashlib.sha256((repo / "source.py").read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="source binding"):
        op.verify_stage()


def test_completed_preservation_requires_both_scientific_analysis_and_typed_copies() -> None:
    calls = []
    verifier = SimpleNamespace(verify_image=lambda conn, record, **kw: calls.append((record, kw)))
    manifest = {
        "status": "completed",
        "scientific_workload_completed": True,
        "analysis_completed": True,
        "raw_preservation": {"id": "raw"},
        "audited_preservation": {"id": "audited"},
    }
    op.verified_preservation(object(), manifest, verifier)
    assert calls == [
        ({"id": "raw"}, {"kind": "raw-archive"}),
        ({"id": "audited"}, {"kind": "audited-archive"}),
    ]
    for key in ("scientific_workload_completed", "analysis_completed", "audited_preservation"):
        with pytest.raises(ValueError, match="completed A11"):
            op.verified_preservation(object(), {**manifest, key: None}, verifier)
    with pytest.raises(ValueError, match="raw preservation"):
        op.verified_preservation(object(), {**manifest, "raw_preservation": None}, verifier)
    with pytest.raises(ValueError, match="final private"):
        op.verified_preservation(object(), {"status": "partial", "raw_preservation": {}}, verifier)


def test_exact_artifact_kind_verified_before_any_download(monkeypatch) -> None:
    kinds = []

    def reject(conn, record, *, kind):
        kinds.append(kind)
        raise ValueError("wrong study/lease/kind")

    monkeypatch.setattr(op, "transport", lambda: SimpleNamespace(verify_image=reject))
    with pytest.raises(ValueError, match="wrong study"):
        op.small(object(), "endpoint", {"bytes": 10}, 1024, kind="aggregate-bundle")
    assert kinds == ["aggregate-bundle"]


def test_launch_rechecks_new_other_lease_before_creating_any_resource(monkeypatch, tmp_path):
    monkeypatch.setattr(op, "ROOT", tmp_path)
    monkeypatch.setattr(op, "now", lambda: START + timedelta(minutes=1))
    monkeypatch.setattr(op, "verify_stage", lambda: {})
    lease = {
        "id": "a11",
        "name": op.NAME,
        "status": "ACTIVE",
        "start_date": START.isoformat(),
        "end_date": (START + timedelta(hours=1)).isoformat(),
    }
    op.save("lease.json", lease)
    conn = SimpleNamespace(compute=SimpleNamespace(servers=lambda: []))
    monkeypatch.setattr(op, "connection", lambda: (conn, "images", "leases"))
    monkeypatch.setattr(op, "transport", lambda: SimpleNamespace())
    other = {**lease, "id": "a10", "name": "preserved-a10"}
    monkeypatch.setattr(
        op,
        "request",
        lambda *a: {"lease": lease} if a[3] == "/leases/a11" else {"leases": [lease, other]},
    )
    with pytest.raises(ValueError, match="another project lease now overlaps"):
        op.launch()
    assert not (tmp_path / "launch-intent.json").exists()
