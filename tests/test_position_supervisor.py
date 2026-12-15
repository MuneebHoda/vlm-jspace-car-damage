"""Remote control tests; run with the separate Chameleon SDK environment."""

from __future__ import annotations

import copy
import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("openstack")


@pytest.fixture
def controller(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/chameleon_a9_supervisor.py"
    spec = importlib.util.spec_from_file_location("a9_supervisor_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "CONTROL", tmp_path / "control")
    module.CONTROL.mkdir()
    monkeypatch.setattr(module, "event", lambda *a, **k: None)
    return module


def state(controller, attempts, monkeypatch):
    values = {"attempts.json": attempts, "staged.json": {"producer": "test"}}
    monkeypatch.setattr(
        controller, "read", lambda name, default=None: copy.deepcopy(values.get(name, default))
    )
    monkeypatch.setattr(
        controller,
        "save",
        lambda name, value: values.__setitem__(name, copy.deepcopy(value)) or value,
    )
    return values


def test_successful_renewal_keeps_the_scientific_run_alive(controller, monkeypatch):
    now = datetime.now(UTC)
    lease = {
        "id": "lease",
        "start_date": (now - timedelta(hours=3)).isoformat(),
        "end_date": (now + timedelta(hours=1)).isoformat(),
    }
    attempt = {
        "server_id": "gpu",
        "volume_id": "owned-volume",
        "lease": lease,
        "extensions": [],
        "job_image_id": "job",
    }
    values = state(controller, [attempt], monkeypatch)
    compute = SimpleNamespace(
        find_server=lambda *a, **k: SimpleNamespace(id="gpu"),
        get_server_console_output=lambda *a, **k: {"output": ""},
    )
    monkeypatch.setattr(controller, "connection", lambda: SimpleNamespace(compute=compute))
    calls = []

    def api(method, path, body=None):
        calls.append((method, path))
        return {"lease": {**lease, "end_date": body["end_date"]} if method == "PUT" else lease}

    monkeypatch.setattr(controller, "reservation", api)
    assert controller.monitor(attempt) is None
    assert any(method == "PUT" for method, _ in calls)
    assert len(values["attempts.json"][0]["extensions"]) == 1
    assert not values.get("scientific-error.json")


def test_failed_renewal_preserves_the_run_instead_of_aborting(controller, monkeypatch):
    now = datetime.now(UTC)
    lease = {
        "id": "lease",
        "start_date": (now - timedelta(hours=3)).isoformat(),
        "end_date": (now + timedelta(hours=1)).isoformat(),
    }
    attempt = {
        "server_id": "gpu",
        "volume_id": "volume",
        "lease": lease,
        "extensions": [],
        "job_image_id": "job",
    }
    values = state(controller, [attempt], monkeypatch)
    monkeypatch.setattr(
        controller,
        "connection",
        lambda: SimpleNamespace(
            compute=SimpleNamespace(
                find_server=lambda *a, **k: SimpleNamespace(id="gpu"),
                get_server_console_output=lambda *a, **k: {"output": ""},
            )
        ),
    )

    def api(method, path, body=None):
        if method == "PUT":
            response = controller.requests.Response()
            response.status_code = 400
            raise controller.requests.HTTPError(response=response)
        return {"lease": lease}

    monkeypatch.setattr(controller, "reservation", api)
    assert controller.monitor(attempt) is None
    assert not values.get("scientific-error.json")
    assert values["attempts.json"][0]["volume_id"] == "volume"


def test_provider_loss_retains_volume_and_advances_to_sequential_resume(controller, monkeypatch):
    attempt = {"server_id": "gone", "volume_id": "retained", "lease": {"id": "lease"}, "number": 1}
    values = state(controller, [attempt], monkeypatch)
    monkeypatch.setattr(
        controller,
        "connection",
        lambda: SimpleNamespace(compute=SimpleNamespace(find_server=lambda *a, **k: None)),
    )
    calls = []
    monkeypatch.setattr(controller, "reservation", lambda *args: calls.append(args))
    controller.monitor(attempt)
    assert values["attempts.json"][0]["volume_id"] == "retained"
    assert values["attempts.json"][0]["lease_ended"]
    assert calls == [("DELETE", "/leases/lease")]


@pytest.mark.parametrize("status", ["ERROR", "TERMINATED"])
def test_terminal_lease_with_live_worker_never_reserves_replacement(
    controller, monkeypatch, status
):
    lease = {"id": "lease", "status": status}
    attempt = {"server_id": "gpu", "volume_id": "retained", "lease": lease, "number": 1}
    values = state(controller, [attempt], monkeypatch)
    monkeypatch.setattr(
        controller,
        "connection",
        lambda: SimpleNamespace(compute=SimpleNamespace(find_server=lambda *a, **k: object())),
    )
    calls = []

    def api(method, path, body=None):
        calls.append((method, path))
        assert method == "GET" and path == "/leases/lease"
        return {"lease": lease}

    monkeypatch.setattr(controller, "reservation", api)
    assert controller.acquire_lease()["server_id"] == "gpu"
    assert len(values["attempts.json"]) == 1
    assert not values["attempts.json"][0].get("lease_ended")
    assert calls == [("GET", "/leases/lease")]


def test_ended_lease_with_live_worker_blocks_new_reservation(controller, monkeypatch):
    attempt = {"server_id": "gpu", "lease": {"id": "lease"}, "lease_ended": True}
    state(controller, [attempt], monkeypatch)
    monkeypatch.setattr(
        controller,
        "connection",
        lambda: SimpleNamespace(compute=SimpleNamespace(find_server=lambda *a, **k: object())),
    )
    monkeypatch.setattr(
        controller, "reservation", lambda *a, **k: pytest.fail("must not reserve another GPU")
    )
    with pytest.raises(RuntimeError, match="replacement reservation blocked"):
        controller.acquire_lease()


def test_error_lease_is_monitored_without_another_extension(controller, monkeypatch):
    lease = {"id": "lease", "status": "ERROR"}
    attempt = {"server_id": "gpu", "volume_id": "retained", "lease": lease, "job_image_id": "job"}
    state(controller, [attempt], monkeypatch)
    monkeypatch.setattr(
        controller,
        "connection",
        lambda: SimpleNamespace(
            compute=SimpleNamespace(
                find_server=lambda *a, **k: object(),
                get_server_console_output=lambda *a, **k: {"output": ""},
            )
        ),
    )

    def api(method, path, body=None):
        assert method == "GET" and path == "/leases/lease"
        return {"lease": lease}

    monkeypatch.setattr(controller, "reservation", api)
    assert controller.monitor(attempt) is None


def test_cleanup_is_idempotent_and_only_uses_owned_ids(controller, monkeypatch):
    attempt = {
        "server_id": "owned-server",
        "volume_id": "owned-volume",
        "security_group_id": "owned-sg",
        "lease": {"id": "owned-lease"},
    }
    values = state(controller, [attempt], monkeypatch)
    alive = {"server": True, "volume": True}
    deleted = []
    server = SimpleNamespace(metadata={"vlm_study": controller.STUDY, "a9_role": "gpu"})
    volume = SimpleNamespace(size=200, attachments=[])
    compute = SimpleNamespace(
        find_server=lambda *a, **k: server if alive["server"] else None,
        delete_server=lambda *a, **k: (
            deleted.append("server"),
            alive.__setitem__("server", False),
        ),
        wait_for_delete=lambda *a, **k: None,
    )
    storage = SimpleNamespace(
        find_volume=lambda *a, **k: volume if alive["volume"] else None,
        delete_volume=lambda *a, **k: (
            deleted.append("volume"),
            alive.__setitem__("volume", False),
        ),
    )
    monkeypatch.setattr(
        controller,
        "connection",
        lambda: SimpleNamespace(
            compute=compute,
            block_storage=storage,
            network=SimpleNamespace(
                delete_security_group=lambda identity, **k: deleted.append(identity)
            ),
        ),
    )
    monkeypatch.setattr(controller, "reservation", lambda method, path: deleted.append(path))
    controller.release_gpu(delete_volumes=True)
    controller.release_gpu(delete_volumes=True)
    assert (
        deleted.count("server")
        == deleted.count("volume")
        == deleted.count("/leases/owned-lease")
        == 1
    )
    assert values["attempts.json"][0]["lease_ended"]


def test_cleanup_rejects_a_server_outside_the_study(controller, monkeypatch):
    attempt = {"server_id": "other", "lease": {"id": "lease"}}
    state(controller, [attempt], monkeypatch)
    compute = SimpleNamespace(
        find_server=lambda *a, **k: SimpleNamespace(metadata={"vlm_study": "other-study"})
    )
    monkeypatch.setattr(controller, "connection", lambda: SimpleNamespace(compute=compute))
    with pytest.raises(AssertionError):
        controller.release_gpu()


def test_long_scientific_subprocess_has_no_timeout(controller, monkeypatch):
    calls = []
    monkeypatch.setattr(controller.subprocess, "run", lambda *a, **k: calls.append((a, k)))
    controller.science("--synthetic-long-phase")
    assert len(calls) == 1 and "timeout" not in calls[0][1]


def test_stale_provider_deadline_does_not_stop_scientific_work(controller, monkeypatch):
    now = datetime.now(UTC)
    lease = {
        "id": "lease",
        "start_date": (now - timedelta(hours=5)).isoformat(),
        "end_date": (now - timedelta(hours=1)).isoformat(),
    }
    attempt = {"server_id": "gpu", "volume_id": "owned", "lease": lease, "job_image_id": "job"}
    values = state(controller, [attempt], monkeypatch)
    compute = SimpleNamespace(
        find_server=lambda *a, **k: SimpleNamespace(id="gpu"),
        get_server_console_output=lambda *a, **k: {"output": ""},
    )
    monkeypatch.setattr(controller, "connection", lambda: SimpleNamespace(compute=compute))
    calls = []
    monkeypatch.setattr(controller, "reservation", lambda *a: calls.append(a) or {"lease": lease})
    assert controller.monitor(attempt) is None
    assert all(method == "GET" for method, *_ in calls)
    assert not values.get("scientific-error.json")


@pytest.mark.parametrize(
    "kind,name,size",
    [
        ("gpu-raw", "aggregate.json", 100),
        ("public-file", "states.pt", 100),
        ("public-file", "aggregate.json", 11 * 1024**2),
    ],
)
def test_operator_rejects_raw_or_oversized_download_before_request(monkeypatch, kind, name, size):
    path = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(path))
    import chameleon_a9_collect as collector

    meta = SimpleNamespace(
        status="active",
        visibility="private",
        is_hidden=True,
        size=size,
        properties={"vlm_study": collector.STUDY, "vlm_kind": kind},
    )
    conn = SimpleNamespace(image=SimpleNamespace(get_image=lambda _: meta))
    with pytest.raises(AssertionError):
        collector.small_file(
            conn, "https://cloud", {"image_id": "test", "name": name}, "public-file"
        )


def test_upload_failure_reuses_completed_job_and_archive(tmp_path, monkeypatch):
    import hashlib
    import io
    import json
    import time
    from contextlib import nullcontext

    path = Path(__file__).resolve().parents[1] / "scripts/chameleon_a9_worker.py"
    spec = importlib.util.spec_from_file_location("a9_worker_test", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    root = tmp_path / "remote"
    (root / "results").mkdir(parents=True)
    (root / "results/synthetic.txt").write_text("synthetic test only")
    cfg = tmp_path / "bootstrap.json"
    cfg.write_text(
        json.dumps(
            {
                "role": "gpu",
                "lease_id": "lease",
                "reservation_endpoint": "https://lease",
                "image_endpoint": "https://image",
            }
        )
    )
    monkeypatch.setattr(worker, "ROOT", root)
    monkeypatch.setattr(worker, "CFG_PATH", cfg)
    monkeypatch.setattr(worker, "authenticate", lambda _: ("token", time.time() + 100000))
    monkeypatch.setattr(worker, "metadata", lambda *a: {"a9_job_image_id": "job"})
    monkeypatch.setattr(worker, "reservation_token", lambda *a: "token")
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    script = "echo synthetic"
    now = datetime.now(UTC)
    lease = {
        "lease": {"start_date": now.isoformat(), "end_date": (now + timedelta(hours=4)).isoformat()}
    }
    job = {"script": script, "script_sha256": hashlib.sha256(script.encode()).hexdigest()}
    monkeypatch.setattr(
        worker,
        "request",
        lambda method, url, **k: nullcontext(
            io.BytesIO(json.dumps(job if url.endswith("/file") else lease).encode())
        ),
    )
    launches, uploads = [], []
    monkeypatch.setattr(
        worker.subprocess,
        "Popen",
        lambda *a, **k: launches.append(a) or SimpleNamespace(returncode=0, poll=lambda: 0),
    )

    def upload(*args, **kwargs):
        uploads.append(args)
        if len(uploads) == 1:
            raise OSError("simulated failed upload")
        return b'{"image_id":"preserved","sha256":"test"}'

    monkeypatch.setattr(worker.subprocess, "check_output", upload)

    def event(kind, **values):
        if kind == "job_finished":
            raise KeyboardInterrupt("test completed")

    monkeypatch.setattr(worker, "event", event)
    with pytest.raises(KeyboardInterrupt, match="test completed"):
        worker.main()
    assert len(launches) == 1 and len(uploads) == 2
    assert (
        json.loads((root / "job-job-status.json").read_text())["artifact"]["image_id"]
        == "preserved"
    )


def test_cpu_provider_ledger_persists_changes_without_duplicate_snapshots(tmp_path, monkeypatch):
    import json

    path = Path(__file__).resolve().parents[1] / "scripts/chameleon_a9_worker.py"
    spec = importlib.util.spec_from_file_location("a9_worker_ledger_test", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    lease = {
        "id": "cpu",
        "start_date": "2026-11-06 06:28",
        "end_date": "2026-11-06 12:28",
        "status": "ACTIVE",
    }
    worker.record_cpu_lease(lease)
    worker.record_cpu_lease(lease)
    worker.record_cpu_lease({**lease, "end_date": "2026-11-06 13:28"})
    rows = json.loads((tmp_path / "control/cpu-provider-ledger.json").read_text())
    assert len(rows) == 2 and rows[-1]["snapshot"]["end_date"] == "2026-11-06 13:28"


def test_preparation_error_stops_reserving_and_records_investigation(controller, monkeypatch):
    def fail():
        raise ValueError("synthetic provenance mismatch")

    monkeypatch.setattr(controller, "stage", fail)
    assert controller.main() == 2
    assert controller.read("scientific-error.json")["requires_investigation"]
    assert not controller.read("attempts.json")


def test_accepted_but_unrecorded_lease_is_adopted_without_another_post(controller, monkeypatch):
    lease = {
        "id": "accepted",
        "name": "vlm-a9-gpu-1",
        "status": "ACTIVE",
        "start_date": "2026-11-06 07:00",
        "end_date": "2026-11-06 11:00",
    }
    values = state(controller, [], monkeypatch)
    calls = []
    monkeypatch.setattr(
        controller, "reservation", lambda *a: calls.append(a) or {"leases": [lease]}
    )
    assert controller.acquire_lease()["lease"]["id"] == "accepted"
    assert calls == [("GET", "/leases")]
    assert len(values["attempts.json"]) == 1


def test_removed_provider_lease_allows_sequential_continuation(controller, monkeypatch):
    old = {"number": 1, "server_id": "gone", "volume_id": "retained", "lease": {"id": "old"}}
    values = state(controller, [old], monkeypatch)
    new = {
        "id": "new",
        "name": "vlm-a9-gpu-2",
        "status": "ACTIVE",
        "start_date": "2026-11-06 12:00",
        "end_date": "2026-11-06 16:00",
    }
    monkeypatch.setattr(
        controller,
        "connection",
        lambda: SimpleNamespace(compute=SimpleNamespace(find_server=lambda *a, **k: None)),
    )

    def api(method, path, body=None):
        if path == "/leases/old":
            response = controller.requests.Response()
            response.status_code = 404
            raise controller.requests.HTTPError(response=response)
        return {"leases": [new]}

    monkeypatch.setattr(controller, "reservation", api)
    assert controller.acquire_lease()["lease"]["id"] == "new"
    assert values["attempts.json"][0]["lease_ended"]
    assert values["attempts.json"][0]["volume_id"] == "retained"


def test_existing_gpu_server_is_adopted_after_lost_create_response(controller, monkeypatch):
    lease = {"id": "lease", "status": "ACTIVE"}
    attempt = {"number": 1, "lease": lease}
    values = state(controller, [attempt], monkeypatch)
    server = SimpleNamespace(
        id="existing",
        metadata={
            "vlm_study": controller.STUDY,
            "a9_role": "gpu",
            "a9_job_image_id": "job",
            "a9_security_group_id": "sg",
        },
    )
    compute = SimpleNamespace(find_server=lambda *a, **k: server)
    monkeypatch.setattr(controller, "connection", lambda: SimpleNamespace(compute=compute))
    monkeypatch.setattr(controller, "reservation", lambda *a: {"lease": lease})
    controller.launch_gpu(attempt)
    assert values["attempts.json"][0]["server_id"] == "existing"
    assert values["attempts.json"][0]["job_image_id"] == "job"


def test_reservation_credential_refresh_does_not_depend_on_federated_deadline(
    controller, tmp_path, monkeypatch
):
    import json

    credential = tmp_path / "reservation-credential.json"
    credential.write_text(json.dumps({"id": "temporary-project-credential", "secret": "synthetic"}))
    monkeypatch.setattr(controller, "RESERVATION_CREDENTIAL", credential)
    monkeypatch.setattr(
        controller,
        "configuration",
        lambda: {
            "identity_endpoint": "https://identity",
            "reservation_endpoint": "https://reservation",
        },
    )
    monkeypatch.setattr(
        controller,
        "Connection",
        lambda **kwargs: SimpleNamespace(
            session=SimpleNamespace(get_token=lambda: "refreshed-test-token")
        ),
    )
    calls = []
    response = controller.requests.Response()
    response.status_code = 204
    monkeypatch.setattr(controller.requests, "request", lambda *a, **k: calls.append(k) or response)
    assert controller.reservation("DELETE", "/leases/test") is None
    assert calls[0]["headers"]["X-Auth-Token"] == "refreshed-test-token"
