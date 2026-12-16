"""Synthetic Sunday supervisor tests: no OS schedules, SDK access or real resources."""

from __future__ import annotations

import importlib.util
import plistlib
from datetime import timedelta
from pathlib import Path

import pytest


@pytest.fixture
def schedule(tmp_path, monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location(
        "a10_schedule_test", directory / "chameleon_a10_schedule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.operator, "ROOT", tmp_path / "ledger")
    return module


def clock(schedule, monkeypatch, instant):
    current = {"value": schedule.operator.date(instant)}
    monkeypatch.setattr(schedule, "now", lambda: current["value"])
    monkeypatch.setattr(
        schedule.time,
        "sleep",
        lambda seconds: current.update(value=current["value"] + timedelta(seconds=seconds)),
    )
    return current


def test_early_run_at_load_waits_without_authentication_or_ledger_reads(
    schedule, monkeypatch, tmp_path
):
    clock(schedule, monkeypatch, "2026-11-13T18:00:00Z")
    monkeypatch.setattr(
        schedule.operator, "connect", lambda: pytest.fail("must not authenticate yet")
    )
    monkeypatch.setattr(schedule.operator, "read", lambda *a: pytest.fail("no ledger needed yet"))
    result = schedule.run(tmp_path / "reports")
    assert result["event"] == "waiting" and result["seconds_until_preflight"] > 0


def test_prestart_failure_attempts_cancellation_once_and_retains_unknown_result(
    schedule, monkeypatch, tmp_path, capsys
):
    clock(schedule, monkeypatch, "2026-11-15T23:15:00Z")
    monkeypatch.setattr(
        schedule,
        "preflight",
        lambda: (_ for _ in ()).throw(ValueError("SECRET authentication detail")),
    )
    calls = []

    def cancel():
        calls.append("cancel")
        raise RuntimeError("SECRET token")

    monkeypatch.setattr(schedule.operator, "cancel_unlaunched", cancel)
    result = schedule.run(tmp_path / "reports")
    assert result["event"] == "cancellation_unconfirmed"
    assert (
        schedule.state()["cancel_attempted"] is True
        and schedule.state()["cancel_confirmed"] is False
    )
    schedule.run(tmp_path / "reports")
    assert calls == ["cancel"] and "SECRET" not in capsys.readouterr().out


def test_prestart_unready_cancels_confirmed_without_launching(schedule, monkeypatch, tmp_path):
    clock(schedule, monkeypatch, "2026-11-15T23:15:00Z")
    monkeypatch.setattr(schedule, "preflight", lambda: (_ for _ in ()).throw(ValueError()))
    monkeypatch.setattr(schedule.operator, "cancel_unlaunched", lambda: {"lease_inactive": True})
    monkeypatch.setattr(schedule.operator, "launch", lambda: pytest.fail("must cancel"))
    assert schedule.run(tmp_path / "reports")["event"] == "cancelled"


def test_transient_preflight_error_retries_then_preserves_ready_reservation(
    schedule, monkeypatch, tmp_path
):
    current = clock(schedule, monkeypatch, "2026-11-15T23:15:00Z")
    attempts = []

    def preflight():
        attempts.append(current["value"])
        if len(attempts) <= 2:
            raise RuntimeError("transient private network detail")
        return {
            "status": "ACTIVE"
            if current["value"] >= schedule.operator.date(schedule.operator.SUNDAY_START)
            else "PENDING"
        }

    monkeypatch.setattr(schedule, "preflight", preflight)
    monkeypatch.setattr(
        schedule.operator,
        "cancel_unlaunched",
        lambda: pytest.fail("transient error must not cancel"),
    )
    calls = []

    def launch():
        calls.append("launch")
        schedule.operator.save("instance.json", {"id": "owned"})

    monkeypatch.setattr(schedule.operator, "launch", launch)
    monkeypatch.setattr(schedule.operator, "status", lambda: {})
    monkeypatch.setattr(
        schedule.operator, "collect", lambda out: {"status": "completed", "aggregate_files": 10}
    )
    monkeypatch.setattr(schedule.operator, "cleanup", lambda: {"owned_resources_remaining": False})
    assert schedule.run(tmp_path / "reports")["event"] == "cleanup_verified"
    assert attempts[2] == schedule.operator.date("2026-11-15T23:17:00Z") and calls == ["launch"]
    assert not schedule.state().get("cancel_attempted")


def test_persistent_transient_preflight_error_cancels_once_at_five_minute_cutoff(
    schedule, monkeypatch, tmp_path, capsys
):
    current = clock(schedule, monkeypatch, "2026-11-15T23:15:00Z")
    monkeypatch.setattr(
        schedule, "preflight", lambda: (_ for _ in ()).throw(RuntimeError("SECRET auth detail"))
    )
    cancellations = []

    def cancel():
        cancellations.append(current["value"])
        return {"lease_inactive": True}

    monkeypatch.setattr(schedule.operator, "cancel_unlaunched", cancel)
    assert schedule.run(tmp_path / "reports")["event"] == "cancelled"
    assert cancellations == [schedule.operator.date("2026-11-15T23:25:00Z")]
    schedule.run(tmp_path / "reports")
    assert len(cancellations) == 1 and "SECRET" not in capsys.readouterr().out


def test_single_launch_collects_partial_and_cleans_only_after_verified_delivery(
    schedule, monkeypatch, tmp_path
):
    current = clock(schedule, monkeypatch, "2026-11-15T23:29:00Z")
    monkeypatch.setattr(
        schedule,
        "preflight",
        lambda: {
            "status": "ACTIVE"
            if current["value"] >= schedule.operator.date(schedule.operator.SUNDAY_START)
            else "PENDING"
        },
    )
    calls = []

    def launch():
        calls.append("launch")
        schedule.operator.save("instance.json", {"id": "owned"})

    monkeypatch.setattr(schedule.operator, "launch", launch)
    monkeypatch.setattr(schedule.operator, "status", lambda: calls.append("status"))
    monkeypatch.setattr(
        schedule.operator,
        "collect",
        lambda out: calls.append("collect") or {"status": "partial", "aggregate_files": 8},
    )
    monkeypatch.setattr(
        schedule.operator,
        "cleanup",
        lambda: calls.append("cleanup") or {"owned_resources_remaining": False},
    )
    assert schedule.run(tmp_path / "reports")["event"] == "cleanup_verified"
    assert calls == ["launch", "status", "collect", "cleanup"]
    assert schedule.state()["scientific_status"] == "partial"
    schedule.run(tmp_path / "reports")
    assert calls.count("launch") == 1


def test_no_cleanup_or_raw_download_when_publication_is_unavailable(
    schedule, monkeypatch, tmp_path
):
    clock(schedule, monkeypatch, "2026-11-16T03:39:00Z")
    schedule.operator.save("instance.json", {"id": "owned"})
    monkeypatch.setattr(schedule.operator, "status", lambda: {})
    calls = []

    def collect(out):
        calls.append("aggregate-only-collect")
        raise RuntimeError("one verified result manifest is required")

    monkeypatch.setattr(schedule.operator, "collect", collect)
    monkeypatch.setattr(schedule.operator, "cleanup", lambda: pytest.fail("no preservation proof"))
    assert schedule.run(tmp_path / "reports")["event"] == "supervisor_deadline_reached"
    assert calls == ["aggregate-only-collect"]


def test_cleanup_failure_retains_unknown_volume_and_reports_unconfirmed(
    schedule, monkeypatch, tmp_path, capsys
):
    clock(schedule, monkeypatch, "2026-11-15T23:45:00Z")
    schedule.operator.save("instance.json", {"id": "owned"})
    monkeypatch.setattr(schedule.operator, "status", lambda: {})
    monkeypatch.setattr(
        schedule.operator, "collect", lambda out: {"status": "completed", "aggregate_files": 10}
    )
    monkeypatch.setattr(
        schedule.operator,
        "cleanup",
        lambda: (_ for _ in ()).throw(ValueError("SECRET unknown volume")),
    )
    result = schedule.run(tmp_path / "reports")
    assert result["event"] == "cleanup_unconfirmed" and result["unknown_volumes_retained"]
    assert "SECRET" not in capsys.readouterr().out


def test_ambiguous_previous_launch_is_not_retried(schedule, monkeypatch, tmp_path):
    clock(schedule, monkeypatch, "2026-11-15T23:35:00Z")
    schedule.mark(launch_called=True)
    monkeypatch.setattr(
        schedule.operator, "launch", lambda: pytest.fail("ambiguous launch must not repeat")
    )
    assert schedule.run(tmp_path / "reports")["event"] == "launch_unconfirmed"


def test_finite_date_gate_cannot_launch_on_a_later_annual_calendar_trigger(
    schedule, monkeypatch, tmp_path
):
    clock(schedule, monkeypatch, "2027-11-15T23:15:00Z")
    monkeypatch.setattr(
        schedule.operator, "connect", lambda: pytest.fail("no later-date API calls")
    )
    assert schedule.run(tmp_path / "reports")["event"] == "supervisor_deadline_reached"


def test_launch_agent_helper_only_returns_expected_local_calendar_plist(schedule, tmp_path):
    value = schedule.make_launch_agent(
        ["/usr/bin/python3", "/code/schedule.py"], tmp_path, tmp_path / "logs"
    )
    parsed = plistlib.loads(plistlib.dumps(value))
    assert parsed["RunAtLoad"] is True
    assert parsed["StartCalendarInterval"] == {"Month": 11, "Day": 15, "Hour": 17, "Minute": 15}
    assert parsed["ProgramArguments"] == ["/usr/bin/python3", "/code/schedule.py"]
    assert not (tmp_path / "logs").exists()


def test_headless_login_disables_only_interactive_fallback(schedule, monkeypatch, capsys):
    from types import SimpleNamespace as Obj

    class Plugin:
        def _poll_device_flow(self):
            print("SECRET login URL")

        def cached_refresh(self):
            return "cached-refresh-still-works"

    monkeypatch.setattr(
        schedule.importlib, "import_module", lambda name: Obj(ChameleonDeviceAuth=Plugin)
    )
    schedule.disable_interactive_login()
    assert Plugin().cached_refresh() == "cached-refresh-still-works"
    with pytest.raises(RuntimeError, match="interactive login is disabled"):
        Plugin()._poll_device_flow()
    assert "SECRET" not in capsys.readouterr().out


def test_preflight_checks_frozen_staging_current_token_and_exact_reserved_flavor(
    schedule, monkeypatch, tmp_path
):
    op = schedule.operator
    worker = tmp_path / "worker.py"
    worker.write_text("synthetic")
    import hashlib
    from types import SimpleNamespace as Obj

    staged = {
        "producer_source_sha256": op.SOURCE,
        "config_sha256": op.CONFIG,
        "worker_path": str(worker),
        "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
        "code": {"id": "code"},
        "archives": {"a8": {"id": "a8"}},
    }
    lease = {
        "id": "lease",
        "name": op.NAME,
        "start_date": "2026-11-15 23:30",
        "end_date": "2026-11-16 03:30",
        "status": "PENDING",
    }
    monkeypatch.setattr(op, "approval", lambda: {})
    monkeypatch.setattr(op, "schedule_approval", lambda: {})
    op.save("staged.json", staged)
    op.save("lease.json", lease)
    conn = Obj(compute=Obj(servers=lambda: []))
    monkeypatch.setattr(op, "connect", lambda: (conn, "image", "reservation"))
    calls = []
    monkeypatch.setattr(
        op, "token", lambda conn, end: calls.append(("token", end)) or ("secret", "expiry")
    )
    monkeypatch.setattr(op, "lease_api", lambda *a: {"lease": lease})
    monkeypatch.setattr(
        op,
        "reserved_flavor",
        lambda live, saved: calls.append(("flavor", live["id"])) or "generated",
    )
    monkeypatch.setattr(
        op, "verify_image", lambda conn, record: calls.append(("image", record["id"]))
    )
    assert schedule.preflight()["status"] == "PENDING"
    assert calls == [
        ("token", op.date(op.SUNDAY_END)),
        ("flavor", "lease"),
        ("image", "code"),
        ("image", "a8"),
    ]
    conn.compute.servers = lambda: [Obj(id="remaining-cpu")]
    with pytest.raises(ValueError, match="compute must be absent"):
        schedule.preflight()
