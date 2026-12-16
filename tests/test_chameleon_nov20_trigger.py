"""Synthetic UTC/locking tests; never invoke real supervision or cloud APIs."""

import importlib.util
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/chameleon_nov20_trigger.py"
SPEC = importlib.util.spec_from_file_location("nov20_trigger_test", PATH)
assert SPEC and SPEC.loader
trigger = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trigger)


@pytest.mark.parametrize("study", ["a10", "a11"])
def test_absolute_utc_boundaries_and_no_invocation_before_or_after(study, monkeypatch, tmp_path):
    monkeypatch.setattr(trigger, "LOCK_ROOT", tmp_path / "locks")
    start, hours, early = trigger.WINDOWS[study]
    preflight = start - timedelta(minutes=early)
    deadline = start + timedelta(hours=hours, minutes=10)
    assert trigger.status(study, preflight)["status"] == "eligible"
    assert trigger.status(study, deadline - timedelta(microseconds=1))["status"] == "eligible"
    monkeypatch.setattr(trigger.subprocess, "run", lambda *a, **k: pytest.fail("unexpected child"))
    assert trigger.run(study, preflight - timedelta(microseconds=1))["status"] == "waiting"
    assert trigger.run(study, deadline)["status"] == "expired"
    assert trigger.run(study, deadline + timedelta(days=365))["status"] == "expired"
    assert not trigger.LOCK_ROOT.exists()


@pytest.mark.parametrize("study", ["a10", "a11"])
def test_exact_existing_command_and_stdout_inherited_with_lock_for_entire_child(
    study, monkeypatch, tmp_path
):
    monkeypatch.setattr(trigger, "LOCK_ROOT", tmp_path / "locks")
    start = trigger.WINDOWS[study][0]
    deadline = datetime.fromisoformat(trigger.status(study, start)["deadline_utc"])
    calls = []

    def child(argv, **kwargs):
        calls.append((argv, kwargs))
        assert trigger.run(study, start)["status"] == "supervisor_wrapper_already_running"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(trigger.subprocess, "run", child)
    result = trigger.run(study, start)
    assert result["status"] == "supervision_returned" and result["returncode"] == 0
    expected = (
        trigger.REPO / "results/experiment-a10-remainder-v1/friday-2026-11-20/friday_runtime.py"
        if study == "a10"
        else trigger.REPO / "scripts/chameleon_a11.py"
    )
    assert calls == [
        (
            [str(trigger.CLIENT), str(expected), "supervise"],
            {"check": False, "timeout": (deadline - start).total_seconds()},
        )
    ]
    # Inherited stdout/stderr: no shell, capture or redirection is requested.
    assert trigger.run(study, start)["status"] == "supervision_returned"
    assert len(calls) == 2


def test_timeout_is_finite_and_lock_is_released(monkeypatch, tmp_path):
    monkeypatch.setattr(trigger, "LOCK_ROOT", tmp_path)
    current = datetime.fromisoformat("2026-11-21T05:32:59+00:00")

    def timeout(argv, **kwargs):
        assert kwargs["timeout"] == 1
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(trigger.subprocess, "run", timeout)
    assert trigger.run("a11", current)["status"] == "supervisor_deadline_timeout"
    monkeypatch.setattr(trigger.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=3))
    assert trigger.run("a11", current)["returncode"] == 3


def test_clock_is_rechecked_after_lock_before_starting_supervisor(monkeypatch, tmp_path):
    monkeypatch.setattr(trigger, "LOCK_ROOT", tmp_path)
    times = iter(
        [
            datetime.fromisoformat("2026-11-21T05:32:59+00:00"),
            datetime.fromisoformat("2026-11-21T05:33:00+00:00"),
        ]
    )
    monkeypatch.setattr(trigger, "now", lambda: next(times))
    monkeypatch.setattr(trigger.subprocess, "run", lambda *a, **k: pytest.fail("late child"))
    assert trigger.run("a11")["status"] == "expired"


def test_invalid_study_or_naive_time_cannot_start_supervision():
    with pytest.raises(ValueError, match="fixed A10/A11"):
        trigger.command("a12")
    with pytest.raises(ValueError, match="timezone-aware"):
        trigger.status("a11", datetime(2026, 11, 21))


def test_wait_uses_bounded_utc_sleeps_and_holds_lock_until_preflight(monkeypatch, tmp_path):
    monkeypatch.setattr(trigger, "LOCK_ROOT", tmp_path)
    start = trigger.WINDOWS["a11"][0]
    preflight = start - timedelta(minutes=10)
    clock = [preflight - timedelta(seconds=45)]
    sleeps = []
    calls = []
    monkeypatch.setattr(trigger, "now", lambda: clock[0])

    def sleep(seconds):
        sleeps.append(seconds)
        assert trigger.run("a11", wait=True)["status"] == "supervisor_wrapper_already_running"
        clock[0] += timedelta(seconds=seconds)

    monkeypatch.setattr(trigger.time, "sleep", sleep)
    monkeypatch.setattr(
        trigger.subprocess,
        "run",
        lambda *a, **k: calls.append((a, k)) or SimpleNamespace(returncode=0),
    )
    assert trigger.run("a11", wait=True)["status"] == "supervision_returned"
    assert sleeps == [30, 15]
    assert clock[0] == preflight
    assert len(calls) == 1


def test_wait_resumes_after_deadline_without_starting_child(monkeypatch, tmp_path):
    monkeypatch.setattr(trigger, "LOCK_ROOT", tmp_path)
    clock = [datetime.fromisoformat("2026-11-21T04:12:59+00:00")]
    monkeypatch.setattr(trigger, "now", lambda: clock[0])
    monkeypatch.setattr(
        trigger.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, datetime.fromisoformat("2026-11-21T05:33:00+00:00")),
    )
    monkeypatch.setattr(trigger.subprocess, "run", lambda *a, **k: pytest.fail("expired child"))
    assert trigger.run("a11", wait=True)["status"] == "expired"
