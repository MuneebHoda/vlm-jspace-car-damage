"""The queue refuses workloads that consume its time or disk buffer."""

import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest


def test_queue_budget() -> None:
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_research_queue.py"
    spec = importlib.util.spec_from_file_location("research_queue", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.fits_budget(75, 100, 3 * 1024**3)
    assert not module.fits_budget(76, 100, 3 * 1024**3)
    assert not module.fits_budget(10, 100, 1024**3)
    assert not module.fits_budget(-1, 100, 3 * 1024**3)


def test_stage_ignores_concurrent_other_module_and_requires_completion(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_research_queue.py"
    spec = importlib.util.spec_from_file_location("research_queue", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _: type("Disk", (), {"free": 3 * 1024**3})
    )

    def complete(*args, **kwargs):
        for name, source in (("gpu", "vlm_jspace.experiments"), ("cpu", "vlm_jspace.analysis")):
            directory = tmp_path / name
            directory.mkdir()
            (directory / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "command": ["python", "-m", source],
                    }
                )
            )
            (directory / "metrics.json").write_text('{"execution_complete":true}')

    monkeypatch.setattr(module.subprocess, "run", complete)
    deadline = datetime.now(UTC) + timedelta(seconds=100)
    assert (
        module.run_stage("validation", ["-m", "vlm_jspace.experiments"], 1, tmp_path, deadline)
        == tmp_path / "gpu"
    )
    assert json.loads((tmp_path / "queue-ledger.json").read_text())[0]["stage"] == "validation"
    with pytest.raises(RuntimeError, match="safety budget"):
        module.run_stage("late", ["-m", "vlm_jspace.experiments"], 1000, tmp_path, deadline)
