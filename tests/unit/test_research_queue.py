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
    monkeypatch.setattr(
        module.subprocess, "run", lambda *a, **k: pytest.fail("completed stage reran")
    )
    assert (
        module.run_stage("validation", ["-m", "vlm_jspace.experiments"], 1, tmp_path, deadline)
        == tmp_path / "gpu"
    )
    with pytest.raises(RuntimeError, match="incompatible"):
        module.run_stage("validation", ["-m", "changed"], 1, tmp_path, deadline)
    with pytest.raises(RuntimeError, match="safety budget"):
        module.run_stage("late", ["-m", "vlm_jspace.experiments"], 1000, tmp_path, deadline)


def test_complete_queue_constructs_pinned_fit_and_analysis_commands(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_research_queue.py"
    spec = importlib.util.spec_from_file_location("research_queue", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "train-600-seed17.json").write_text('{"selected_count":600}')
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "groups": [
                    {
                        "method": "jacobian",
                        "lens_prompts": 100,
                        "protocol": "label_free",
                        "condition": "original",
                        "position": "pre_generation",
                        "auroc": 0.5,
                        "layer": 4,
                    }
                ]
            }
        )
    )
    commands = []

    def completed(name, arguments, *args):
        commands.append((name, arguments))
        return tmp_path

    monkeypatch.setattr(module, "run_stage", completed)
    monkeypatch.setattr(
        module.sys,
        "argv",
        [
            str(path),
            "--dataset-root",
            str(tmp_path),
            "--manifest",
            str(tmp_path / "data.json"),
            "--cohorts",
            str(tmp_path),
            "--artifact-root",
            str(tmp_path),
            "--lens-resume",
            str(tmp_path),
            "--deadline",
            "2026-10-02T14:00:00+00:00",
            "--cell-seconds",
            "1",
            "--fit-seconds",
            "1",
            "--readout-cell-seconds",
            "1",
            "--prefill-seconds",
            "1",
        ],
    )
    assert module.main() == 0
    assert [name for name, _ in commands] == [
        "validation",
        "train",
        "fit",
        "grounding",
        "validation-readouts",
        "train-readouts",
        "grounding-readouts",
        "perturb",
    ]
    for name, arguments in commands:
        if name == "fit" or name.endswith("readouts"):
            assert (
                arguments[arguments.index("--revision") + 1] == module.PINNED_QWEN_7B.model_revision
            )
