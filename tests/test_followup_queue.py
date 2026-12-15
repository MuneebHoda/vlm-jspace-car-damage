"""A stopped queue must preserve incomplete scientific artifacts."""

import importlib.util
import json
from pathlib import Path

import pytest


def test_queue_refuses_to_overwrite_partial_stage(tmp_path, monkeypatch) -> None:
    script = Path(__file__).parents[1] / "scripts/run_followup.py"
    spec = importlib.util.spec_from_file_location("followup_queue", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    partial = tmp_path / "output/probes"
    partial.mkdir(parents=True)
    manifest = partial / "manifest.json"
    manifest.write_text(json.dumps({"status": "partial"}))
    original = manifest.read_bytes()
    args = ["run_followup.py"]
    for name in ("prior-artifacts", "dataset-root", "manifest", "cohort", "protocol", "donors"):
        args += ["--" + name, str(tmp_path / name)]
    args += ["--output", str(tmp_path / "output"), "--started-at", "2026-10-02T03:09:24+00:00"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(RuntimeError, match="existing incomplete run retained"):
        module.main()
    assert manifest.read_bytes() == original
