import json
import subprocess
import sys
from pathlib import Path

import pytest

from vlm_jspace.cli import main

ROOT = Path(__file__).resolve().parents[2]
SMOKE_CONFIG = ROOT / "configs" / "smoke.toml"


def test_module_help_works_offline() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "vlm_jspace", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "doctor" in result.stdout
    assert "jspace" in result.stdout


def test_doctor_is_available_without_model_dependencies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["baseline_validated"] is False
    assert report["jlens_validated"] is False


def test_unknown_command_fails() -> None:
    with pytest.raises(SystemExit) as error:
        main(["unknown"])
    assert error.value.code == 2


def test_unimplemented_command_fails_clearly(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["baseline"]) == 2
    assert "not implemented" in capsys.readouterr().err


def test_missing_real_data_fails_clearly(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--config", str(SMOKE_CONFIG), "data"], environ={}) == 2
    assert "CARDD_ROOT" in capsys.readouterr().err


def test_invalid_real_data_fails_clearly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            ["--config", str(SMOKE_CONFIG), "data"],
            environ={"CARDD_ROOT": str(tmp_path)},
        )
        == 2
    )
    assert "missing required" in capsys.readouterr().err


def test_synthetic_smoke_record_is_explicit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    environment = {"VLM_JSPACE_ARTIFACT_ROOT": str(tmp_path / "runs")}
    assert main(["--config", str(SMOKE_CONFIG), "data", "--synthetic"], environ=environment) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["record_type"] == "synthetic_smoke"
    assert record["status"] == "completed"
    assert record["synthetic"] is True
    assert (tmp_path / "runs" / record["run_id"] / "manifest.json").is_file()


def test_import_creates_no_files(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", "import vlm_jspace, vlm_jspace.cli, vlm_jspace.config"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == []
