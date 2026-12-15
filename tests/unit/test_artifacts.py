import json
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from vlm_jspace import artifacts
from vlm_jspace.artifacts import (
    ArtifactCompatibility,
    CompatibilityError,
    DuplicateRunError,
    ProvenanceError,
    RunManifest,
    RunStore,
    check_compatibility,
    create_synthetic_run,
    new_synthetic_manifest,
    normalized_config,
    redact_sensitive,
    stable_hash,
)
from vlm_jspace.config import (
    CaptureConfig,
    ModelConfig,
    PathsConfig,
    ResearchConfig,
    RunConfig,
)

ROOT = Path(__file__).resolve().parents[2]


def config(tmp_path: Path, *, artifact_name: str = "runs") -> ResearchConfig:
    return ResearchConfig(
        model=ModelConfig(
            model_id="example/model",
            revision="configured-but-not-executed",
            device="cpu",
            dtype="float32",
        ),
        capture=CaptureConfig(
            source_layers=(1, 3),
            target_layer=5,
            token_policy="label_free",
            position_policy="final_user",
        ),
        paths=PathsConfig(cardd_root=tmp_path / "private-data", model_cache=tmp_path / "models"),
        run=RunConfig(seed=7, artifact_root=tmp_path / artifact_name),
    )


def manifest(tmp_path: Path, run_id: str = "synthetic-test") -> RunManifest:
    return new_synthetic_manifest(
        config(tmp_path), ("vlm-jspace", "data", "--synthetic"), repo_root=tmp_path, run_id=run_id
    )


def test_manifest_schema_round_trip(tmp_path: Path) -> None:
    original = replace(manifest(tmp_path), parent_run_ids=("parent-a", "parent-b"))
    restored = RunManifest.from_dict(json.loads(json.dumps(original.to_dict())))
    assert restored == original


def test_tracked_synthetic_manifest_matches_the_schema() -> None:
    path = ROOT / "tests" / "fixtures" / "synthetic" / "run-manifest.json"
    restored = RunManifest.from_dict(json.loads(path.read_text()))
    assert restored.run_kind == "synthetic_test"
    assert restored.resources.model_id is None


def test_config_hash_is_stable_and_semantic_paths_are_omitted(tmp_path: Path) -> None:
    first = normalized_config(config(tmp_path, artifact_name="runs-a"))
    second = normalized_config(config(tmp_path, artifact_name="runs-b"))

    assert stable_hash({"b": 2, "a": {"y": 1, "x": 0}}) == stable_hash(
        {"a": {"x": 0, "y": 1}, "b": 2}
    )
    assert stable_hash(first) == stable_hash(second)
    assert "paths" not in first
    assert stable_hash(first) != stable_hash({**first, "run": {"seed": 8}})


def test_unknown_version_and_missing_required_fields_are_rejected(tmp_path: Path) -> None:
    payload = manifest(tmp_path).to_dict()
    with pytest.raises(ProvenanceError, match="schema version"):
        RunManifest.from_dict({**payload, "schema_version": 999})
    payload.pop("command")
    with pytest.raises(ProvenanceError, match="missing manifest field"):
        RunManifest.from_dict(payload)


def test_duplicate_run_id_is_rejected(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    run = manifest(tmp_path)
    store.create(run)
    with pytest.raises(DuplicateRunError, match="already exists"):
        store.create(run)


def test_atomic_status_write_preserves_previous_manifest_on_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path / "runs")
    run = manifest(tmp_path)
    run_dir = store.create(run)
    before = (run_dir / "manifest.json").read_bytes()

    monkeypatch.setattr(artifacts.os, "replace", lambda *_: (_ for _ in ()).throw(OSError()))
    with pytest.raises(OSError):
        store.finish(run.run_id, "completed")

    assert (run_dir / "manifest.json").read_bytes() == before
    assert not list(run_dir.glob("*.tmp"))


def test_failed_run_remains_identifiable_and_redacted(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    run = manifest(tmp_path, run_id="run-failed")
    with pytest.raises(RuntimeError), store.track(run):
        raise RuntimeError("token=private https://signed.example/x /Users/alice/private/file")

    stored = store.load(run.run_id)
    assert stored.status == "failed"
    assert "private" not in (stored.diagnostic or "")
    assert "signed.example" not in (stored.diagnostic or "")
    assert "/Users/alice" not in (stored.diagnostic or "")


def test_interrupted_run_remains_identifiable(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    run = manifest(tmp_path, run_id="run-interrupted")
    with pytest.raises(KeyboardInterrupt), store.track(run):
        raise KeyboardInterrupt

    assert store.load(run.run_id).status == "interrupted"


def test_terminal_run_can_resume_without_losing_partial_artifacts(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    run = manifest(tmp_path, run_id="run-resumed")
    run_dir = store.create(run)
    store.write_jsonl(run.run_id, "predictions", [{"condition": "first"}])
    store.finish(run.run_id, "interrupted", diagnostic="stopped")

    with store.track_existing(run.run_id):
        assert store.load(run.run_id).status == "running"
        assert "first" in (run_dir / "predictions.jsonl").read_text()

    assert store.load(run.run_id).status == "completed"
    completed = (run_dir / "manifest.json").read_bytes()
    with pytest.raises(ProvenanceError, match="already completed"):
        with store.track_existing(run.run_id):
            pass
    assert (run_dir / "manifest.json").read_bytes() == completed


def test_partial_metrics_resume_metadata_and_jsonl_are_separate(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    run = manifest(tmp_path)
    run_dir = store.create(run)
    store.write_metrics(run.run_id, {"complete": False, "processed": 1})
    store.write_metrics(run.run_id, {"complete": False, "processed": 2})
    store.write_resume_metadata(run.run_id, {"checkpoint": "synthetic-checkpoint"})
    store.write_jsonl(run.run_id, "predictions", [{"id": "invented-1"}])

    assert json.loads((run_dir / "metrics.json").read_text())["processed"] == 2
    assert json.loads((run_dir / "resume.json").read_text())["checkpoint"] == "synthetic-checkpoint"
    assert json.loads((run_dir / "predictions.jsonl").read_text())["id"] == "invented-1"


def test_synthetic_run_has_no_model_dataset_or_network_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", reject_network)
    run = create_synthetic_run(
        config(tmp_path), ("vlm-jspace", "data", "--synthetic"), repo_root=tmp_path
    )
    stored = RunStore(tmp_path / "runs").load(run.run_id)

    assert stored.status == "completed"
    assert stored.run_kind == "engineering_smoke"
    assert all(value is None for value in vars(stored.resources).values())
    assert stored.execution.dtype is None
    assert json.loads((tmp_path / "runs" / run.run_id / "metrics.json").read_text()) == {
        "records": 1,
        "synthetic": True,
    }

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import vlm_jspace.artifacts; "
            "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules",
        ],
        check=True,
    )


def test_sensitive_values_are_redacted() -> None:
    diagnostic = redact_sensitive(
        "api_key=abcdef secret=hidden gho_1234567890 https://example.test/signed /tmp/private/file"
    )
    assert "abcdef" not in diagnostic
    assert "hidden" not in diagnostic
    assert "1234567890" not in diagnostic
    assert "example.test" not in diagnostic
    assert "/tmp/private" not in diagnostic

    run = new_synthetic_manifest(
        config(Path(".")),
        ("vlm-jspace", "--config", "/Users/alice/My Project/config.toml"),
        repo_root=Path("."),
    )
    assert run.command[-1] == "<redacted-path>"


def test_semantic_artifact_mismatch_requires_documented_override() -> None:
    expected = ArtifactCompatibility(
        model_id="model",
        model_revision="revision-a",
        tokenizer_revision="tokenizer-a",
        processor_revision="processor-a",
        hook_location="decoder.residual_post",
        layer=4,
        position_policy="final_user",
        target_normalization="rms",
        lens_protocol="protocol-a",
        dictionary_hash="0" * 64,
    )
    actual = replace(expected, model_revision="revision-b")

    with pytest.raises(CompatibilityError, match="model_revision"):
        check_compatibility(expected, actual)
    assert check_compatibility(expected, actual, override_reason="documented migration") == (
        "model_revision",
    )
