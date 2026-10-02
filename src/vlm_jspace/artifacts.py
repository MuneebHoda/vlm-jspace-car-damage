"""Small, file-based experiment provenance with atomic JSON writes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

from .config import ResearchConfig

SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
RunKind: TypeAlias = Literal["synthetic_test", "engineering_smoke", "exploratory", "confirmatory"]
RunStatus: TypeAlias = Literal["running", "completed", "failed", "interrupted"]
TERMINAL_STATUSES = {"completed", "failed", "interrupted"}
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_GIT_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
_SECRET = re.compile(r"(?i)\b(token|api[_-]?key|secret|password|authorization)\s*[:=]\s*[^\s,;]+")
_TOKEN = re.compile(r"(?i)\b(?:gh[pousr]_|hf_|sk-)[A-Za-z0-9_-]{8,}\b")
_URL = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_UNIX_PATH = re.compile(r"(?<![\w])/(?:Users|home|private|tmp|var/folders)/[^\r\n]*")
_WINDOWS_PATH = re.compile(r"\b[A-Za-z]:\\[^\r\n]*")


class ProvenanceError(ValueError):
    """Raised when provenance is invalid or cannot be safely changed."""


class DuplicateRunError(ProvenanceError):
    """Raised when a run directory already exists."""


class CompatibilityError(ProvenanceError):
    """Raised when artifact provenance is incompatible."""


@dataclass(frozen=True)
class CodeProvenance:
    git_commit: str | None
    git_dirty: bool | None
    dependency_lock_hash: str | None


@dataclass(frozen=True)
class ResourceProvenance:
    model_id: str | None
    model_revision: str | None
    tokenizer_revision: str | None
    processor_revision: str | None
    lens_id: str | None
    lens_hash: str | None
    jspace_dictionary_id: str | None
    jspace_dictionary_hash: str | None
    dataset_manifest_hash: str | None
    dataset_annotation_hash: str | None


@dataclass(frozen=True)
class ExecutionProvenance:
    seed: int
    dtype: str | None
    backend: str | None
    device: str | None
    source_layers: tuple[int, ...]
    target_layer: int | None
    positions: tuple[str, ...]


@dataclass(frozen=True)
class LensFitProvenance:
    corpus_ids: tuple[str, ...]
    sample_ids: tuple[str, ...]
    source_reduction: str
    target_reduction: str
    checkpoint_hashes: tuple[str, ...]


@dataclass(frozen=True)
class ArtifactCompatibility:
    model_id: str
    model_revision: str
    tokenizer_revision: str
    processor_revision: str
    hook_location: str
    layer: int
    position_policy: str
    target_normalization: str
    lens_protocol: str
    dictionary_hash: str | None


@dataclass(frozen=True)
class RunManifest:
    schema_version: int
    run_id: str
    parent_run_ids: tuple[str, ...]
    run_kind: RunKind
    created_at_utc: str
    updated_at_utc: str
    command: tuple[str, ...]
    config: dict[str, Any]
    config_hash: str
    code: CodeProvenance
    resources: ResourceProvenance
    execution: ExecutionProvenance
    lens_fit: LensFitProvenance | None
    compatibility_override: str | None
    status: RunStatus
    diagnostic: str | None

    def __post_init__(self) -> None:
        _validate_manifest(self)

    def to_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], _jsonable(asdict(self)))

    @classmethod
    def from_dict(cls, value: object) -> RunManifest:
        root = _record(
            value,
            {
                "schema_version",
                "run_id",
                "parent_run_ids",
                "run_kind",
                "created_at_utc",
                "updated_at_utc",
                "command",
                "config",
                "config_hash",
                "code",
                "resources",
                "execution",
                "lens_fit",
                "compatibility_override",
                "status",
                "diagnostic",
            },
            "manifest",
        )
        code = _record(root["code"], {"git_commit", "git_dirty", "dependency_lock_hash"}, "code")
        resources = _record(
            root["resources"],
            {
                "model_id",
                "model_revision",
                "tokenizer_revision",
                "processor_revision",
                "lens_id",
                "lens_hash",
                "jspace_dictionary_id",
                "jspace_dictionary_hash",
                "dataset_manifest_hash",
                "dataset_annotation_hash",
            },
            "resources",
        )
        execution = _record(
            root["execution"],
            {"seed", "dtype", "backend", "device", "source_layers", "target_layer", "positions"},
            "execution",
        )
        lens_fit_value = root["lens_fit"]
        lens_fit = None
        if lens_fit_value is not None:
            lens = _record(
                lens_fit_value,
                {
                    "corpus_ids",
                    "sample_ids",
                    "source_reduction",
                    "target_reduction",
                    "checkpoint_hashes",
                },
                "lens_fit",
            )
            lens_fit = LensFitProvenance(
                corpus_ids=_strings(lens["corpus_ids"], "lens_fit.corpus_ids"),
                sample_ids=_strings(lens["sample_ids"], "lens_fit.sample_ids"),
                source_reduction=_required_string(
                    lens["source_reduction"], "lens_fit.source_reduction"
                ),
                target_reduction=_required_string(
                    lens["target_reduction"], "lens_fit.target_reduction"
                ),
                checkpoint_hashes=_strings(lens["checkpoint_hashes"], "lens_fit.checkpoint_hashes"),
            )
        config = root["config"]
        if not isinstance(config, dict) or any(not isinstance(key, str) for key in config):
            raise ProvenanceError("config must be a JSON object")
        return cls(
            schema_version=_integer(root["schema_version"], "schema_version"),
            run_id=_required_string(root["run_id"], "run_id"),
            parent_run_ids=_strings(root["parent_run_ids"], "parent_run_ids"),
            run_kind=cast(RunKind, _required_string(root["run_kind"], "run_kind")),
            created_at_utc=_required_string(root["created_at_utc"], "created_at_utc"),
            updated_at_utc=_required_string(root["updated_at_utc"], "updated_at_utc"),
            command=_strings(root["command"], "command"),
            config=cast(dict[str, Any], config),
            config_hash=_required_string(root["config_hash"], "config_hash"),
            code=CodeProvenance(
                git_commit=_optional_string(code["git_commit"], "code.git_commit"),
                git_dirty=_optional_bool(code["git_dirty"], "code.git_dirty"),
                dependency_lock_hash=_optional_string(
                    code["dependency_lock_hash"], "code.dependency_lock_hash"
                ),
            ),
            resources=ResourceProvenance(
                **{key: _optional_string(resources[key], f"resources.{key}") for key in resources}
            ),
            execution=ExecutionProvenance(
                seed=_integer(execution["seed"], "execution.seed"),
                dtype=_optional_string(execution["dtype"], "execution.dtype"),
                backend=_optional_string(execution["backend"], "execution.backend"),
                device=_optional_string(execution["device"], "execution.device"),
                source_layers=_integers(execution["source_layers"], "execution.source_layers"),
                target_layer=_optional_integer(execution["target_layer"], "execution.target_layer"),
                positions=_strings(execution["positions"], "execution.positions"),
            ),
            lens_fit=lens_fit,
            compatibility_override=_optional_string(
                root["compatibility_override"], "compatibility_override"
            ),
            status=cast(RunStatus, _required_string(root["status"], "status")),
            diagnostic=_optional_string(root["diagnostic"], "diagnostic"),
        )


def stable_hash(value: object) -> str:
    """Hash a canonical JSON representation, independent of mapping key order."""
    encoded = json.dumps(
        _jsonable(value),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def normalized_config(config: ResearchConfig) -> dict[str, Any]:
    """Return semantic settings; machine-local storage paths are intentionally omitted."""
    return {
        "capture": {
            "position_policy": config.capture.position_policy,
            "source_layers": list(config.capture.source_layers),
            "target_layer": config.capture.target_layer,
            "token_policy": config.capture.token_policy,
        },
        "model": {
            "device": config.model.device,
            "dtype": config.model.dtype,
            "id": config.model.model_id,
            "revision": config.model.revision,
        },
        "run": {"seed": config.run.seed},
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def redact_sensitive(text: str) -> str:
    """Redact common credentials, URLs, and private absolute paths from diagnostics."""
    text = _SECRET.sub(lambda match: f"{match.group(1)}=<redacted>", text)
    text = _TOKEN.sub("<redacted-token>", text)
    text = _URL.sub("<redacted-url>", text)
    text = _UNIX_PATH.sub("<redacted-path>", text)
    return _WINDOWS_PATH.sub("<redacted-path>", text)


def collect_code_provenance(repo_root: str | Path) -> CodeProvenance:
    root = Path(repo_root)
    lock_path = root / "uv.lock"
    lock_hash = sha256_file(lock_path) if lock_path.is_file() else None
    commit = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=all")
    return CodeProvenance(
        git_commit=commit if commit and _GIT_SHA.fullmatch(commit) else None,
        git_dirty=None if status is None else bool(status),
        dependency_lock_hash=lock_hash,
    )


def check_compatibility(
    expected: ArtifactCompatibility,
    actual: ArtifactCompatibility,
    *,
    override_reason: str | None = None,
) -> tuple[str, ...]:
    """Reject semantic provenance mismatches unless a documented override is supplied."""
    mismatches = tuple(
        field.name
        for field in fields(ArtifactCompatibility)
        if getattr(expected, field.name) != getattr(actual, field.name)
    )
    if mismatches and not (override_reason and override_reason.strip()):
        raise CompatibilityError(f"incompatible artifact provenance: {', '.join(mismatches)}")
    return mismatches


def new_synthetic_manifest(
    config: ResearchConfig,
    command: Sequence[str],
    *,
    repo_root: str | Path,
    run_id: str | None = None,
) -> RunManifest:
    now = datetime.now(UTC).isoformat()
    payload = normalized_config(config)
    return RunManifest(
        schema_version=SCHEMA_VERSION,
        run_id=run_id or f"synthetic-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}",
        parent_run_ids=(),
        run_kind="engineering_smoke",
        created_at_utc=now,
        updated_at_utc=now,
        command=tuple(_redact_argument(part) for part in command),
        config=payload,
        config_hash=stable_hash(payload),
        code=collect_code_provenance(repo_root),
        resources=ResourceProvenance(
            model_id=None,
            model_revision=None,
            tokenizer_revision=None,
            processor_revision=None,
            lens_id=None,
            lens_hash=None,
            jspace_dictionary_id=None,
            jspace_dictionary_hash=None,
            dataset_manifest_hash=None,
            dataset_annotation_hash=None,
        ),
        execution=ExecutionProvenance(
            seed=config.run.seed,
            dtype=None,
            backend=None,
            device=None,
            source_layers=(),
            target_layer=None,
            positions=(),
        ),
        lens_fit=None,
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )


class RunStore:
    """Collision-safe run directories with atomic files and terminal manifests."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def create(self, manifest: RunManifest) -> Path:
        if manifest.status != "running":
            raise ProvenanceError("a new run must have status=running")
        self.root.mkdir(parents=True, exist_ok=True)
        run_dir = self._run_dir(manifest.run_id)
        try:
            run_dir.mkdir()
        except FileExistsError as exc:
            raise DuplicateRunError(f"run already exists: {manifest.run_id}") from exc
        atomic_write_json(run_dir / MANIFEST_NAME, manifest.to_dict())
        return run_dir

    @contextmanager
    def track(self, manifest: RunManifest) -> Iterator[Path]:
        """Create a run and always record its terminal status."""
        run_dir = self.create(manifest)
        try:
            yield run_dir
        except KeyboardInterrupt:
            self.finish(manifest.run_id, "interrupted", diagnostic="KeyboardInterrupt")
            raise
        except Exception as exc:
            self.finish(
                manifest.run_id,
                "failed",
                diagnostic=f"{type(exc).__name__}: {exc}",
            )
            raise
        else:
            self.finish(manifest.run_id, "completed")

    @contextmanager
    def track_existing(self, run_id: str) -> Iterator[Path]:
        """Resume an incomplete run; completed measurements remain immutable."""
        manifest = self.load(run_id)
        if manifest.status == "completed":
            raise ProvenanceError(f"run is already completed: {run_id}")
        if manifest.status != "running":
            manifest = replace(
                manifest,
                updated_at_utc=datetime.now(UTC).isoformat(),
                status="running",
                diagnostic=None,
            )
            atomic_write_json(self._run_dir(run_id) / MANIFEST_NAME, manifest.to_dict())
        try:
            yield self._run_dir(run_id)
        except KeyboardInterrupt:
            self.finish(run_id, "interrupted", diagnostic="KeyboardInterrupt")
            raise
        except Exception as exc:
            self.finish(run_id, "failed", diagnostic=f"{type(exc).__name__}: {exc}")
            raise
        else:
            self.finish(run_id, "completed")

    def load(self, run_id: str) -> RunManifest:
        try:
            with (self._run_dir(run_id) / MANIFEST_NAME).open() as file:
                return RunManifest.from_dict(json.load(file))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProvenanceError(f"cannot read run manifest: {run_id}") from exc

    def write_metrics(self, run_id: str, metrics: Mapping[str, object]) -> Path:
        path = self._writable_run(run_id) / "metrics.json"
        atomic_write_json(path, dict(metrics))
        return path

    def write_jsonl(
        self,
        run_id: str,
        kind: Literal["predictions", "readouts"],
        records: Iterable[Mapping[str, object]],
    ) -> Path:
        path = self._writable_run(run_id) / f"{kind}.jsonl"
        lines = [
            json.dumps(dict(record), allow_nan=False, ensure_ascii=False, sort_keys=True)
            for record in records
        ]
        atomic_write_text(path, "".join(f"{line}\n" for line in lines))
        return path

    def write_resume_metadata(self, run_id: str, metadata: Mapping[str, object]) -> Path:
        path = self._writable_run(run_id) / "resume.json"
        atomic_write_json(path, dict(metadata))
        return path

    def update_provenance(
        self,
        run_id: str,
        *,
        resources: ResourceProvenance,
        lens_fit: LensFitProvenance | None,
    ) -> RunManifest:
        """Atomically attach artifacts learned during a running experiment."""
        manifest = self.load(run_id)
        if manifest.status != "running":
            raise ProvenanceError(f"run is already terminal: {run_id}")
        updated = replace(
            manifest,
            updated_at_utc=datetime.now(UTC).isoformat(),
            resources=resources,
            lens_fit=lens_fit,
        )
        atomic_write_json(self._run_dir(run_id) / MANIFEST_NAME, updated.to_dict())
        return updated

    def finish(
        self,
        run_id: str,
        status: Literal["completed", "failed", "interrupted"],
        *,
        diagnostic: str | None = None,
    ) -> RunManifest:
        manifest = self.load(run_id)
        if manifest.status != "running":
            raise ProvenanceError(f"run is already terminal: {run_id}")
        if status == "completed" and diagnostic is not None:
            raise ProvenanceError("completed runs cannot have a failure diagnostic")
        sanitized = redact_sensitive(diagnostic) if diagnostic is not None else None
        updated = replace(
            manifest,
            updated_at_utc=datetime.now(UTC).isoformat(),
            status=status,
            diagnostic=sanitized,
        )
        atomic_write_json(self._run_dir(run_id) / MANIFEST_NAME, updated.to_dict())
        return updated

    def _run_dir(self, run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            raise ProvenanceError("invalid run ID")
        return self.root / run_id

    def _writable_run(self, run_id: str) -> Path:
        manifest = self.load(run_id)
        if manifest.status != "running":
            raise ProvenanceError(f"run is already terminal: {run_id}")
        return self._run_dir(run_id)


def create_synthetic_run(
    config: ResearchConfig,
    command: Sequence[str],
    *,
    repo_root: str | Path,
) -> RunManifest:
    """Create one explicitly synthetic engineering-smoke run and finalize it."""
    store = RunStore(config.run.artifact_root)
    manifest = new_synthetic_manifest(config, command, repo_root=repo_root)
    with store.track(manifest):
        store.write_metrics(manifest.run_id, {"records": 1, "synthetic": True})
    return store.load(manifest.run_id)


def atomic_write_json(path: str | Path, value: object) -> None:
    text = json.dumps(
        _jsonable(value), allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True
    )
    atomic_write_text(path, f"{text}\n")


def atomic_write_text(path: str | Path, text: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", text=True
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _git(root: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=root, check=False, capture_output=True, text=True
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _redact_argument(value: str) -> str:
    return "<redacted-path>" if Path(value).is_absolute() else redact_sensitive(value)


def _jsonable(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _record(value: object, expected: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ProvenanceError(f"{name} must be a JSON object")
    actual = set(value)
    if missing := sorted(expected - actual):
        raise ProvenanceError(f"missing {name} field(s): {', '.join(missing)}")
    if unknown := sorted(actual - expected):
        raise ProvenanceError(f"unknown {name} field(s): {', '.join(unknown)}")
    return cast(dict[str, Any], value)


def _required_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProvenanceError(f"{name} must be a non-empty string")
    return value


def _optional_string(value: object, name: str) -> str | None:
    return None if value is None else _required_string(value, name)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProvenanceError(f"{name} must be an integer")
    return value


def _optional_integer(value: object, name: str) -> int | None:
    return None if value is None else _integer(value, name)


def _optional_bool(value: object, name: str) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise ProvenanceError(f"{name} must be a boolean or null")
    return value


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ProvenanceError(f"{name} must be an array")
    return tuple(_required_string(item, name) for item in value)


def _integers(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise ProvenanceError(f"{name} must be an array")
    return tuple(_integer(item, name) for item in value)


def _validate_manifest(manifest: RunManifest) -> None:
    if manifest.schema_version != SCHEMA_VERSION:
        raise ProvenanceError(f"unsupported schema version: {manifest.schema_version}")
    if not _RUN_ID.fullmatch(manifest.run_id):
        raise ProvenanceError("invalid run ID")
    if manifest.run_id in manifest.parent_run_ids:
        raise ProvenanceError("a run cannot be its own parent")
    if manifest.run_kind not in {
        "synthetic_test",
        "engineering_smoke",
        "exploratory",
        "confirmatory",
    }:
        raise ProvenanceError(f"invalid run kind: {manifest.run_kind}")
    if manifest.status not in {"running", *TERMINAL_STATUSES}:
        raise ProvenanceError(f"invalid run status: {manifest.status}")
    created = _utc_timestamp(manifest.created_at_utc, "created_at_utc")
    updated = _utc_timestamp(manifest.updated_at_utc, "updated_at_utc")
    if updated < created:
        raise ProvenanceError("updated_at_utc cannot precede created_at_utc")
    if not manifest.command:
        raise ProvenanceError("command must not be empty")
    if manifest.config_hash != stable_hash(manifest.config):
        raise ProvenanceError("config_hash does not match normalized config")
    if manifest.code.git_commit is not None and not _GIT_SHA.fullmatch(manifest.code.git_commit):
        raise ProvenanceError("code.git_commit must be a 40- or 64-character lowercase hex SHA")
    _validate_hash(manifest.code.dependency_lock_hash, "code.dependency_lock_hash")
    for name in (
        "lens_hash",
        "jspace_dictionary_hash",
        "dataset_manifest_hash",
        "dataset_annotation_hash",
    ):
        _validate_hash(getattr(manifest.resources, name), f"resources.{name}")
    if (manifest.resources.model_id is None) != (manifest.resources.model_revision is None):
        raise ProvenanceError("model ID and revision must both apply or both be null")
    if (manifest.resources.lens_id is None) != (manifest.resources.lens_hash is None):
        raise ProvenanceError("lens ID and hash must both apply or both be null")
    if (manifest.resources.jspace_dictionary_id is None) != (
        manifest.resources.jspace_dictionary_hash is None
    ):
        raise ProvenanceError("J-Space dictionary ID and hash must both apply or both be null")
    if manifest.execution.seed < 0:
        raise ProvenanceError("execution.seed must be non-negative")
    if manifest.execution.target_layer is not None and manifest.execution.target_layer < 0:
        raise ProvenanceError("execution.target_layer must be non-negative or null")
    if any(layer < 0 for layer in manifest.execution.source_layers):
        raise ProvenanceError("execution.source_layers must be non-negative")
    if manifest.lens_fit is not None:
        if not manifest.lens_fit.corpus_ids or not manifest.lens_fit.sample_ids:
            raise ProvenanceError("lens fitting requires corpus and sample IDs")
        for digest in manifest.lens_fit.checkpoint_hashes:
            _validate_hash(digest, "lens_fit.checkpoint_hashes")
    if manifest.status == "completed" and manifest.diagnostic is not None:
        raise ProvenanceError("completed runs cannot have a failure diagnostic")


def _validate_hash(value: str | None, name: str) -> None:
    if value is not None and not _SHA256.fullmatch(value):
        raise ProvenanceError(f"{name} must be a lowercase SHA-256 digest or null")


def _utc_timestamp(value: str, name: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ProvenanceError(f"{name} must be an ISO-8601 timestamp") from exc
    offset = timestamp.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ProvenanceError(f"{name} must include a UTC offset")
    return timestamp
