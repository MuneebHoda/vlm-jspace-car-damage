"""Safe, explicit import of an authorized local CarDD release."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal, TypeAlias

from ..artifacts import atomic_write_json, redact_sensitive, sha256_file

METADATA_NAME = ".cardd-import.json"
METADATA_SCHEMA_VERSION = 1
MAX_ARCHIVE_MEMBERS = 100_000
MAX_EXTRACTED_BYTES = 25 * 1024 * 1024 * 1024
_MAX_WRAPPER_DEPTH = 3
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_REQUIRED_DIRECTORIES = (
    Path("CarDD_COCO/annotations"),
    Path("CarDD_COCO/train2017"),
    Path("CarDD_COCO/val2017"),
    Path("CarDD_COCO/test2017"),
    Path("CarDD_SOD"),
)
_CONTENT_DIRECTORIES = _REQUIRED_DIRECTORIES[1:]

SourceKind: TypeAlias = Literal["directory", "tar", "zip"]
ImportStatus: TypeAlias = Literal["already_present", "imported"]


class AcquisitionError(ValueError):
    """Raised when a local dataset import cannot be completed safely."""


@dataclass(frozen=True)
class DatasetSummary:
    layout: str
    file_count: int
    total_bytes: int
    inventory_sha256: str
    annotation_sha256: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return {
            "annotation_sha256": self.annotation_sha256,
            "file_count": self.file_count,
            "inventory_sha256": self.inventory_sha256,
            "layout": self.layout,
            "total_bytes": self.total_bytes,
        }


@dataclass(frozen=True)
class ImportResult:
    status: ImportStatus
    source_kind: SourceKind
    archive_sha256: str | None
    dataset: DatasetSummary

    def to_dict(self) -> dict[str, object]:
        return {
            "archive_sha256": self.archive_sha256,
            "dataset": self.dataset.to_dict(),
            "record_type": "cardd_local_import",
            "source_kind": self.source_kind,
            "status": self.status,
        }


def validate_cardd_root(path: str | Path) -> DatasetSummary:
    """Validate the observed release layout without parsing its annotations."""
    root = Path(path).expanduser()
    if not root.is_dir():
        raise AcquisitionError("CARDD_ROOT must be an existing CarDD directory")
    missing = [
        str(relative) for relative in _REQUIRED_DIRECTORIES if not (root / relative).is_dir()
    ]
    if missing:
        raise AcquisitionError(f"CARDD_ROOT is missing required path(s): {', '.join(missing)}")

    files: list[tuple[Path, int]] = []
    try:
        for current, directory_names, file_names in os.walk(root, followlinks=False):
            directory_names.sort()
            file_names.sort()
            current_path = Path(current)
            for name in directory_names:
                if (current_path / name).is_symlink():
                    raise AcquisitionError("CarDD root contains a symbolic link")
            for name in file_names:
                file_path = current_path / name
                if file_path.is_symlink():
                    raise AcquisitionError("CarDD root contains a symbolic link")
                file_stat = file_path.stat()
                if not stat.S_ISREG(file_stat.st_mode):
                    raise AcquisitionError("CarDD root contains a non-regular file")
                relative = file_path.relative_to(root)
                if relative != Path(METADATA_NAME):
                    files.append((relative, file_stat.st_size))
    except OSError as exc:
        raise AcquisitionError(f"cannot inspect CARDD_ROOT: {redact_sensitive(str(exc))}") from exc

    if not files:
        raise AcquisitionError("CARDD_ROOT contains no dataset files")
    for required in _CONTENT_DIRECTORIES:
        if not any(relative.is_relative_to(required) for relative, _ in files):
            raise AcquisitionError(f"CARDD_ROOT has no files under required path: {required}")

    annotation_root = Path("CarDD_COCO/annotations")
    annotation_hashes = {
        relative.as_posix(): sha256_file(root / relative)
        for relative, _ in files
        if relative.is_relative_to(annotation_root) and relative.suffix.lower() == ".json"
    }
    if not annotation_hashes:
        raise AcquisitionError("CARDD_ROOT contains no COCO annotation JSON files")

    digest = hashlib.sha256()
    for relative, size in sorted(files):
        annotation_hash = annotation_hashes.get(relative.as_posix(), "")
        digest.update(f"{relative.as_posix()}\0{size}\0{annotation_hash}\n".encode())
    return DatasetSummary(
        layout="CarDD_COCO+CarDD_SOD",
        file_count=len(files),
        total_bytes=sum(size for _, size in files),
        inventory_sha256=digest.hexdigest(),
        annotation_sha256=annotation_hashes,
    )


def import_cardd(
    source: str | Path,
    destination: str | Path,
    *,
    authorization_status: str,
    expected_sha256: str | None = None,
    approval_date: str | None = None,
) -> ImportResult:
    """Import an authorized local release without modifying the source."""
    if authorization_status != "approved":
        raise AcquisitionError("CarDD import requires authorization_status='approved'")
    if approval_date is not None:
        try:
            datetime.fromisoformat(approval_date)
        except ValueError as exc:
            raise AcquisitionError("approval_date must be an ISO-8601 date or timestamp") from exc

    source_path = Path(source).expanduser()
    if not source_path.exists():
        raise AcquisitionError("authorized local CarDD source does not exist")
    if source_path.is_symlink():
        raise AcquisitionError("authorized local CarDD source must not be a symbolic link")

    source_root: Path | None = None
    source_summary: DatasetSummary | None = None
    archive_sha256: str | None = None
    if source_path.is_dir():
        if expected_sha256 is not None:
            raise AcquisitionError("expected_sha256 applies only to archive sources")
        source_kind: SourceKind = "directory"
        source_root = _locate_dataset_root(source_path)
        source_summary = validate_cardd_root(source_root)
    elif source_path.is_file():
        archive_sha256 = sha256_file(source_path)
        if expected_sha256 is not None:
            if _SHA256.fullmatch(expected_sha256) is None:
                raise AcquisitionError("expected_sha256 must be a 64-character hexadecimal digest")
            if archive_sha256 != expected_sha256.lower():
                raise AcquisitionError("authorized archive SHA-256 does not match expected_sha256")
        source_kind = _inspect_archive(source_path)
    else:
        raise AcquisitionError("authorized local CarDD source must be a regular file or directory")

    destination_path = Path(destination).expanduser()
    if destination_path.is_symlink():
        raise AcquisitionError("destination must not be a symbolic link")
    if _inside_git_worktree(destination_path):
        raise AcquisitionError("CarDD destination must be outside a Git working tree")
    if source_root is not None:
        resolved_source = source_root.resolve()
        resolved_destination = destination_path.resolve(strict=False)
        if resolved_destination == resolved_source or resolved_destination.is_relative_to(
            resolved_source
        ):
            raise AcquisitionError("destination must be separate from the source directory")

    marker = _incomplete_marker(destination_path)
    if destination_path.exists():
        result = _idempotent_result(
            destination_path,
            source_kind=source_kind,
            archive_sha256=archive_sha256,
            source_summary=source_summary,
        )
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass
        return result

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC).isoformat()
    atomic_write_json(
        marker,
        {
            "schema_version": METADATA_SCHEMA_VERSION,
            "started_at_utc": started_at,
            "status": "importing",
        },
    )
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination_path.name}.staging-", dir=destination_path.parent)
    )
    finalized = False
    try:
        payload = staging / "payload"
        if source_root is not None:
            shutil.copytree(source_root, payload, symlinks=True)
        else:
            payload.mkdir()
            _extract_archive(source_path, payload, source_kind)
            if sha256_file(source_path) != archive_sha256:
                raise AcquisitionError("authorized archive changed during import")

        dataset_root = _locate_dataset_root(payload)
        dataset_summary = validate_cardd_root(dataset_root)
        if source_summary is not None and dataset_summary != source_summary:
            raise AcquisitionError("staged directory inventory differs from the source")

        completed_at = datetime.now(UTC).isoformat()
        atomic_write_json(
            dataset_root / METADATA_NAME,
            _metadata_record(
                source_kind=source_kind,
                archive_sha256=archive_sha256,
                dataset=dataset_summary,
                started_at=started_at,
                completed_at=completed_at,
                approval_date=approval_date,
            ),
        )
        _make_original_files_read_only(dataset_root)
        os.replace(dataset_root, destination_path)
        finalized = True
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        try:
            atomic_write_json(
                marker,
                {
                    "diagnostic": redact_sensitive(str(exc)) or type(exc).__name__,
                    "schema_version": METADATA_SCHEMA_VERSION,
                    "started_at_utc": started_at,
                    "status": status,
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                },
            )
        except OSError:
            pass
        if isinstance(exc, Exception) and not isinstance(exc, AcquisitionError):
            raise AcquisitionError(
                f"CarDD import failed: {redact_sensitive(str(exc)) or type(exc).__name__}"
            ) from exc
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if finalized:
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass
    return ImportResult(
        status="imported",
        source_kind=source_kind,
        archive_sha256=archive_sha256,
        dataset=dataset_summary,
    )


def _locate_dataset_root(base: Path) -> Path:
    if not base.is_dir() or base.is_symlink():
        raise AcquisitionError("CarDD source directory is invalid")
    level = [base]
    try:
        for _ in range(_MAX_WRAPPER_DEPTH + 1):
            candidates = [path for path in level if _has_release_layout(path)]
            if candidates:
                if len(candidates) != 1:
                    raise AcquisitionError("source contains multiple plausible CarDD roots")
                return candidates[0]
            level = [
                child
                for parent in level
                for child in parent.iterdir()
                if child.is_dir() and not child.is_symlink()
            ]
    except OSError as exc:
        raise AcquisitionError(
            f"cannot inspect CarDD source: {redact_sensitive(str(exc))}"
        ) from exc
    raise AcquisitionError("source does not contain the observed CarDD release layout")


def _has_release_layout(root: Path) -> bool:
    return all((root / relative).is_dir() for relative in _REQUIRED_DIRECTORIES)


def _inside_git_worktree(destination: Path) -> bool:
    resolved = destination.resolve(strict=False)
    return any((candidate / ".git").exists() for candidate in (resolved, *resolved.parents))


def _incomplete_marker(destination: Path) -> Path:
    return destination.parent / f".{destination.name}.import-incomplete.json"


def _idempotent_result(
    destination: Path,
    *,
    source_kind: SourceKind,
    archive_sha256: str | None,
    source_summary: DatasetSummary | None,
) -> ImportResult:
    if not destination.is_dir():
        raise AcquisitionError("destination already exists and is not a directory")
    try:
        dataset = validate_cardd_root(destination)
        raw = json.loads((destination / METADATA_NAME).read_text(encoding="utf-8"))
    except (AcquisitionError, OSError, json.JSONDecodeError) as exc:
        raise AcquisitionError(
            "destination already exists without matching verified metadata"
        ) from exc
    if not isinstance(raw, dict) or not _metadata_matches(
        raw,
        source_kind=source_kind,
        archive_sha256=archive_sha256,
        source_summary=source_summary,
        destination_summary=dataset,
    ):
        raise AcquisitionError("destination already contains a different CarDD import")
    return ImportResult(
        status="already_present",
        source_kind=source_kind,
        archive_sha256=archive_sha256,
        dataset=dataset,
    )


def _metadata_matches(
    metadata: Mapping[str, object],
    *,
    source_kind: SourceKind,
    archive_sha256: str | None,
    source_summary: DatasetSummary | None,
    destination_summary: DatasetSummary,
) -> bool:
    source = metadata.get("source")
    dataset = metadata.get("dataset")
    if not isinstance(source, dict) or not isinstance(dataset, dict):
        return False
    same_source = (
        source.get("kind") == source_kind and source.get("archive_sha256") == archive_sha256
    )
    same_destination = dataset == destination_summary.to_dict()
    same_directory = source_summary is None or source_summary == destination_summary
    return (
        metadata.get("schema_version") == METADATA_SCHEMA_VERSION
        and metadata.get("status") == "complete"
        and same_source
        and same_destination
        and same_directory
    )


def _metadata_record(
    *,
    source_kind: SourceKind,
    archive_sha256: str | None,
    dataset: DatasetSummary,
    started_at: str,
    completed_at: str,
    approval_date: str | None,
) -> dict[str, object]:
    return {
        "authorization": {
            "allowed_storage": "local external dataset root",
            "approval_date": approval_date,
            "responsible_role": "authorized project member",
            "status": "approved",
        },
        "completed_at_utc": completed_at,
        "dataset": dataset.to_dict(),
        "original_files_read_only": True,
        "schema_version": METADATA_SCHEMA_VERSION,
        "source": {"archive_sha256": archive_sha256, "kind": source_kind},
        "started_at_utc": started_at,
        "status": "complete",
    }


def _make_original_files_read_only(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file() and path.relative_to(root) != Path(METADATA_NAME):
            path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)


def _safe_archive_path(name: str) -> Path | None:
    if not name or "\0" in name:
        raise AcquisitionError("archive contains an empty or invalid member path")
    normalized = name.replace("\\", "/")
    posix = PurePosixPath(normalized)
    windows = PureWindowsPath(normalized)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise AcquisitionError("archive contains an absolute member path")
    if ".." in posix.parts:
        raise AcquisitionError("archive member path escapes the extraction root")
    parts = tuple(part for part in posix.parts if part not in {"", "."})
    return Path(*parts) if parts else None


def _check_archive_entries(entries: list[tuple[Path, bool, int]]) -> tuple[int, int]:
    if len(entries) > MAX_ARCHIVE_MEMBERS:
        raise AcquisitionError("archive contains too many members")
    seen: dict[tuple[str, ...], bool] = {}
    file_count = 0
    total_bytes = 0
    for path, is_directory, size in entries:
        key = tuple(part.casefold() for part in path.parts)
        if key in seen:
            raise AcquisitionError("archive contains duplicate or case-conflicting paths")
        if any(seen.get(key[:index]) is False for index in range(1, len(key))):
            raise AcquisitionError("archive contains file/directory path conflicts")
        if not is_directory and any(
            len(existing) > len(key) and existing[: len(key)] == key for existing in seen
        ):
            raise AcquisitionError("archive contains file/directory path conflicts")
        seen[key] = is_directory
        if not is_directory:
            file_count += 1
            total_bytes += size
            if total_bytes > MAX_EXTRACTED_BYTES:
                raise AcquisitionError("archive's declared expansion is too large")
    return file_count, total_bytes


def _zip_entries(archive: zipfile.ZipFile) -> list[tuple[zipfile.ZipInfo, Path, bool]]:
    result: list[tuple[zipfile.ZipInfo, Path, bool]] = []
    checked: list[tuple[Path, bool, int]] = []
    for info in archive.infolist():
        path = _safe_archive_path(info.filename)
        if path is None:
            continue
        if info.flag_bits & 1:
            raise AcquisitionError("encrypted archive members are not supported")
        is_directory = info.is_dir()
        if info.create_system == 3:
            file_type = stat.S_IFMT(info.external_attr >> 16)
            allowed_type = stat.S_IFDIR if is_directory else stat.S_IFREG
            if file_type not in {0, allowed_type}:
                raise AcquisitionError("archive contains a symbolic link or special file")
        result.append((info, path, is_directory))
        checked.append((path, is_directory, info.file_size))
    _check_archive_entries(checked)
    return result


def _tar_entries(archive: tarfile.TarFile) -> list[tuple[tarfile.TarInfo, Path, bool]]:
    result: list[tuple[tarfile.TarInfo, Path, bool]] = []
    checked: list[tuple[Path, bool, int]] = []
    for info in archive.getmembers():
        path = _safe_archive_path(info.name)
        if path is None:
            continue
        if not (info.isdir() or info.isfile()):
            raise AcquisitionError("archive contains a link or special file")
        result.append((info, path, info.isdir()))
        checked.append((path, info.isdir(), info.size))
    _check_archive_entries(checked)
    return result


def _inspect_archive(source: Path) -> Literal["tar", "zip"]:
    try:
        if zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as archive:
                _zip_entries(archive)
            return "zip"
        with tarfile.open(source, mode="r:*") as archive:
            _tar_entries(archive)
        return "tar"
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        raise AcquisitionError("source is not a readable ZIP or TAR archive") from exc


def _extract_archive(source: Path, destination: Path, kind: SourceKind) -> None:
    if kind == "zip":
        with zipfile.ZipFile(source) as archive:
            for zip_info, relative, is_directory in _zip_entries(archive):
                target = destination / relative
                if is_directory:
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(zip_info) as zip_input, target.open("xb") as output_file:
                        shutil.copyfileobj(zip_input, output_file)
        return
    if kind == "tar":
        with tarfile.open(source, mode="r:*") as archive:
            for tar_info, relative, is_directory in _tar_entries(archive):
                target = destination / relative
                if is_directory:
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tar_input = archive.extractfile(tar_info)
                    if tar_input is None:
                        raise AcquisitionError("cannot read a regular archive member")
                    with tar_input, target.open("xb") as output_file:
                        shutil.copyfileobj(tar_input, output_file)
        return
    raise AcquisitionError("unsupported archive kind")
