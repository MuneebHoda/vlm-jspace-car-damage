import hashlib
import json
import socket
import stat
import tarfile
import warnings
import zipfile
from pathlib import Path

import pytest

from vlm_jspace.cli import main
from vlm_jspace.data import acquire
from vlm_jspace.data.acquire import AcquisitionError, import_cardd, validate_cardd_root

ROOT = Path(__file__).resolve().parents[2]
SMOKE_CONFIG = ROOT / "configs" / "smoke.toml"


def make_cardd(root: Path, *, annotation: str = "{}") -> Path:
    files = {
        "CarDD_COCO/annotations/instances_train2017.json": annotation,
        "CarDD_COCO/train2017/train.jpg": "train",
        "CarDD_COCO/val2017/val.jpg": "validation",
        "CarDD_COCO/test2017/test.jpg": "test",
        "CarDD_SOD/CarDD-TR/sample.png": "mask",
    }
    for relative, contents in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    return root


def make_zip(source: Path, archive_path: Path) -> Path:
    with zipfile.ZipFile(archive_path, "w") as archive:
        for path in source.rglob("*"):
            if path.is_file():
                archive.write(path, Path("CarDD_release") / path.relative_to(source))
    return archive_path


def make_tar(source: Path, archive_path: Path) -> Path:
    with tarfile.open(archive_path, "w") as archive:
        archive.add(source, arcname="CarDD_release")
    return archive_path


@pytest.mark.parametrize("archive_builder", [make_zip, make_tar])
def test_valid_archive_import_is_verified_and_source_is_unchanged(
    tmp_path: Path, archive_builder: object
) -> None:
    source = make_cardd(tmp_path / "source")
    archive_path = tmp_path / "authorized.archive"
    archive_builder(source, archive_path)  # type: ignore[operator]
    before = hashlib.sha256(archive_path.read_bytes()).hexdigest()

    result = import_cardd(
        archive_path,
        tmp_path / "external" / "CarDD",
        authorization_status="approved",
        expected_sha256=before,
    )

    assert result.status == "imported"
    assert result.archive_sha256 == before
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == before
    assert result.dataset.file_count == 5


def test_valid_directory_import_records_private_path_free_metadata(tmp_path: Path) -> None:
    source = make_cardd(tmp_path / "download" / "CarDD_release")
    destination = tmp_path / "datasets" / "CarDD"

    result = import_cardd(source, destination, authorization_status="approved")

    metadata_text = (destination / acquire.METADATA_NAME).read_text()
    assert result.status == "imported"
    assert result.source_kind == "directory"
    assert str(source) not in metadata_text
    assert str(destination) not in metadata_text
    assert not (source / acquire.METADATA_NAME).exists()
    assert (destination / "CarDD_COCO/train2017/train.jpg").stat().st_mode & stat.S_IWUSR == 0


def test_import_requires_an_existing_authorized_source(tmp_path: Path) -> None:
    source = make_cardd(tmp_path / "source")
    with pytest.raises(AcquisitionError, match="authorization"):
        import_cardd(source, tmp_path / "CarDD", authorization_status="requested")
    with pytest.raises(AcquisitionError, match="does not exist"):
        import_cardd(tmp_path / "missing.zip", tmp_path / "CarDD", authorization_status="approved")


@pytest.mark.parametrize("contents", [b"not an archive", b"<html>sign in</html>"])
def test_invalid_or_html_archive_is_rejected(tmp_path: Path, contents: bytes) -> None:
    source = tmp_path / "CarDD.zip"
    source.write_bytes(contents)

    with pytest.raises(AcquisitionError, match="readable ZIP or TAR"):
        import_cardd(source, tmp_path / "CarDD", authorization_status="approved")


def malicious_zip(tmp_path: Path, name: str, *, symlink: bool = False) -> Path:
    source = tmp_path / "malicious.zip"
    with zipfile.ZipFile(source, "w") as archive:
        if symlink:
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, "../../escape")
        else:
            archive.writestr(name, "unsafe")
    return source


@pytest.mark.parametrize(
    ("name", "message"),
    [("../escape.txt", "escapes"), ("/absolute.txt", "absolute"), ("C:\\escape.txt", "absolute")],
)
def test_archive_traversal_and_absolute_paths_are_rejected(
    tmp_path: Path, name: str, message: str
) -> None:
    destination = tmp_path / "datasets" / "CarDD"

    with pytest.raises(AcquisitionError, match=message):
        import_cardd(malicious_zip(tmp_path, name), destination, authorization_status="approved")

    assert not destination.exists()
    assert not (tmp_path / "escape.txt").exists()


def test_archive_symlink_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(AcquisitionError, match="symbolic link"):
        import_cardd(
            malicious_zip(tmp_path, "CarDD_release/escape", symlink=True),
            tmp_path / "CarDD",
            authorization_status="approved",
        )


@pytest.mark.parametrize("conflict", ["duplicate", "file_parent"])
def test_archive_duplicate_and_conflicting_destinations_are_rejected(
    tmp_path: Path, conflict: str
) -> None:
    source = tmp_path / "conflict.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("same", "first")
            if conflict == "duplicate":
                archive.writestr("same", "second")
            else:
                archive.writestr("same/child", "second")

    with pytest.raises(AcquisitionError, match="duplicate|conflicts"):
        import_cardd(source, tmp_path / "CarDD", authorization_status="approved")


def test_existing_different_destination_is_never_overwritten(tmp_path: Path) -> None:
    first = make_cardd(tmp_path / "first")
    second = make_cardd(tmp_path / "second", annotation='{"changed": true}')
    destination = tmp_path / "datasets" / "CarDD"
    import_cardd(first, destination, authorization_status="approved")
    original = (destination / "CarDD_COCO/annotations/instances_train2017.json").read_text()

    with pytest.raises(AcquisitionError, match="different"):
        import_cardd(second, destination, authorization_status="approved")

    assert (destination / "CarDD_COCO/annotations/instances_train2017.json").read_text() == original


def test_verified_reimport_is_idempotent(tmp_path: Path) -> None:
    source = make_cardd(tmp_path / "source")
    destination = tmp_path / "datasets" / "CarDD"
    first = import_cardd(source, destination, authorization_status="approved")

    second = import_cardd(source, destination, authorization_status="approved")

    assert first.status == "imported"
    assert second.status == "already_present"
    assert second.dataset == first.dataset


@pytest.mark.parametrize(
    ("failure", "status"),
    [(OSError("disk full at /private/source"), "failed"), (KeyboardInterrupt(), "interrupted")],
)
def test_failed_or_interrupted_staging_leaves_a_redacted_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
    status: str,
) -> None:
    source = make_cardd(tmp_path / "source")
    destination = tmp_path / "datasets" / "CarDD"

    def fail_copy(*args: object, **kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(acquire.shutil, "copytree", fail_copy)
    if isinstance(failure, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            import_cardd(source, destination, authorization_status="approved")
    else:
        with pytest.raises(AcquisitionError, match="import failed"):
            import_cardd(source, destination, authorization_status="approved")

    marker = destination.parent / f".{destination.name}.import-incomplete.json"
    record = json.loads(marker.read_text())
    assert record["status"] == status
    assert "/private/source" not in marker.read_text()
    assert not destination.exists()
    assert not list(destination.parent.glob(f".{destination.name}.staging-*"))


def test_checksum_mismatch_and_unreasonable_expansion_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make_cardd(tmp_path / "source")
    archive_path = make_zip(source, tmp_path / "CarDD.zip")
    with pytest.raises(AcquisitionError, match="does not match"):
        import_cardd(
            archive_path,
            tmp_path / "one" / "CarDD",
            authorization_status="approved",
            expected_sha256="0" * 64,
        )

    monkeypatch.setattr(acquire, "MAX_EXTRACTED_BYTES", 1)
    with pytest.raises(AcquisitionError, match="too large"):
        import_cardd(archive_path, tmp_path / "two" / "CarDD", authorization_status="approved")


def test_import_uses_no_network_and_refuses_repository_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make_cardd(tmp_path / "source")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", no_network)
    assert (
        import_cardd(
            source, tmp_path / "external" / "CarDD", authorization_status="approved"
        ).status
        == "imported"
    )
    with pytest.raises(AcquisitionError, match="outside a Git"):
        import_cardd(source, ROOT / "data" / "CarDD", authorization_status="approved")


def test_missing_and_invalid_cardd_root_fail_clearly(tmp_path: Path) -> None:
    with pytest.raises(AcquisitionError, match="existing CarDD directory"):
        validate_cardd_root(tmp_path / "missing")
    partial = tmp_path / "partial"
    partial.mkdir()
    with pytest.raises(AcquisitionError, match="missing required"):
        validate_cardd_root(partial)


def test_cli_import_and_root_check_emit_no_private_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = make_cardd(tmp_path / "source")
    destination = tmp_path / "datasets" / "CarDD"
    arguments = [
        "--config",
        str(SMOKE_CONFIG),
        "data",
        "import",
        str(source),
        "--destination",
        str(destination),
        "--authorization-status",
        "approved",
    ]

    assert main(arguments, environ={}) == 0
    import_output = capsys.readouterr().out
    assert json.loads(import_output)["status"] == "imported"
    assert str(source) not in import_output
    assert str(destination) not in import_output

    assert (
        main(["--config", str(SMOKE_CONFIG), "data"], environ={"CARDD_ROOT": str(destination)}) == 0
    )
    check_output = json.loads(capsys.readouterr().out)
    assert check_output["record_type"] == "cardd_root_check"
    assert check_output["status"] == "valid"
