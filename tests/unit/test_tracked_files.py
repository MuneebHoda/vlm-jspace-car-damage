from pathlib import Path

from scripts.check_tracked_files import MAX_TRACKED_BYTES, find_violations


def test_tracked_file_policy_flags_local_sensitive_and_large_files(tmp_path: Path) -> None:
    paths = [
        Path("docs/allowed.md"),
        Path("data/private.jpg"),
        Path("weights.pt"),
        Path("credentials.json"),
        Path("large.bin"),
    ]
    for path in paths:
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.touch()
    (tmp_path / "large.bin").write_bytes(b"\0" * (MAX_TRACKED_BYTES + 1))

    violations = find_violations(tmp_path, paths)

    assert len(violations) == 4
    assert all("allowed.md" not in violation for violation in violations)
