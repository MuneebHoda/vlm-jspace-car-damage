#!/usr/bin/env bash
set -euo pipefail

die() {
    printf 'cloudlab collect: %s\n' "$*" >&2
    exit 2
}

if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: scripts/cloudlab/collect.sh RUN_ID [PREFLIGHT_ID]\n' >&2
    exit 2
fi
run_id=$1
preflight_id=${2:-}
[[ $run_id =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]] || die "invalid run ID"
[[ -z $preflight_id || $preflight_id =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]] ||
    die "invalid preflight ID"

repo_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null) ||
    die "run this from a Git checkout"
cloudlab_root=${VLM_JSPACE_CLOUDLAB_ROOT:-}
if [[ -z $cloudlab_root ]]; then
    for candidate in "/local/vlm-jspace-$(id -u)" "/scratch/vlm-jspace-$(id -u)"; do
        [[ -f $candidate/environment.sh ]] && cloudlab_root=$candidate && break
    done
fi
[[ -n $cloudlab_root ]] || die "run bootstrap.sh, then source the environment file it prints"

artifact_root=${VLM_JSPACE_ARTIFACT_ROOT:-$cloudlab_root/artifacts}
python=${VLM_JSPACE_PYTHON:-${UV_PROJECT_ENVIRONMENT:-$cloudlab_root/venv}/bin/python}
run_directory=$artifact_root/$run_id
[[ -d $run_directory && ! -L $run_directory ]] || die "selected run is missing or is a symlink"
[[ -x $python ]] || die "locked Python environment is unavailable; run bootstrap.sh --sync"
if [[ -n $preflight_id ]]; then
    preflight_directory=$artifact_root/$preflight_id
    [[ -d $preflight_directory && ! -L $preflight_directory ]] ||
        die "selected preflight is missing or is a symlink"
else
    preflight_directory=
fi

bundle_id="$run_id-review-$(date -u +%Y%m%dT%H%M%SZ)-$$"
bundle_parent=$artifact_root/review-bundles
bundle_directory=$bundle_parent/$bundle_id
mkdir -p "$bundle_parent"
mkdir "$bundle_directory"

PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$python" - "$repo_root" "$run_directory" "$bundle_directory" \
    "$preflight_directory" <<'PY'
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from vlm_jspace.artifacts import atomic_write_json, atomic_write_text, redact_sensitive

repo, source, bundle = map(Path, sys.argv[1:4])
preflight = Path(sys.argv[4]) if sys.argv[4] else None
max_json_bytes = 1024 * 1024
sensitive_key = re.compile(
    r"(?i)^(?:api[_-]?key|auth(?:orization)?|credential|email|host(?:name)?|password|secret|token|user(?:name)?)$"
)
embedded_path = re.compile(r"(?<![\w:])/(?:[^/\s]+/)*[^,;\s]*")


def clean(value, key=""):
    if sensitive_key.search(key):
        return "<redacted>"
    if isinstance(value, dict):
        return {str(name): clean(item, str(name)) for name, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, str):
        if Path(value).is_absolute():
            return "<redacted-path>"
        return embedded_path.sub("<redacted-path>", redact_sensitive(value))
    return value


def copy_json(source_path, destination_name, *, required=False):
    if not source_path.is_file() or source_path.is_symlink():
        if required:
            raise SystemExit(f"required regular file is missing: {source_path.name}")
        return False
    if source_path.stat().st_size > max_json_bytes:
        raise SystemExit(f"refusing oversized summary JSON: {source_path.name}")
    try:
        value = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"invalid summary JSON: {source_path.name}") from error
    atomic_write_json(bundle / destination_name, clean(value))
    return True


included = []
for name, required in (
    ("manifest.json", True),
    ("metrics.json", False),
    ("benchmark-summary.json", False),
    ("environment-summary.json", False),
):
    if copy_json(source / name, name, required=required):
        included.append(name)
if preflight and copy_json(
    preflight / "environment-summary.json", "preflight-environment-summary.json"
):
    included.append("preflight-environment-summary.json")

jsonl = []
for name in ("predictions.jsonl", "readouts.jsonl"):
    path = source / name
    if not path.is_file() or path.is_symlink():
        continue
    digest = hashlib.sha256()
    records = 0
    with path.open("rb") as file:
        for line in file:
            digest.update(line)
            if line.strip():
                records += 1
    jsonl.append(
        {"name": name, "records": records, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    )
if jsonl:
    atomic_write_json(bundle / "jsonl-summary.json", {"files": jsonl})
    included.append("jsonl-summary.json")

git_sha = subprocess.run(
    ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
).stdout.strip()
git_dirty = bool(
    subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
)
atomic_write_json(bundle / "git.json", {"sha": git_sha, "dirty": git_dirty})
atomic_write_json(
    bundle / "REVIEW.json",
    {
        "schema_version": 1,
        "source_run_id": source.name,
        "requires_human_review": True,
        "canonical_raw_experiment_archive": False,
        "included": sorted(included + ["git.json"]),
        "omitted_by_design": [
            "credentials",
            "datasets and CarDD bytes",
            "Hugging Face caches",
            "model weights",
            "raw activations and tensors",
            ".local-learning",
        ],
    },
)

checksums = []
for path in sorted(bundle.iterdir()):
    if path.is_file() and not path.is_symlink():
        checksums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
atomic_write_text(bundle / "checksums.txt", "\n".join(checksums) + "\n")
PY

archive=$bundle_parent/$bundle_id.tar.gz
tar -C "$bundle_parent" -czf "$archive" "$bundle_id"
printf 'REVIEW bundle created: review-bundles/%s\n' "$bundle_id"
printf 'REVIEW archive created: review-bundles/%s.tar.gz\n' "$bundle_id"
printf 'The canonical private run remains separate as artifact %s.\n' "$run_id"
