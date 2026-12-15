#!/usr/bin/env bash
set -euo pipefail

die() {
    printf 'cloudlab preflight: %s\n' "$*" >&2
    exit 2
}

[[ $# -eq 0 ]] || die "this command takes no arguments"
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
command -v uv >/dev/null || die "uv is unavailable; run bootstrap.sh"
[[ -x $python ]] || die "locked Python environment is unavailable; run bootstrap.sh --sync"
mkdir -p "$artifact_root"

timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
run_id="cloudlab-preflight-$(date -u +%Y%m%dT%H%M%SZ)-$$"
output="$artifact_root/$run_id"
mkdir "$output"

git_sha=$(git -C "$repo_root" rev-parse HEAD)
if [[ -n $(git -C "$repo_root" status --porcelain --untracked-files=all) ]]; then
    git_dirty=true
else
    git_dirty=false
fi
uv_version=$(uv --version)
python_version=$($python -c 'import platform; print(platform.python_version())')
architecture=$(uname -m)
read -r filesystem_total_kib filesystem_available_kib < <(
    df -Pk "$artifact_root" | awk 'NR == 2 {print $2, $4}'
)

nvidia_visible=false
if command -v nvidia-smi >/dev/null &&
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader \
        >"$output/nvidia-smi.csv" 2>/dev/null; then
    nvidia_visible=true
else
    : >"$output/nvidia-smi.csv"
fi

set +e
PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$python" "$repo_root/scripts/environment_preflight.py" --require-cuda \
    >"$output/doctor.json"
doctor_status=$?
set -e
printf '%s\n' "$doctor_status" >"$output/cuda-required-doctor-exit-code.txt"

PREFLIGHT_TIMESTAMP=$timestamp \
PREFLIGHT_GIT_SHA=$git_sha \
PREFLIGHT_GIT_DIRTY=$git_dirty \
PREFLIGHT_ARCHITECTURE=$architecture \
PREFLIGHT_PYTHON_VERSION=$python_version \
PREFLIGHT_UV_VERSION=$uv_version \
PREFLIGHT_NVIDIA_VISIBLE=$nvidia_visible \
PREFLIGHT_DOCTOR_STATUS=$doctor_status \
PREFLIGHT_FILESYSTEM_TOTAL_KIB=$filesystem_total_kib \
PREFLIGHT_FILESYSTEM_AVAILABLE_KIB=$filesystem_available_kib \
PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$python" - "$output" <<'PY'
import csv
import json
import os
import sys
from pathlib import Path

from vlm_jspace.artifacts import atomic_write_json

output = Path(sys.argv[1])
with (output / "doctor.json").open(encoding="utf-8") as file:
    doctor = json.load(file)
with (output / "nvidia-smi.csv").open(encoding="utf-8", newline="") as file:
    rows = list(csv.reader(file))
gpus = [
    {"name": row[0].strip(), "driver_version": row[1].strip(), "memory_total": row[2].strip()}
    for row in rows
    if len(row) == 3
]
status = int(os.environ["PREFLIGHT_DOCTOR_STATUS"])
summary = {
    "schema_version": 1,
    "created_at_utc": os.environ["PREFLIGHT_TIMESTAMP"],
    "git": {
        "sha": os.environ["PREFLIGHT_GIT_SHA"],
        "dirty": os.environ["PREFLIGHT_GIT_DIRTY"] == "true",
    },
    "architecture": os.environ["PREFLIGHT_ARCHITECTURE"],
    "python_version": os.environ["PREFLIGHT_PYTHON_VERSION"],
    "uv_version": os.environ["PREFLIGHT_UV_VERSION"],
    "gpus": gpus,
    "filesystem": {
        "total_bytes": int(os.environ["PREFLIGHT_FILESYSTEM_TOTAL_KIB"]) * 1024,
        "available_bytes": int(os.environ["PREFLIGHT_FILESYSTEM_AVAILABLE_KIB"]) * 1024,
    },
    "validation": {
        "nvidia_smi_visible": os.environ["PREFLIGHT_NVIDIA_VISIBLE"] == "true",
        "cuda_visible": bool(doctor.get("cuda_available")),
        "cuda_required_doctor_passed": status == 0,
        "qwen_validated": False,
        "jlens_fit_validated": False,
    },
}
atomic_write_json(output / "environment-summary.json", summary)
PY

printf 'Preflight saved as artifact %s\n' "$run_id"
if [[ $doctor_status -ne 0 ]]; then
    printf 'CUDA-required doctor failed with exit %s; Qwen and J-Lens remain unvalidated.\n' \
        "$doctor_status" >&2
fi
exit "$doctor_status"
