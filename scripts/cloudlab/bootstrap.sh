#!/usr/bin/env bash
set -euo pipefail

die() {
    printf 'cloudlab bootstrap: %s\n' "$*" >&2
    exit 2
}

usage() {
    cat <<'EOF'
Usage: scripts/cloudlab/bootstrap.sh [--check | --sync]

  --check  Inspect the node and write the environment file (default).
  --sync   Also install the locked CUDA development profile.
EOF
}

mode=check
cuda_profile=${VLM_JSPACE_CUDA_PROFILE:-cu130}
case "$cuda_profile" in
    cu126 | cu130) ;;
    *) die "VLM_JSPACE_CUDA_PROFILE must be cu126 or cu130" ;;
esac
case "${1:-}" in
    "" | --check) ;;
    --sync) mode=sync ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
[[ $# -le 1 ]] || die "too many arguments"

repo_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null) ||
    die "run this from a Git checkout"
os=$(uname -s)
architecture=$(uname -m)
[[ $os == Linux ]] || die "unsupported OS '$os'; CloudLab execution requires Linux"
[[ $architecture == x86_64 ]] ||
    die "unsupported architecture '$architecture'; the locked CUDA wheel requires x86_64"

printf 'OS: %s\nArchitecture: %s\n' "$os" "$architecture"
if [[ -r /etc/os-release ]]; then
    awk -F= '$1 == "PRETTY_NAME" {gsub(/^"|"$/, "", $2); print "Distribution: " $2}' \
        /etc/os-release
fi

cloudlab_root=${VLM_JSPACE_CLOUDLAB_ROOT:-}
if [[ -z $cloudlab_root ]]; then
    for candidate in /local /scratch; do
        filesystem_type=unavailable
        if [[ -d $candidate && -w $candidate ]]; then
            filesystem_type=$(stat -f -c %T "$candidate" 2>/dev/null || true)
        fi
        printf 'Candidate %s: %s\n' "$candidate" "$filesystem_type"
        case "$filesystem_type" in
            unavailable | nfs* | cifs | smb* | fuse.sshfs) ;;
            *)
                cloudlab_root="$candidate/vlm-jspace-$(id -u)"
                break
                ;;
        esac
    done
    [[ -n $cloudlab_root ]] ||
        die "no writable node-local /local or /scratch; set VLM_JSPACE_CLOUDLAB_ROOT explicitly"
fi
[[ $cloudlab_root == /* ]] || die "VLM_JSPACE_CLOUDLAB_ROOT must be an absolute path"

mkdir -p "$cloudlab_root"
cloudlab_root=$(cd "$cloudlab_root" && pwd -P)
case "$cloudlab_root/" in
    "$repo_root/"*) die "VLM_JSPACE_CLOUDLAB_ROOT must be outside the Git checkout" ;;
esac
write_test=$(mktemp "$cloudlab_root/.write-test.XXXXXX") || die "working root is not writable"
rm -f "$write_test"

export VLM_JSPACE_CLOUDLAB_ROOT=$cloudlab_root
export HF_HOME=${HF_HOME:-$cloudlab_root/huggingface}
export VLM_JSPACE_ARTIFACT_ROOT=${VLM_JSPACE_ARTIFACT_ROOT:-$cloudlab_root/artifacts}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$cloudlab_root/uv-cache}
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$cloudlab_root/venv}
mkdir -p "$HF_HOME" "$VLM_JSPACE_ARTIFACT_ROOT" "$UV_CACHE_DIR"

environment_file=$cloudlab_root/environment.sh
umask 077
{
    printf 'export VLM_JSPACE_CLOUDLAB_ROOT=%q\n' "$VLM_JSPACE_CLOUDLAB_ROOT"
    printf 'export HF_HOME=%q\n' "$HF_HOME"
    printf 'export VLM_JSPACE_ARTIFACT_ROOT=%q\n' "$VLM_JSPACE_ARTIFACT_ROOT"
    printf 'export UV_CACHE_DIR=%q\n' "$UV_CACHE_DIR"
    printf 'export UV_PROJECT_ENVIRONMENT=%q\n' "$UV_PROJECT_ENVIRONMENT"
    printf 'export VLM_JSPACE_CUDA_PROFILE=%q\n' "$cuda_profile"
} >"$environment_file"

printf 'RAM: '
awk '/MemTotal:/ {printf "%.1f GiB total\n", $2 / 1024 / 1024}' /proc/meminfo
printf 'Working-root filesystem: %s\n' "$(stat -f -c %T "$cloudlab_root")"
df -hP "$cloudlab_root" | awk 'NR == 2 {print "Disk: " $2 " total, " $4 " available"}'

command -v nvidia-smi >/dev/null || die "nvidia-smi is unavailable on this node"
printf 'NVIDIA GPUs:\n'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvidia-smi | awk '/CUDA Version:/ {print "NVIDIA driver CUDA capability: " $0; exit}'
if command -v nvcc >/dev/null; then
    nvcc --version | awk '/release/ {print "CUDA toolkit: " $0}'
else
    printf 'CUDA toolkit: nvcc unavailable (the locked PyTorch wheel supplies its runtime)\n'
fi

if ! command -v uv >/dev/null; then
    cat >&2 <<'EOF'
uv is unavailable. Install it explicitly with the official command, then rerun:
curl -LsSf https://astral.sh/uv/install.sh | sh
EOF
    exit 2
fi
printf 'uv: %s\n' "$(uv --version)"
printf 'Environment file: %s\nRun: source %q\n' "$environment_file" "$environment_file"

if [[ $mode == check ]]; then
    printf 'Check complete; no dependencies were installed. Use --sync to install the lock.\n'
    exit 0
fi

cd "$repo_root"
uv sync --locked --extra "$cuda_profile" --group dev --group lens --group qwen
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/environment_preflight.py --require-cuda
printf 'Locked CUDA environment is ready. No model or dataset was loaded.\n'
