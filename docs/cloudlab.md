# Manual CloudLab GPU workflow

CloudLab is a user-operated remote compute target. Nothing in this repository
connects to it, provisions a service, downloads CarDD, or supplies credentials.
The workflow is:

```text
local Mac/Codex -> committed Git state -> rsync checkout -> CloudLab execution
-> external run artifacts -> rsync back to Mac -> reviewed aggregates only in Git
```

## One-time SSH alias

Add an alias to the local `~/.ssh/config`; do not add that file or its values to
this repository:

```sshconfig
Host cloudlab-jspace
    HostName <assigned-host>
    User <assigned-user>
```

CloudLab access material stays in the local SSH configuration/agent. The examples
below deliberately contain no real host, user, key, or dataset path.

## Sync one committed checkout

Commit and push the intended experiment state first. GitHub is the durable source
of truth; record the SHA shown by the second command.

```bash
git status --short
git rev-parse HEAD
git push
```

Only sync when `git status --short` is empty. From the repository root on the Mac:

```bash
rsync -az --delete \
  --exclude='.venv/' \
  --exclude='venv/' \
  --exclude='.local-learning/' \
  --exclude='runs/' \
  --exclude='.cache/' \
  --exclude='.huggingface/' \
  ./ cloudlab-jspace:~/vlm-jspace-car-damage/
```

`.git` is intentionally copied. It lets manifests and preflight record the exact
commit and dirty state. On CloudLab, confirm `git rev-parse HEAD` matches the local
SHA and `git status --short` is empty before treating any run as reproducible.

## Bootstrap node-local storage

SSH to the allocated GPU node, enter the checkout, and inspect it before installing:

```bash
ssh cloudlab-jspace
cd ~/vlm-jspace-car-damage
./scripts/cloudlab/bootstrap.sh --check
./scripts/cloudlab/bootstrap.sh --sync
```

The script accepts Linux x86-64 only, requires `nvidia-smi`, reports OS, GPU,
driver/CUDA capability, RAM, and disk, and chooses a writable non-network `/local`
or `/scratch` only after probing it. Set an absolute
`VLM_JSPACE_CLOUDLAB_ROOT` first when the site provides a different node-local
mount. It derives `HF_HOME`, `VLM_JSPACE_ARTIFACT_ROOT`, the uv cache, and the uv
environment beneath that root unless they were explicitly set.

`--check` installs nothing. If uv is missing, the script prints the exact official
installer command and exits; installation remains an explicit user action.
`--sync` installs the locked `cu130` dependency profile (or `cu126` when
`VLM_JSPACE_CUDA_PROFILE=cu126`) and runs the CUDA-required
doctor. It does not load a model or dataset. Source the exact environment-file
command printed by bootstrap before running experiments.

The CUDA 13.0 wheel is the CUDA build locked for the repository's PyTorch release.
If the allocated node's driver cannot run it, choose a compatible CloudLab image or
node; do not make an unrecorded package substitution.

Do not use project NFS as the primary model cache, dataset, or high-throughput
artifact location. Node-local storage is faster, but it is ephemeral.

## Preflight and long jobs

Run the preflight after sourcing the generated environment file:

```bash
./scripts/cloudlab/preflight.sh
```

It writes a path-free environment summary, concise GPU/driver/VRAM data, Git state,
filesystem capacity, package doctor output, and the CUDA-required doctor exit code
under the external artifact root. Save the printed preflight ID. `cuda_visible`,
`qwen_validated`, and `jlens_fit_validated` are distinct: preflight can establish
the first and deliberately leaves both model/lens validations false.

Use `tmux` so an SSH disconnect does not terminate a long job:

```bash
tmux new -s jspace
# source the environment file printed by bootstrap, then run the command
```

Detach with `Ctrl-b d`; return with `tmux attach -t jspace`. The existing issue #11
engineering check can be invoked explicitly on CUDA and directed to the external
artifact root:

```bash
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/verify_qwen_adapter.py \
  --device cuda \
  --artifact-root "$VLM_JSPACE_ARTIFACT_ROOT"
```

That opt-in command may populate `HF_HOME` with the pinned licensed checkpoint. It
uses project-authored synthetic images and does not require CarDD. Future issue #1
benchmark commands should remain in `src/vlm_jspace`/normal repository entrypoints
and write their manifest, aggregate metrics, and benchmark summary to the same
artifact root. The CloudLab scripts do not implement forward, activation-capture,
activation-gradient, or one-prompt lens-fit timing themselves.

## Build a review bundle and copy results home

Given the run ID and preflight ID printed by the commands above:

```bash
./scripts/cloudlab/collect.sh <run-id> <preflight-id>
```

`collect.sh` creates a small `review-bundles/` directory and `.tar.gz` containing
sanitized JSON summaries, Git state, JSONL counts/hashes, checksums, and an explicit
`REVIEW.json`. It uses an allowlist: weights, caches, CarDD/data bytes, raw tensors,
credentials, and `.local-learning` are never packaged. This is a REVIEW bundle,
not the canonical raw experiment archive.

On the Mac, replace the placeholder with the artifact root printed by bootstrap:

```bash
CLOUDLAB_ARTIFACT_ROOT='<artifact-root-from-bootstrap>'
mkdir -p cloudlab-artifacts/review-bundles
rsync -az \
  "cloudlab-jspace:${CLOUDLAB_ARTIFACT_ROOT}/review-bundles/" \
  cloudlab-artifacts/review-bundles/
```

Copy a full private run separately when needed; it remains outside Git and must be
reviewed/stored according to data and model licenses:

```bash
mkdir -p cloudlab-artifacts/private-runs
rsync -az \
  "cloudlab-jspace:${CLOUDLAB_ARTIFACT_ROOT}/<run-id>/" \
  cloudlab-artifacts/private-runs/<run-id>/
```

CloudLab node-local storage disappears when the experiment ends. Copy every
important private run and REVIEW bundle away before terminating or allowing the
node to expire. Only manually reviewed aggregate metrics, compact provenance, and
approved figures may be distilled into `results/` and committed; never commit the
downloaded artifact directories wholesale.
