# A8 v2 execution and cleanup

## Completed run and later preservation

The original H100 run completed all 24 pilot and 200 evaluation photos on
October 30. The scientific runner ended at **3:31 PM Central**; the guest observed
job exit code zero and subsequently published the complete private archive.
Evaluation has 4,400 completed logical records, including 400 sham aliases of
4,000 physical assessments. The full pilot independently passed before admission.
Current results and audit records are in the
[result report](../results/experiment-a8-v2/README.md) and
[execution record](../results/experiment-a8-v2/execution.json).

The local monitor did not complete preservation or the backup cancellation.
The unused October 31 reservation elapsed without a recorded continuation launch.
Both leases are terminated. At the recorded 4-SU/hour rate, the eight reserved
hours imply 32 SUs; actual billing was not independently checked. The additional
slot must not be described as canceled or as another four hours of inference.

On November 5 Central, the final 16,608,407,958-byte archive was recovered from
private hidden cloud storage, checked against SHA256 and service SHA512, and
safely extracted locally. Fresh API reads verified the original server absent
and all remaining project volumes older than the A8 launch. After the user's
explicit approval, the expired A8 worker credential and unused A8 security group
were deleted and their absence independently verified. No unrelated volume or
historical backup was deleted.

### CPU replay environment

The first local macOS ARM64 replay stopped at evaluation photo ordinal 13
(zero based): the clean input hash matched, while the polygon mask, overlap
fractions and masked input hash differed. The original failed audit log is retained
privately. The pinned Pillow version alone did not give identical polygon
rasterization across the two builds.

An isolated build of **Pillow 12.3.0** with `CFLAGS=-ffp-contract=off` reproduced
**all 400 prompt-pair token maps and all 800 clean/masked input hashes exactly**.
The complete artifact audit uses this build with the original report code,
tolerances, scientific producer and saved artifacts. No GPU cell was rerun.
This is an observed reproduction fix; compiler contraction was not isolated from
every other build difference. Pillow's scanline implementation uses float edge
slopes and multiply/add expressions; see the
[pinned upstream source](https://github.com/python-pillow/Pillow/blob/12.3.0/src/libImaging/Draw.c).

To reproduce this host environment without replacing the project environment:

```sh
CFLAGS=-ffp-contract=off uv pip install --python venv/bin/python \
  --target "$A8_PILLOW" --no-deps --no-binary pillow pillow==12.3.0
PYTHONPATH="$A8_PILLOW:$PWD/src" HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  venv/bin/python -m vlm_jspace.scaled_report \
  --run "$RUN" --dataset-root "$DATA" --materials "$A6" \
  --stage evaluation --output "$EVALUATION_REPORT"
```

Set `A8_PILLOW` to a new private or temporary directory and `HF_HOME` to the cached
pinned processor/config. The source archive hash and tested binary hash are in
[provenance.json](../results/experiment-a8-v2/provenance.json). The auditor still
requires exact input hashes and maps; the build change does not waive a mismatch.

The sections below retain the original execution plan and authorization history.

## Approved additional four hours

On October 30 the user instructed: **"Add additional 4 hours."** The cumulative
authorization is now **eight H100 hours / 32 SUs**, with one GPU at a time.
Chameleon rejected both extension of the current host and an immediately adjacent
four-hour reservation with `Not enough hosts available`. An API-confirmed backup
reservation is **October 31, 1:26–5:26 AM Central** (06:26–10:26 UTC). The current
job's October 30, 4:53 PM deadline remains in force; there is a gap between leases.

The private continuation monitor cancels the backup before it starts if the initial
evaluation completes. Only a resource-budget stop permits automatic continuation;
failed scientific cells are preserved and are not retried automatically. Once the
initial archive has been verified locally and in private cloud storage and the
first GPU has been released, the next phase can reuse completed cells/captures and
finish missing conditions. It uses the exact original producer `4c9a380`, prepared
manifest, 200-photo cohort and methods. No fitting or outcome-based selection is
introduced. Native-state replay, numerical checks and independent auditing remain
required. Parent protocol/archive hashes are recorded with the continuation.

Each lease and approval retains the frozen four-hour/16-SU phase profile. The
additional authorization records the cumulative eight-hour/32-SU ceiling. Final
analysis uses one record per photo/prompt/condition, including records carried
forward from the first phase. Copying saved cells does not create new independent
observations. Continuation completion/failure/budget guard cases and job shell/
embedded-Python syntax were checked before enabling the monitor. See the
[budget amendment](../results/experiment-a8-v2/budget-extension.json) for timing and status.

## Initial execution profile

User authorization: **up to four H100 hours / 16 SUs total**, one GPU and one queue.
Freeze source/config/preparation and record the exact user authorization in a
private approval JSON before creating the lease. Preserve all historical runs.
No second paid attempt is implied if this lease fails or expires.

## Private CPU preparation

All variables below point outside Git. `A6` is the audited full-J attempt03 private
`run-01`, `A5` the audited A5 run, `A7` its immutable preparation, `HISTORY` the
October 2 private records, and `DATA` the local CarDD root. Paths are operator
inputs, not licensed dataset material to commit.

```sh
export HF_HOME=/path/to/private/huggingface
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
python -m vlm_jspace.scaled_analysis \
  --a6-run "$A6" --a5-run "$A5" --validation-records "$HISTORY" \
  --readout-matrix results/h100-2026-10-02/fixed-validation-class-layer.csv \
  --output "$RETROSPECTIVE"
python -m vlm_jspace.scaled_prepare \
  --config configs/experiment-a8-v2.json --a6-run "$A6" --a7-prepared "$A7" \
  --dataset-root "$DATA" --historical-records "$HISTORY" --output "$PREPARED"
```

Use new output directories; preparation cannot overwrite a frozen cohort. No GPU
or model weights are required. The pinned processor configuration must be cached.
Verify 224 unique selected photos, 24/200 allocation, exposure2072, test_unused,
all file/material hashes and the exact config. Stage TRAIN only, never test files.

## Resource plan and forecast

Reuse existing private, hidden TRAIN archive and full-A6 result archive after
checking active status, content SHA256, service SHA512 and privacy. Stage source
bundle, preparation and the approval before GPU time. Download the locked model
revision on the guest once. One full H100 has sufficient expected memory: prior
A6 measured ~16.8GB peak allocation before the two ~2.17GB dictionaries; plan
**25–40GiB allocated**, subject to actual photo length and measured peak. Require
native BF16, no MIG, ≥75GiB VRAM, no other compute processes and ≥16GiB disk reserve.
Use a **200GiB owned boot volume** for model/env, TRAIN, A6 source archive,
captures/edits and durable checkpoint/archive copies. Storage is separate from
H100 service-unit accounting; record the allocation and delete it after verified
preservation. The [current Chameleon rate](https://chameleoncloud.org/learn/frequently-asked-questions/)
is4SU/hour for `g1.h100.pci.1`, and KVM storage is not charged SUs. No floating IP
or additional reserved network is used. The GPU cap is four hours ×4SU/hour =16SUs.

Prior A6 engineering assessments measured ~2.68 seconds; A7's complete runner was
535 seconds for192 science cells plus18 engineering units. These are references,
not an A8 speed guarantee. At2–3 sec per full assessment, evaluation generation/
scoring alone is2.22–3.33h, before decompositions and buffers. Consequently the
full design may not fit. The approved first step is representative engineering;
the runner must not assume linear scaling from a single easy cell.

Pilot timings include actual capture/mapping, all four decompositions and the ten
physical core assessments per prompt. Remove only the extra separate sham/zero/
copy/final-block checks from the forecast work unit. Forecast class-weighted
seconds/photo ×80/60/60 ×1.25. Reserve1200sec before lease end for archives/cleanup;
setup time and audit time already reduce the remaining deadline. Disk and wall
deadline are checked at every condition/pair. The entire200-photo forecast must
fit before evaluation starts. If rejected, save `large-study-forecast.json`, preserve
pilot, release resources and present cost/precision choices. Do not replace200
with10, or run an unapproved second lease. Report actual pilot conditional N;
engineering observations cannot become the primary scientific sample.

## Approval and exact GPU command

The private approval must bind: study, approved=true, max_h100_hours=4,
max_service_units=16, gpu_count=1, producer_commit, config_sha256,
prepared_manifest_sha256, new_jacobian_fitting=false, lease_starts_at,
lease_ends_at, and the verbatim authorization source. Include snapshot/volume/
lease ownership IDs in a separate private ledger. Never store credentials in Git.

Use a clean checkout of the committed A8 branch with locked dependencies:

```sh
uv sync --locked --extra cu126 --group dev --group lens --group qwen --group demo
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/srv/vlm/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -u -m vlm_jspace.scaled_run \
  --config configs/experiment-a8-v2.json --prepared "$PREPARED" \
  --materials "$A6" --dataset-root "$DATA" --output "$RUN" \
  --resource-approval "$APPROVAL" --reservation-ends-at "$LEASE_END_ISO"
```

This one command runs the24-photo pilot, independent CPU audit and forecast gate,
then the full200-photo study **only if admitted**. It has no smaller-cohort flag.
Repeated invocation resumes complete cells under the same input/approval/deadline;
it does not authorize a new lease. A failed cell remains immutable.

Audit/report on a CPU host with the pinned processor/config cached:

```sh
python -m vlm_jspace.scaled_report --run "$RUN" --dataset-root "$DATA" \
  --materials "$A6" --stage pilot --output "$PILOT_REPORT"
python -m vlm_jspace.scaled_report --run "$RUN" --dataset-root "$DATA" \
  --materials "$A6" --stage evaluation --output "$EVALUATION_REPORT"
```

Do not claim replay performs new CPU neural-network inference. Copy only reviewed
aggregate JSON and PNG/SVG figures into Git. No photos, identities, raw generations,
tokens, coefficients, native states or component tensors are public artifacts.
The figure generator uses actual saved measurements for eight requested views;
missing conditions are labeled through report counts, never simulated.

## Dispatch, interruption and preservation

Use the existing Chameleon outbound-only guest-worker pattern: private project
network, egress-only security group, SSH service/socket disabled, no floating IP,
temporary scoped credential expiring after lease, systemd hard shutdown before
lease end. Keep app-credential/token/bootstrap/user-data files outside archives.
Fetch inputs over authenticated HTTPS and verify SHA256 before extraction. Source
bundle cloning must specify its branch (bundles need not expose a HEAD ref).
Record hardware/driver/PyTorch/CUDA, checkpoint hashes, source/lock/config/prepared
hashes and real start/end times. Private Glance backups must remain hidden/private.

Checkpoint after pilot and periodically during evaluation; skip `.tmp` files.
Atomic cells/captures may be archived while running but unfinished pairs remain
missing, with planned denominators intact. On any error preserve the failed
attempt, log and partial artifacts; never overwrite historical evidence.

Before teardown: publish a complete private archive, verify its active/private/
hidden metadata and SHA512; download locally, verify SHA256/SHA512/byte count and
safe extraction. Two verified copies precede deletion. Then delete only the owned
server/boot volume, end the owned lease, remove owned security group and revoke
the temporary credential. Verify absence independently through a fresh connection;
eventual consistency may require another read. Retain backups/ownership ledger.
If local transfer cannot finish before lease end, retain the verified private cloud
copy and complete local verification before deleting any remaining volume.

The final execution record must distinguish source readiness, a started pilot,
completed pilot, forecast admission/rejection, partial evaluation and completed
audited evaluation. A configured or queued run is not a completed experiment.
