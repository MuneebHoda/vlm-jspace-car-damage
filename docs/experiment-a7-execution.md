# A7 execution proposal and preservation procedure

Execution record: the user separately approved the exploratory exposure amendment
and one-hour H100 run on 2026-10-30. All 192 scientific cells and independent
replay completed; owned compute resources were released by 11:47:39 AM Central.
See the [audited results](../results/experiment-a7-v1-h100/README.md). The proposal
below remains a record of the plan, not standing authorization for another run.

**No reservation, instance, GPU inference, paid work, or publication is authorized
by this document.** The current deliverable is preparation. Execute the GPU
section only after a separate approval of the concrete plan, exposure review,
producer commit and prepared-manifest hash. Do not copy `approved: false` to true
without that approval. The [protocol](experiment-a7-v1-h100.md) defines science.

## Resources and expected duration

Request one full PCI-passthrough H100 80 GB, one visible device and one queue.
The prior successful environment was Chameleon's `g1.h100.pci.1`; confirm the
available flavor and its actual GPU memory before approval. Recommend at least
8 vCPUs, 64 GiB host RAM, 100 GiB persistent disk, and 60 GiB initially free for
the pinned checkpoint/environment plus outputs. Preserve a 2 GiB free-space
reserve throughout. No Jacobian, SVD, prototype fitting or model training is
allowed: maximum new fitting time is zero.

The deterministic planning estimate is **2,812.5 seconds (46 min 52.5 s)**:
210 assessments × 5 s × 1.25 + 600 s setup + 900 s preservation. The 210 comprise
192 scientific cells and 18 engineering checks. Five seconds is a planning floor,
not a measured A7 inference speed. A one-hour reservation is the proposed initial
budget if the pinned environment/checkpoint and train data are already staged.
Cold downloads are outside this estimate and must be included in an approved
reservation if needed. Do not promise an exact observed completion time.

The engineering gate measures all 18 checks; use at least the 5 s floor or the
observed elapsed seconds/18, whichever is larger. Science starts only if
`192 × measured_rate × 1.25` fits before reservation end minus 15 minutes.
Recheck admission per photo/prompt, disk reserve and cumulative runtime before
new cells. Preserve partial work and stop when admission fails; do not extend
or reserve another GPU automatically. A later approval may allow up to four
hours and 16 project SUs; the software cap does not authorize that allocation.

Chameleon's [official FAQ](https://chameleoncloud.org/learn/frequently-asked-questions/)
(checked 2026-10-30) lists `g1.h100.pci.1` at four SUs/hour. The one-hour proposal
therefore budgets four SUs for the GPU VM. Verify ancillary reservations and the
actual project quote separately; reserved time is charged even when unused.
No current availability or new allocation was checked or acquired.

## Prepared private inputs and CPU commands

Current private handoff on the preparation machine:
`/Users/muneebhoda/.local/share/vlm-jspace/experiment-a7-preparation-v1/prepared`.
The candidate manifest SHA256 is
`a5fb84d92e19fc12241a8f0d16921745bc4e59638c15bf428db0f4126b1be3b8`.
The parent retains the additional-exclusions input. This candidate still needs
review of other team experiment memberships. No new scientific outcomes exist.

To reproduce preparation from original private inputs on this machine:

```sh
A7_PRIVATE=/Users/muneebhoda/.local/share/vlm-jspace
A7_A6_RUN="$A7_PRIVATE/experiment-a6-jspace-h100-attempt03-results-59f0cb25-f78a-42d2-af06-d8d37c410dfb/private-results/run-01"
venv/bin/python -m vlm_jspace.reusable_run prepare \
  --config configs/experiment-a7-v1-h100.json \
  --prototype "$A7_PRIVATE/experiment-a6-handoff/training-only-prototype.pt" \
  --exposure "$A7_PRIVATE/experiment-a6-handoff/exposure-a1-a6.json" \
  --additional-exclusions "$A7_PRIVATE/experiment-a7-preparation-v1/additional-exclusions.json" \
  --training-source "$A7_A6_RUN/training-source.json" \
  --dataset-root /Users/muneebhoda/Datasets/CarDD \
  --output /private/tmp/a7-prepared-reproduction
venv/bin/python -m vlm_jspace.reusable_run estimate
```

Use a new output directory. The preparation reads TRAIN annotations and selected
photo bytes, not the final test. For regression checks in a clean checkout:

```sh
uv run --frozen --extra cpu --group dev --group qwen --group demo pytest -q
uv run --frozen --extra cpu --group dev ruff check src tests
uv run --frozen --extra cpu --group dev mypy
```

The current local workspace also contains unrelated, untracked macOS ` 2` copies;
validation here explicitly selects tracked sources/tests plus the new A7 files.
Do not transfer those copies or use this dirty checkout for execution. Make a
clean checkout of the reviewed A7 commit, including its Git history for audit.
Keep the environment, model cache, licensed TRAIN data and private raw artifacts
outside that worktree. Transfer only the TRAIN annotation file and TRAIN photos
needed for deterministic eligibility/selection; do not stage the final test split.

## Separately approved GPU execution

Before requesting resources, resolve known exposure memberships, confirm previous
A6 resources are released using the cloud inventory, and review the exact producer
and manifest. Record the project, region, lease, instance, boot volume, any private
backup, network/security-group and scoped-credential IDs in a private ownership
ledger. Do not reuse or alter a collaborator's active GPU or queue.

After approval, on the single approved GPU host, stage the reviewed prepared
directory and a private approval file outside Git. The approval template is
[`approval-template.json`](../results/experiment-a7-v1-h100/approval-template.json).
Bind its `producer_commit` to `git rev-parse HEAD`, and its config/manifest hashes
to the exact staged bytes. Set the approved hours/SUs and named scientific
reviewer, and record the exposure and previous-resource checks honestly.

Install the same locked CUDA extra/environment used by A6, for example:

```sh
UV_PROJECT_ENVIRONMENT=/srv/a7-env uv sync --frozen --extra cu130 --group dev --group qwen --group demo
```

Do not silently change dependencies to fix a hardware mismatch. Resolve it before
science and bind any revised producer/environment to a new review. Cache the
pinned model snapshot before the bounded run; the preflight rejects missing or
changed model shards. The following paths describe the proposed host layout:

```sh
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/srv/model-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONPATH="$PWD/src"
export MPLCONFIGDIR=/srv/a7-private/matplotlib-cache

# Set this to the approved reservation's real timezone-qualified end timestamp.
: "${A7_RESERVATION_END:?Set the actual approved reservation end}"
/srv/a7-env/bin/python -m vlm_jspace.reusable_run run \
  --config configs/experiment-a7-v1-h100.json \
  --prepared /srv/a7-private/prepared \
  --resource-approval /srv/a7-private/approval.json \
  --dataset-root /srv/CarDD \
  --output /srv/a7-private/run-01 \
  --reservation-ends-at "$A7_RESERVATION_END"
```

The runtime enforces full H100 memory/BF16, absence of competing compute processes,
single local GPU lock, clean committed sources, model/processor hashes, deterministic
train-only cohort, and engineering parity/norm/scope gates. Inspect
`engineering.json`, `execution.json`, `admission-science.json`, subsequent pair
admissions, and the immutable cell inventory. `completed.json` means the planned
192 records exist; inspect statuses for unavailable controls and failures.
Do not conflate that marker with a positive result or a passed independent audit.

The exact same command can resume an interrupted, otherwise unchanged run within
its same approved reservation. It will not overwrite completed outcomes or retry
failed cells. A different deadline/approval/producer needs a separately reviewed
attempt; preserve the earlier attempt first. Never delete failures to get a clean
inventory or continue after a failed parity/norm gate.

## Audit and actual-data report

Perform CPU replay after preservation, preferably on the local machine to avoid
using paid GPU time. The pinned processor/tokenizer/config must already be cached;
retain the offline environment flags above. This command loads no model weights
and performs no new model inference:

```sh
/srv/a7-env/bin/python -m vlm_jspace.reusable_report \
  --run /srv/a7-private/run-01 \
  --dataset-root /srv/CarDD \
  --output /srv/a7-private/report-01
```

It emits audited `aggregate.json`, `lamp-reporting.png` and `.svg` using real saved
cells. Choose a new output directory. Independent replay uses the committed
producer source from local Git history and immutable numerical sidecars. Partial
science after a passed engineering gate retains missing-cell accounting. A run
that failed before engineering passed is a preserved engineering failure, not a
scientific report. A second contributor must review the audit and exposures before
publication. Only approved aggregate summaries/figures may later enter Git.

## Preserve first; teardown exact owned resources last

At reservation end minus 15 minutes, stop new cells and preserve the entire private
run, including prepared inputs, engineering artifacts, input states, edit rows,
source/config/model hashes, failures, admission decisions, accounting and approval.
Do not include secrets or checkpoint weights in the result archive. Example on
the GPU host after the process has stopped:

```sh
tar -C /srv/a7-private -czf /srv/a7-private/a7-run-01.tar.gz run-01 approval.json
sha256sum /srv/a7-private/a7-run-01.tar.gz > /srv/a7-private/a7-run-01.tar.gz.sha256
```

Copy archive and checksum to the authorized local private result store; verify
the checksum and archive readability there. Also preserve a private cloud backup
under the existing project preservation workflow, and independently download/hash
its bytes before deleting the compute disk. Record archive byte count, hash,
cloud-backup identity/visibility and local verified location in the ownership ledger.
Verify the backup is private and retained rather than published. A checksum of
only the upload input is insufficient verification of the remote copy.

Only after both copies verify: stop/delete the exact owned instance; delete its
owned boot/data volume and lease; release its owned floating IP/network/security
group if unused; revoke its scoped temporary credential. Keep approved private
result backups. Use a fresh cloud inventory check to confirm the recorded compute,
volume and lease IDs are gone, no residual GPU reservation remains, and no owned
billable network resource remains. Reconcile actual project usage separately.
Never bulk-delete project resources. If preservation fails, stop science and
resolve preservation within the approved limit; do not silently extend costs or
destroy the sole result copy. This implementation performs no cloud teardown.
