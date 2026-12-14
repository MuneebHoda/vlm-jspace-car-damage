# A10 executable preparation: early J component versus remainder

**Execution update, 2026-11-13.** The user approved one four-hour full-H100 run,
at most 16 service units, and separately approved one two-hour CPU preparation,
at most 0.6 service units. Existing-user sign-in was renewed. The exact preserved
A6, A8, audited/original A9 and TRAIN image metadata match recorded provenance;
no raw archive, model or dataset was fetched to the Mac. Original archives and
records remain unchanged.

Full archive bytes were recovered and hash-verified on Chameleon for compatible
A6 attempt 03 (`59f0cb25-f78a-42d2-af06-d8d37c410dfb`, 4,910,591,060 bytes),
A8 (`35d21e08-2361-4063-bcb2-c4f56df024c7`, 16,608,407,958 bytes), and audited
A9 (`af9d87dd-c745-424a-91ea-5beb93ca2942`, 30,100,814,250 bytes). The separate
original A9 GPU archive and TRAIN archive had their existing service metadata
verified; they were not fetched during CPU preparation. Full identifiers and
SHA256/SHA512 provenance are in
[execution-access.json](../results/experiment-a10-remainder-v1/execution-access.json);
the completed recovery/preparation publication is bound by
[cpu-ready-record.json](../results/experiment-a10-remainder-v1/cpu-ready-record.json).

The H100 reservation is confirmed for **Sunday November 15, 5:30–9:30 PM Central**
(23:30 UTC through November 16 03:30 UTC), lease
`61003796-58b6-4b29-9f2d-1332616fbe7b`. It is pending; no GPU has launched.
The two earlier HTTP-400 rejections were reconciled without replacement compute.

The CPU work completed within the original Friday November 13, 11:43 AM–1:43 PM
Central allocation, lease `2ed0c98d-3558-4ef3-8e66-2249a9fa4e3f`. Recovery,
the saved-record join, and data-bound preparation passed. The original private
publication was verified before the same disk was handed to a sequential CPU
label audit. Its plain 10,622,076-byte aggregate narrowly exceeded the 10-MiB
export guard; a publication-only repair compressed the identical bytes to
149,578 bytes. No measurements were rerun for that repair. No extra CPU lease,
volume, concurrent worker, model/TRAIN download or inference was added. The
working VM/volume/security group and CPU lease are released; a fresh inventory
shows zero project servers and the original three unrelated volumes unchanged.

The [saved evidence report](../results/experiment-a10-remainder-v1/saved-evidence-report.md)
contains the full 200-photo A8 and same-60-photo A9 comparisons, all reporting
strata/native failures, method overlaps, exact joint recovery/correct-label-loss
counts, disagreement labels absent from both baselines versus already present,
class results, natural/applied norms, recorded multipliers and BF16 rounding.
Only nine approved aggregate files were collected. Private per-photo records and
original/derived archives remain on Chameleon. The independent label audit
validation passed all 1,318 tables, with zero unknown measurements or exposed
photo identifiers. Two new Matplotlib figure sets passed visual inspection.

The actual prepared manifest is
`b249dbaf143613a80252823373668078f06fd35305304cd4db07ff9a12934ac4`.
The 82-file scientific source inventory and frozen configuration remain unchanged.
The final execution-control suite passed **201 tests**; Ruff lint/format and
strict typing of all ten execution scripts passed. The earlier full scientific
CPU suite passed 627 tests with one SDK-dependent skip. No new GPU result exists.

Sunday is now data-bound ready. The immutable `ready.json` privately binds the
completed CPU publication, original shared worker, separately tested reuse
wrapper and audit helper. On Chameleon the wrapper revalidates preparation
against recovered parent bytes, carries over no old phase markers, and leaves
reference replay, model pin, four new conditions and raw-before-audit preservation
unchanged. Its extra label audit includes all four new conditions after inference;
the safe export is bounded lossless gzip. The actual generated condition labels
remain unmeasured until the approved GPU execution.

The tested local supervisor is registered as
`~/Library/LaunchAgents/org.vlm-jspace.a10-sunday.plist`, starting Sunday at
5:15 PM Central. It uses only existing login access, checks the exact reservation
and frozen inputs, launches at most one GPU when ACTIVE, and collects allowlisted
aggregates before scoped cleanup. Transient preflight errors retry until 5:25 PM;
persistent unready state triggers a prestart cancellation attempt. Initial
RunAtLoad correctly returned waiting with no resource action.

Existing cached login grants expire after 24 hours. The separately registered
`org.vlm-jspace.a10-auth-maintenance` job renews only that existing access hourly
while this Mac is awake/online; its first live renewal succeeded. It never starts
a device authorization flow or creates credentials, and removes its own hourly
job after November 16 03:40 UTC. If the Mac is offline for more than 24 hours,
normal sign-in may need renewal before Sunday 5:15 PM Central. No further GPU
approval is needed. macOS required an administrator password to schedule a wake;
that step remains unconfirmed. The Mac must be logged in and online for the
supervisor. It holds an idle-sleep assertion once running. Reservations are
charged even if the launcher cannot run; the local supervisor cannot cancel
while this Mac is offline.

Current records are `cpu-execution.json`, `gpu-schedule-status.json`,
`final-resource-inventory.json`, `execution-source-freeze.json`,
`label-audit-validation.json`, and `execution-resource-estimate.json` under
`results/experiment-a10-remainder-v1`. Earlier preflight/capacity records remain
historical snapshots.

```sh
CHAMELEON_PYTHON=/Users/muneebhoda/.local/share/vlm-jspace/chameleon-client/bin/python
# Installed Sunday supervisor; outside its fixed execution window this only waits.
"$CHAMELEON_PYTHON" scripts/chameleon_a10_schedule.py \
  --output results/experiment-a10-remainder-v1/completed
```

For manual supervision of this existing reservation (not a replacement):

```sh
"$CHAMELEON_PYTHON" scripts/chameleon_a10.py status
# Only when the exact approved reservation is ACTIVE:
"$CHAMELEON_PYTHON" scripts/chameleon_a10.py launch
"$CHAMELEON_PYTHON" scripts/chameleon_a10.py collect \
  --output results/experiment-a10-remainder-v1/completed
"$CHAMELEON_PYTHON" scripts/chameleon_a10.py cleanup
```

These are sequential gates. Booking commands must not be repeated as substitutes
for supervising an accepted reservation. Chameleon returns a generated flavor ID
for the reservation; the operator verifies its original full-H100 specifications
and uses that reserved ID for Nova.

Saved-record and label analyses are complete. This preparation is **not an
executed A10 GPU intervention result**.
The configuration is frozen in `configs/experiment-a10-remainder-v1.json`.
Artifact recovery, data-bound preparation and execution status remain separate from source readiness.
See `results/experiment-a10-remainder-v1/artifact-access.json` for the actual access
check, `verification.json` for checks run, and `resource-estimate.json` for the
measurement-based estimate. The execution update above supersedes their earlier access and resource status.

The original A8 200 evaluation photos and 24 separate pilot photos, both prompts,
original J-OLS25 coefficients/dictionary, K25, post-block-0 localized visual-token
site, gray corruption and pinned BF16 checkpoint remain fixed. There is no fitting,
outcome screening, new layer search, neuron analysis or final-test access.

**Existing versus new measurements.** The A8/A9 generated answers, components,
application records and actual BF16 rows already exist. Their photograph-level
join, overlap tables, collateral-label transitions and scaling replay are saved
artifact analysis. The four new conditions below require future model inference:

| New condition | Edit before its single BF16 cast |
|---|---|
| `natural_j` | Saved unscaled original J-OLS25 reconstruction, scale 1 |
| `natural_remainder` | Clean-minus-masked change minus that unscaled reconstruction, scale 1 |
| `matched_remainder` | Same remainder, matched to that pair's actual natural SVD25 BF16 norm |
| `matched_full` | Full clean-minus-masked change, matched to that same norm |

The unscaled decomposition identity uses explicit FP64 `rtol=atol=1e-12` checks.
One-shot full restoration must reproduce the saved clean BF16 rows exactly.
Separately rounded edits are never summed. Existing BF16 norm tolerance `.001`
and output parity tolerance `1e-5` are unchanged. Zero or unrepresentable matched
directions remain `unavailable`, with their application metadata preserved.

**Storage and access.** Keep original archives unchanged. Use a new private
derived directory outside Git, separate from the parent run, materials and dataset.
A9 raw archives, coefficients, generations, datasets and model weights stay on
Chameleon; do not use the Mac to fetch them. The previous workers were released.
A working existing account login is required for a fresh metadata check; an
existing authorized Chameleon CPU worker or separately approved CPU allocation
is required to run the A9 join. None is created by these commands.

Use the existing cloud-side verified fetch command only on an authorized worker
with valid existing access. Its `/root/a9-bootstrap.json` is the established A9
access guard, not a request to revive revoked credentials:

```sh
python -m vlm_jspace.position_cloudio fetch \
  --image-id 59f0cb25-f78a-42d2-af06-d8d37c410dfb \
  --sha256 cbaffda87588b144803167ed38a634253017f6e98453c79f753b28e7bbacd497 \
  --path "$PARENT_ARCHIVES/a6-full-j-attempt03.tar.gz"
python -m vlm_jspace.position_cloudio fetch \
  --image-id 35d21e08-2361-4063-bcb2-c4f56df024c7 \
  --sha256 8da047c9dab10664364994a964e729e7c5a1ab9a76fca7def7e0ed1b4e77e48d \
  --path "$PARENT_ARCHIVES/a8-results.tar.gz"
python -m vlm_jspace.position_cloudio fetch \
  --image-id af9d87dd-c745-424a-91ea-5beb93ca2942 \
  --sha256 95d8ad2a7c00779af3cd3be7f2e94ab6c44e5575113a3b94c1dc542c8f667bb7 \
  --path "$PARENT_ARCHIVES/a9-audited-results.tar.gz"
```

Fetch checks private/hidden/active metadata, byte count, SHA256 and service SHA512.
Extract only into new private directories using the existing safe archive process;
never overlay the original records. A9's audited run is `results/run-01` within
its archive. Locate the A8 run by its recorded `protocol.json` hash, not by assuming
that an empty former extraction directory is the only copy. Set `A6_MATERIALS` to
the original audited full-J A6 attempt03 `run-01`, containing the frozen dictionaries,
eligible-ID mapping, `basis.pt` and training-source lineage. Dataset images are not
needed for the saved-record analysis or preparation.

**Saved-record analysis command.** The A9 guard runs before any A9 reads. This
command joins every frozen evaluation photograph/prompt/condition and verifies
provenance, masks/maps, states, components and applied BF16 rows. It retains all
reporting strata and native failures. It writes private per-photo JSONL and
separate safe aggregate JSON/SVG outputs. Only reviewed aggregates may be
exported; do not recursively retrieve its output directory.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
python -m vlm_jspace.remainder_analysis \
  --a8-run "$A8_RUN" --a9-run "$A9_RUN" \
  --materials "$A6_MATERIALS" --output "$DERIVED/saved-record-join"
```

Omit `--a9-run` for an A8-only analysis. This never substitutes for the A9 join.
The output separates reporting from conditional recovery; annotation-disagreeing
labels already present clean/masked from newly introduced labels; and recovery
with/without other correct-label loss. Pairwise prompt outcomes and photo-level
outcome profiles, class summaries and scaling/rounding summaries remain explicit.

**Freeze data-bound inputs without inference.** On the authorized Chameleon
worker, `/root/a10-bootstrap.json` must identify `{"study":"experiment-a10-remainder-v1"}`.
This is a location/scope marker with no credentials. The operator must verify that
the machine is an approved Chameleon worker before installing it; the marker
does not authorize resources or inference. Use a new `PREPARED` directory:

```sh
python -m vlm_jspace.remainder_run prepare \
  --config configs/experiment-a10-remainder-v1.json \
  --a8-archive "$PARENT_ARCHIVES/a8-results.tar.gz" \
  --a8-run "$A8_RUN" --materials "$A6_MATERIALS" --output "$PREPARED"
```

Preparation hashes the full original A8 archive, verifies the exact parent protocol,
cohort, material and cell inventories, and freezes the reviewed producer source
digest. It does not open photographs, load model weights or run inference.
Its manifest provides the exact BF16 row payload estimate from selected-token
counts. Use a Git checkout with its index present: source freezing hashes tracked
Python files and the lockfile plus the three new modules and frozen configuration.
The current source can be reviewed without committing unrelated files.

**GPU command with a bound resource approval.** Explicit GPU execution approval is already recorded; no additional GPU approval is required for this frozen bounded run. The operator binds the completed preparation and accepted lease. For direct scientific-run use, copy the resource approval
template outside Git and bind its source/config/preparation hashes and actual finite
lease. `approved:false` deliberately prevents execution. Use only cached pinned
model files and the TRAIN dataset; no final-test staging. The runner books no
resources and extends no leases:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m vlm_jspace.remainder_run run \
  --config configs/experiment-a10-remainder-v1.json \
  --prepared "$PREPARED" --a8-run "$A8_RUN" --materials "$A6_MATERIALS" \
  --dataset-root "$TRAIN_DATA" --output "$DERIVED/remainder-run" \
  --resource-approval "$RESOURCE_APPROVAL" --execute
```

Three reference conditions (clean, masked, natural native copy) must replay the
saved tokens and likelihoods before the new conditions for each pair. Native
reporting failures are retained if replay is correct. The separate pilot also
checks physical sham/zero parity. Failed scientific cells remain immutable.

The maximum is **3,232 generation/scoring assessments**: 2,800 evaluation and
432 pilot. One complete pass also uses 896 clean/masked state-capture prefill
forwards; a resumed pair can repeat its capture checks. Completed generation/scoring
assessments are not repeated. The four
reused compact controls contribute 1,792 referenced logical records and no new
independent observations. At most one GPU is allowed, with a finite approval-bound
deadline and 20 minutes reserved for preservation; there is no automatic expansion.

After execution, the same analysis CLI accepts
`--remainder-run "$DERIVED/remainder-run"` to compute the frozen primary:
all-photo matched-J minus matched-remainder focal reporting. Average both prompts
within each photograph and use 2,000 paired photo bootstrap resamples, seed 17.
The primary is null unless all 200 evaluation photos have complete paired outputs;
missing counts, complete-case descriptions and worst-case bounds stay visible.
Natural-magnitude contrasts, conditional recovery, margins, class results and joint
recovery/collateral outcomes are secondary. Pilot results stay separate.

**Resource estimate.** A8 measured 9,154.786 runner seconds for 4,624 physical
assessments, about 1.980 seconds each including runner overheads. Linear scaling
to 3,232 gives 1.78 hours; a 25% buffer gives 2.22 hours. Adding assumed 30-minute
setup and 20-minute preservation originally gave about 3.06 hours. CPU recovery,
environment setup and source verification were first observed complete by
31.32 minutes. The revised conservative GPU setup allowance is one hour,
including unbenchmarked model/TRAIN download and CUDA environment work. This
gives **3.56 planning hours**; the accepted four-hour H100 window remains capped
at **16 SUs** at the rate checked November 13. See
`execution-resource-estimate.json`; this is an extrapolation, not a new-condition
benchmark. The completed CPU recovery/join/audit phases provide observation
bounds rather than precise phase benchmarks. New-condition generation lengths
and fresh GPU setup remain unmeasured. Do not promise completion from this
extrapolation.

The preserved compressed A6, A8 and audited A9 archives total 51,619,813,268 bytes.
After all parent archives, extraction and the CPU environment, 63.67 GiB remained
free on the actual 200-GiB working volume. Model/TRAIN staging is still GPU-only
and pending. Keep 16 GiB free plus space for a verified derived-output archive. Preparation reports
the exact minimum new tensor payload; that is not a complete disk-space forecast.

**CPU checks on macOS.** Use a temporary environment without changing the project
or old experiment environments:

```sh
UV_PROJECT_ENVIRONMENT=/private/tmp/remainder-study-venv \
uv sync --locked --offline --extra cpu --group qwen --group demo --group lens
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/private/tmp/remainder-study-venv/bin/python -m pytest -q \
  tests/unit/test_remainder_run.py tests/test_remainder_analysis.py \
  tests/test_scaled.py tests/test_compact.py tests/test_compact_run.py \
  tests/test_position.py tests/test_position_storage.py \
  -o cache_dir=/private/tmp/remainder-pytest-cache
```

These are synthetic/model-free tests. The real saved-record join and data-bound
preparation were separately completed on Chameleon as recorded above. The GPU
scientific comparison remains pending.
