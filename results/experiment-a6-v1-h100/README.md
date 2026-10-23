# Experiment A6 — compact restoration, authorized H100 run in progress

**A fresh single-H100 run is authorized and reserved for October 23, 2026,
17:15–21:15 UTC (12:15–4:15 PM Central).** Science stops by 20:30 UTC; the final
45 minutes are reserved for private preservation and cleanup. The immutable
corrected producer is `379af7280f7631517082d77e6a3555ae036100ee`. Its
70-cell GPU engineering gate passed at 2.74 seconds/cell and 15.7 GiB peak
VRAM. Corrected attempt 02 runs from 17:29 UTC with the original end/cutoff. See
[execution status](execution-status.json). No audited A6 GPU result or compatible
fitted block-0 Jacobian is available yet. This directory contains implementation/readiness evidence and genuine CPU
reconstruction measurements from previously saved A5 GPU states. It contains no
new behavioral restoration result. A5's actual lamp-region success selects A6's
post-block-0 lamp-region site prospectively; A6 does not select a site using its
own intervention outcomes.

The [first GPU attempt](attempt-01.json) stopped before screening: the A6
engineering adapter omitted the existing required `zero` argument. It saved 64
completed base/spatial records and one failed compact cell, with no confirmatory
results or Jacobian fit. The private archive was hash-verified locally and in
cloud storage; independent cloud inspection confirmed the VM, disk, lease,
security group and scoped credential were released. The correction supplies
`zero=False` and has a real-adapter/BF16-hook regression test; no tolerances,
cohort rules or study methods change. A corrected immutable attempt will use
the original 21:15 UTC end and the same total four-hour / 16-SU cap.

The dedicated branch `research/experiment-a6-compact-jspace` starts from verified
A5 commit `7b4535a` / draft PR #42, which remains the explicit PR dependency. A4
has already merged into main (`5eb6eb1`). Earlier source trees, results, slides,
demonstrations and the frozen 374-image test set are preserved.

The [protocol](../../docs/experiment-a6-v1-h100.md) and
[config](../../configs/experiment-a6-v1-h100.json) define native copying, full
clean-minus-masked restoration, sham, training-only uncentered SVD, ordinary
vocabulary directions, a compatible new J-Space arm, and rank/actual-BF16-norm
matched random controls at **K=1,5,10,25**. Signed group pursuit uses shared support
across positions with independently signed per-position coefficients. Component
count, actual span/matrix rank, coefficient counts, post-cast rank/norm/rounding,
generated behavior and collateral labels remain distinct. Hook placement and
protected-coordinate checks reuse A5's tested implementation unchanged.

## What was actually measured on CPU

A5's 24 photographs were split before new reconstruction outcomes by a fixed hash
rule: **16 photos / 25 pairs for fitting**, **8 disjoint photos / 15 pairs for
development**. The fitting basis uses no development photos. The verified A1–A5
exposure union contains **367** photographs, including all screening and engineering
cases, rather than only eligible scientific pairs. The proposed new training
confirmation excludes them all; 122 lamp-positive photos remain by metadata.
This is not a global never-exposed claim for the legacy 600-photo readout study.

[CPU reconstruction](cpu-reconstruction.json), with prompts averaged within each
photo before cohort means:

| K | SVD relative error | SVD retained energy | Unscaled random retained energy |
|---:|---:|---:|---:|
| 1 | 0.8968 | 19.56% | 0.04% |
| 5 | 0.7909 | 37.40% | 0.13% |
| 10 | 0.7286 | 46.85% | 0.27% |
| 25 | 0.6419 | 58.74% | 0.71% |

At K=25, median within-photo relative error is **0.6301** and median retained
energy **60.30%**. This demonstrates partial cross-photo compression by a generic
SVD baseline, **not successful behavioral restoration**. The random numbers here
are unscaled CPU projection checks; the later GPU controls additionally match
their primary intervention's actual BF16 norm. Neither comparison is J-Space.

![CPU-only reconstruction measurements](cpu-reconstruction.png)

The [independent NumPy audit](independent-cpu-audit.json) reproduced **120 projection
cells**, separate within-photo aggregation, all **40 exact full-difference native
references**, and **60 SVD BF16 casts**. The largest projection-metric discrepancy
was `2.13e-14` (tolerance `1e-12`); native-copy and untouched-state errors were
exactly zero. No new model inference or test-image access occurred. The CPU fit
and reconstruction run took **4.53 seconds**. Validation and source hashes are in
[cpu-validation.json](cpu-validation.json).

## What is implemented and awaits audited GPU evidence

The older J100 supplies only blocks 19/22/26 and cannot become a block-0 dictionary.
Its layer-22/pre-generation intervention recovered **0/48** eligible pairs; K=25
whole-state reconstruction error averaged **0.9889**. That genuine negative result
uses a different site and target and is not a direct baseline for the new delta
errors above.

The new transport adapter follows the pinned [J-Lens contract](../../docs/methods/jlens-contract.md):
post-block 0 to post-block 27 before final norm, target-by-source orientation,
summed target VJPs, mean valid source positions (`skip16`, exclude final position),
then an equal mean of four clean fitting contexts. It first measures 16 VJPs on
real hardware; a complete 3,584-dimensional fit must pass buffered admission and
a twenty-minute cap. Partial rows, ordinary gradients and late J100 matrices are
never labeled a complete compatible fit. An infeasible J-Space arm stays blocked,
while separately labeled ordinary/SVD arms can proceed.

The runner freezes the fit material, native inputs, eligibility and complete
confirmation cohort before compact outcomes. Confirmation targets **8 new
training photos / at most 16 pairs**, under a 60-photo screening cap. All 27 patch
conditions plus two baselines remain on every pair: at most **464 scientific
slots**, plus **70 engineering cells / 44 identity comparisons**. Native-copy
failures, invalid JSON, ineligible cases and unavailable arms are retained. There
is no favorable-site or unlimited-K search.

The offline reporter independently reconstructs geometry, tensor lineage,
coefficients, exhaustive greedy-selection certificates, exact saved BF16 edits, generated
labels, collateral metrics and paired outcomes. Six real-measurement figures are
implemented and CPU-tested using synthetic fixtures. No unrun behavioral panels
are exported here. Ordinary and J-Space dictionary construction, actual generation,
best behavioral method/K, collateral improvements and empirical J-Space advantage
are all **unknown until the authorized execution and independent audit finish**.

## Resource proposal and executable entry points

[Proposal](resource-proposal.json): **one full H100, one execution queue, at most
four hours / 16 SUs, owned 150 GiB boot volume**. The forecast uses A5's measured
2.6173 seconds/engineering cell, a conservative five-second floor, measured A6 CPU
work, and at least 25% time buffer. New GPU Jacobian/dictionary/decomposition costs
are unknown and require the new admission gates; no measured A6 GPU timing is
invented. Planning allowances total about **3 hours 40 minutes**, including setup,
engineering and a final **45-minute preservation window**. The new measurements
may refuse fitting or science. The published single-H100 rate is
[4 SUs/hour](https://www.chameleoncloud.org/learn/frequently-asked-questions/).

Two full vocabulary dictionaries require about **4.05 GiB** together, with a
49 MiB Jacobian plus native states and reconstruction artifacts. Initial free
working space must exceed 100 GiB, with a 2 GiB durable reserve and archive
headroom. Fit-graph VRAM must be measured. All inputs, state vectors, coefficients,
individual answers and model-tagged future prototypes remain private. Private
input bundles and an authorization-gated reservation/worker/backup pipeline are
prepared locally; syntax checks do not create resources. The
[read-only capacity check](capacity-check.json) confirms A5 cleanup and zero A6
leases, not a guaranteed future slot.

```console
PYTHONPATH=src python -m vlm_jspace.compact_cpu \
  --a5-run "$A5_PRIVATE_RUN" --a5-archive "$A5_PRIVATE_ARCHIVE" \
  --a5-report "$A5_PRIVATE_AUDITED_REPORT" --output "$A6_PRIVATE_CPU_OUTPUT"

# Only after new explicit A6 authorization and measured resource admission:
PYTHONPATH=src python -m vlm_jspace.compact_run \
  --config configs/experiment-a6-v1-h100.json \
  --training-artifacts "$A6_PRIVATE_TRAINING" --a5-run "$A5_PRIVATE_RUN" \
  --dataset-root "$CARDD_PRIVATE_ROOT" --resource-approval "$A6_PRIVATE_APPROVAL" \
  --output "$A6_PRIVATE_RUN" --reservation-ends-at "$A6_EXECUTION_DEADLINE"

# Independent CPU audit/report after durable raw backup and GPU release:
PYTHONPATH=src python -m vlm_jspace.compact_report \
  --run "$A6_PRIVATE_RUN" --dataset-root "$CARDD_PRIVATE_ROOT" \
  --output "$A6_PRIVATE_NEW_REPORT"
```

## A7 readiness and remaining claims

A training-only prototype was constructed on the 16 fitting photos. Its model/
processor identity, block 0, basis provenance, signed direction, training-derived
magnitude and training identities are saved privately. `reusable_source` takes
no evaluation clean donor or label, rejects overlapping photos and incompatible
model/site provenance, and selects all image positions directly from the prepared
input. This API is implemented; its behavioral efficacy is **unvalidated**.

The exact prospective A7 design is in the protocol: a fixed rank-1 prototype inside
the K=25 SVD space, training-median magnitude, all-image block-0 application, eight
new lamp-positive plus eight new annotation-lamp-negative photos, both prompts,
sham and three rank/norm-matched random directions. Freeze it before evaluation;
exclude A1–A6 fitting, development, screening and engineering exposures. No
evaluation donor, region annotation or correct missing label selects the direction,
magnitude or site. Report target and collateral changes on both strata, not only
successful cases. This remains conditional on A6 review; no measured A6 result
currently justifies choosing a winning deployment method. **A7 has not run.**

Human scientific review is pending. Do not merge automatically. Fresh A6 GPU
authorization was received on October 23; the four-hour / 16-SU cap applies.
A7 has not been authorized or executed.
