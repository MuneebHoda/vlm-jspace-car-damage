# A7 implementation and preparation — no scientific run yet

Execution update (2026-10-30): the user authorized the unchanged 192-cell GPU
design as exploratory with possible prior criteria exposure. The
[exposure amendment](exposure-amendment.json) supersedes the unused-photo
requirement for that unresolved team study. Readiness counts below describe the
original preparation; actual execution and outcomes must be reported separately.

Branch: `research/experiment-a7-donor-independent`, based on main `9d4fe33`.
A6 and its full J-Space follow-up are complete and merged. Their measured
[saved-data diagnosis](../experiment-a6-diagnostics-v1/README.md) is separate from
this unexecuted experiment.

A7 will test one fixed training-only SVD-derived prototype against baseline,
sham and three seeded, BF16-norm-matched rank-1 controls on eight lamp-positive
and eight annotation-lamp-negative TRAIN photos with both frozen prompts:
**192 scientific cells plus 18 engineering checks**. It uses no evaluation donor,
polygon or fitted coefficients. K25 names its training projection space; the
intended broadcast is rank 1, with realized BF16 rank explicitly recorded.

- [Frozen protocol](../../docs/experiment-a7-v1-h100.md) and
  [configuration](../../configs/experiment-a7-v1-h100.json).
- [Execution/resource/preservation plan](../../docs/experiment-a7-execution.md),
  [machine-readable resource proposal](resource-proposal.json), and deliberately
  unapproved [approval template](approval-template.json).
- [Readiness and hashes](readiness.json). Implementation lives in
  `reusable.py`, `reusable_run.py`, and `reusable_report.py`; CPU safeguards and
  full simulated replay are in `tests/test_reusable.py`.

Validation: **490 CPU tests passed**, including 33 A7 cases, a 192-cell synthetic
run, 128 independently reconstructed scientific edits, 18 synthetic engineering
checks, immutable resume/failure accounting, BF16 scope/norm guards, source and
input tamper detection, per-photo metrics and temporary figure rendering. Ruff
passed across tracked sources/tests plus A7; new files pass format checks; strict
mypy passed on 66 files. Final-code A6 diagnostic replay reproduced every measured
value. Another 3,190 existing A6 complete-answer arithmetic checks were within
1e-5 (maximum CPU FP32 sum difference 3.8147e-6).

Private preparation is preserved with verified checksums outside Git. Manifest
SHA256: `a5fb84d92e19fc12241a8f0d16921745bc4e59638c15bf428db0f4126b1be3b8`.
The old 379-photo union plus conservative exclusion of Chenxin's documented
1,732 single-class train photos excludes 2,056 unique photos. Selection retained
eight positives/eight negatives from 96/664 eligible candidates before inference.
This candidate cohort is multilabel. Other team exposure memberships still need
review; legacy readout exposure is incomplete. No globally never-exposed claim
is made. Preserve/reprepare if review adds intersecting exclusions.

**Readiness:** CPU implementation/preparation complete; H100 execution remains
gated by exposure review, a separately approved immutable producer/resource plan,
and actual H100 engineering checks. Estimate: 46 min 52.5 s with a proposed
one-hour, one-H100 allocation; this is a planning estimate, not measured A7 GPU
runtime. No reservation, GPU inference, new fitting, final-test access, outcome
figure, or publication occurred. A7 aggregate results do not yet exist.

The historical scientific results and team progress report remain unchanged.
