# A9 — Position-aware J-Space coverage

This exploratory study starts from A8 commit `260164f`. It tests whether the
reference Jacobian's source/target position aggregation contributes to its weak
coverage of localized visual changes. All preparation, tests, fitting, inference,
decomposition, auditing and figures execute on Chameleon. The Mac receives only
source code and allow-listed small aggregate reports or figures.

## Fixed scientific comparison

Use pinned Qwen2.5-VL 7B, native BF16, source post-block 0, target post-block 27,
the existing eligible vocabulary and signed group OLS at K25. Reuse the original
three A6 fitting photos, with both frozen prompts: six equally weighted clean
contexts. Fit 24 fresh full context matrices, one per context and variant:

| Variant | Source average | Target derivative sum |
|---|---|---|
| pooled_pooled | indices 16 through length−2 | indices 16 through length−2 |
| image_pooled | image positions intersected with the original valid set | original valid set |
| pooled_prediction | original valid set | final unpadded input position |
| image_prediction | image positions intersected with the original valid set | final unpadded input position |

Sum target cotangents, average the stated source positions, then average all six
contexts equally in fixed order. Preserve target-by-source orientation and keep
final normalization outside the Jacobian. Construct unit vocabulary directions
using the unchanged `(unembedding × final norm gain) @ J` rule. Changed position
rules are explicitly alternative estimators, not a relabeling of the reference.

Keep the frozen original J-Space, SVD25, ordinary vocabulary25 and seed-17 rank25
random basis as controls. No new fitting photo, SVD fit, K sweep or outcome-driven
context selection is introduced.

## Data and endpoints

Reuse the original 24 A8 pilot photos and all 200 A8 evaluation photos (80 lamp,
60 dent, 60 scratch) for geometry. Select 20 assessment photos per class for
behavior by ascending stable hash `[study_id, "behavior", photo_id]`; never select
using prior or new model outcomes. Fitting photos remain disjoint from both cohorts.
All selected data have prior baseline exposure; criteria membership is unresolved.
The protected 374-photo final test remains untouched.

Recapture clean/masked block-0 states. Store exact binary masks, processor hashes,
token maps, native states, signed coefficients and actual applied BF16 rows
privately. On 60 behavioral photos × two prompts, run clean, masked, native,
SVD25, ordinary25, random25, original J-OLS25 and all four new variants. Sham is
an explicit masked-record alias. Compact edits match each pair's actual SVD25
BF16 norm to relative tolerance .001. This is 1,320 planned physical assessments
and 1,440 logical records; unavailable norm matches remain explicit.

The 24-photo pilot additionally runs physical sham, zero, native-copy and
final-block numerical checks: 672 full assessments plus 48 final-block comparisons
(96 prefill forwards). Numerical parity tolerance is 1e−5; gradient probe replay
and reference-position agreement use absolute tolerance 1e−6.

The primary estimate is photo-mean pooled_pooled error minus image_prediction
error, averaging two prompts per photo. Use 2,000 paired photo-bootstrap resamples
with seed17. Substantial coverage progress requires all 200 photos, a primary 95%
interval above zero, and image_prediction mean retained energy at least 20%.
Report all variants, regardless of outcome. Secondary class, conditioning,
generated recovery and collateral-label results are descriptive. Zero eligible
dent cases are not an estimate of zero recovery. Missing primary photos yield no
full-cohort estimate or success grade.

## Completion-driven execution

The user explicitly replaced the four-hour/16-SU ceiling with authorization to
finish this fixed workload, using at most one H100 at a time, without a fixed SU
ceiling. No fitting cap, preservation cutoff, or elapsed-time admission rule is
used. Provider leases remain finite and are renewed where possible. When a lease
cannot be extended, immutable 64-row Jacobian chunks and completed assessment
cells on persistent cloud volumes permit sequential continuation. No speculative
backup or overlapping GPU reservation is created.

Use a 16-vCPU/32-GB Chameleon CPU worker and a full H100, each with an owned
200-GiB boot volume. Initial infrastructure windows are six and four hours,
respectively. Those are renewable provider windows, not scientific stop rules.
The CPU worker owns scheduling and analysis independently of the local chat.
Raw data and model weights are never fetched by the Mac controller. Current
recorded rates are .3 SU/hour for the CPU worker and 4 SU/hour for H100; record
reserved hours separately from actual compute time and independently checked billing.

After GPU completion, publish a private archive, verify/download it on the remote
CPU worker, release GPU compute, and perform independent CPU artifact replay.
Check all fitted matrices/chunks, all vocabulary rows, all components/edits,
actual inputs/maps, decoded token/JSON accounting, complete-answer likelihoods,
protected hooks and predefined exhaustive greedy selections. No fresh CPU neural
forward or Jacobian is claimed by artifact replay.

Publish a second complete private archive with audit outputs before deleting
working volumes. Return only approved Markdown/JSON/PNG/SVG files, each at most
10 MiB, to the Mac; no recursive directory or raw-archive retrieval exists. Keep
credentials outside all archives and Git. Verify scoped cleanup with fresh API
reads before reporting it complete. Human scientific cross-review remains pending.

## Entry points

`python -m vlm_jspace.position_prepare` freezes the cloud-side preparation.
`python -m vlm_jspace.position_run` executes the fixed GPU workload.
`python -m vlm_jspace.position_report` performs the independent remote audit and
aggregate-only report. `scripts/chameleon_a9_supervisor.py` owns durable cloud
execution; `scripts/chameleon_a9.py` handles code staging and small reports.

The mathematical toy checks, model-free tests and strict typing run remotely
before the clean scientific producer is frozen. Scientific failures are preserved
and investigated; completion is never forced by weakening checks or tuning to
favorable outputs.

The operator freezes only code that matches the remote engineering report, commits
and pushes it, then uses `scripts/chameleon_a9.py start` to deploy that exact Git
producer as a persistent CPU service. `scripts/chameleon_a9_collect.py collect`
retrieves the six approved files after both private archives have been verified;
its `cleanup` action checks owned resources independently through provider APIs.
Interrupted tensor/checksum transactions are preserved in remote quarantine and
recomputed; completed artifacts remain immutable.

The first booked H100 window is 2026-11-07 17:05–21:05 UTC (11:05 AM–3:05 PM
Central). It is an infrastructure window, not an experiment cutoff. The frozen
scientific producer is `56f0e30`; a subsequent controller-only update refreshes
project-scoped credentials automatically and records its own Git revision.
A restricted member/reader credential handles worker operations. A separate
member/reader credential with the reservation capability required by Blazar is
kept only on the CPU worker. Both are temporary and excluded from result archives.
The provider accepted a real one-hour CPU lease extension using this setup.


## November 7 completion and audited result

The fixed workload completed without changing its scientific producer
`56f0e30`, fitting contexts, K25, cohorts, numerical tolerances or stopping rules.
All 200 primary photos are present. The independent Chameleon CPU artifact audit
passed 568 prompt pairs, 3,976 component payloads, 1,560 applied edits, 25,693
protected hook calls and 30 exhaustive selection sequences. It verified all 24
context matrices, 1,344 row chunks and four complete new dictionaries.

The primary pooled-minus-image/prediction error difference is
-0.009155706, with 95% paired photo-bootstrap interval
[-0.009768360, -0.008586475]. Image→prediction retained
5.91% mean activation-change energy, balanced pooled→pooled
7.67%, and the frozen SVD25 reference 49.53%.
No new position variant reached the 20% threshold. The predeclared substantial
coverage-progress criterion was not met. All methods are reported in the
[audited result package](../results/experiment-a9-position-coverage/README.md).
Behavioral recovery has only nine eligible prompt pairs from eight photos
(two lamp, six scratch); zero eligible dent photos make dent recovery not
estimable. Matching counts on this small cohort do not establish equivalence.

During preservation, a provider lease update failed and left its original GPU
server active while the lease was marked ERROR. The original controller booked
an unused future recovery reservation. The operator canceled that reservation
before start, stopped replacement scheduling, and used a preservation-only
service to finish the original archive handoff and original CPU auditor. No
second GPU was launched and no scientific cell was rerun. Exact recovery source,
before/after ledger records and cancellation verification are preserved privately.
Controller fix `8a400bc` prevents another reservation while any previous GPU still
exists. All 21 controller tests passed on Chameleon, including four new regression
cases first reproduced against the original controller; formatting and lint passed.

The original GPU archive and the complete CPU archive with raw results and audit
outputs were verified in private cloud storage before working-volume deletion.
Fresh provider checks verified scoped cleanup and temporary credential revocation.
Only six allow-listed small reports/figures, totaling
478,700 bytes, were retrieved. Source code
was also transferred separately; no raw archive, native state, coefficient,
generation, dataset or model weight was downloaded to the Mac. The original
engineering and queue JSON snapshots remain historical records.

`execution.json` distinguishes two created GPU reservations from one actual GPU
compute attempt: the unused four-hour future reservation was canceled before
start. Recorded reservation durations/rates are not independently reconciled
billing. A resource-reporting correction with before/after hashes is preserved
in the private CPU archive; no scientific metric changed. Human scientific
cross-review and actual billing reconciliation remain pending. All 374 final-test
photos remain untouched.
