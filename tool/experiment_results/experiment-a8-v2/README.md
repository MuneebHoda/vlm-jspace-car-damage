# A8 v2 — Larger J-Space study

The H100 run completed the **24-photo engineering pilot and all 200 evaluation
photos** on October 30. The evaluation contains **400 prompt pairs, 4,000 physical
generation/scoring assessments and 4,400 logical records**, including 400 explicit
sham aliases. Every record completed with valid parsed output. The pilot has 624
physical assessments and remains separate from the evaluation.

The complete 16.6 GB private archive passed local SHA256/SHA512 verification
against the active, private, hidden cloud copy. Execution, audit and cleanup
details are recorded in [execution.json](execution.json); artifact hashes and
reproduction details are in [provenance.json](provenance.json). Human scientific
cross-review remains pending.

The independent CPU artifact audit passed **400 prompt pairs, 3,200 component
payloads, 3,200 actual edits, 52,976 protected hook calls and six exhaustive greedy
selection sequences**, with no missing cells. It replays saved inputs, states,
coefficients and output accounting; it does not run a new CPU model forward pass.
The cross-platform polygon-rasterization issue and exact reproduction build are
documented in the [execution notes](../../docs/experiment-a8-execution.md).

## Primary reconstruction result

Across all **200 evaluation photos**, mean unscaled relative error is
**0.967701 for J-OMP25 and 0.961385 for J-OLS25**, versus **0.708687 for SVD25**
and 0.982971 for ordinary vocabulary25. Lower error is better. The frozen primary
paired contrast, J-OMP25 minus J-OLS25, is **0.006317** with a descriptive
photo-bootstrap 95% interval **[0.006014, 0.006628]**, with no missing photos.

OLS improves the geometry slightly, while a large gap to the frozen lamp-fitted
SVD reference remains. Changing the sparse selector alone does not close that
gap or establish more useful causal directions. Across all 200 photos, the
secondary J-OLS25 minus J-OMP25 focal-report difference is **−0.75 percentage
points [−3.00, +1.50]** after averaging the two prompts within each photo.

Mean retained activation-change energy at K25 is **6.35% for J-OMP, 7.57% for
J-OLS and 49.53% for SVD**. This measures the localized hidden-state change, not
a percentage of visual understanding. Chosen token-index support overlap between
different photos is low (mean Jaccard .0291 for J-OMP25 and .0059 for J-OLS25).
Within-photo support overlap across the two prompts is 1.0; this alone does not
establish reusable directions across photos or independent semantic concepts.

## Generated restoration results

Of 400 evaluation prompt pairs, **53 pairs from 42 photos** qualify for conditional
restoration: the clean response reports the focal damage and the masked response
omits it. Counts below describe repeated prompt assessments. Uncertainty uses
photos, averaging eligible prompts within each photo.

| Condition | Restored / 53 eligible pairs | Eligible-photo mean | Assessments losing a previously correct non-target label / 400 |
|---|---:|---:|---:|
| Masked / sham | 0 | 0.0% | 71 |
| Native localized copy | 41 | 72.6% | 15 |
| SVD25 | 33 | 63.1% | 19 |
| Ordinary vocabulary25 | 1 | 2.4% | 63 |
| J-OMP10 | 11 | 22.6% | 53 |
| J-OMP25 | 14 | 28.6% | 48 |
| J-OLS10 | 11 | 22.6% | 50 |
| J-OLS25 | 14 | 29.8% | 36 |
| Random25 | 1 | 2.4% | 72 |

J-OLS25 minus J-OMP25 conditional recovery is **+1.19 percentage points** in the
eligible-photo mean, with a descriptive paired photo-bootstrap 95% interval of
**−11.90 to +14.29 points**. Both restore 14 prompt assessments; the different photo
means arise from averaging one or two eligible prompts per photo. These results
do not establish a recovery advantage from changing the sparse selector.
SVD25 minus J-OMP25 is +34.52 points [15.48, 53.57] in the same descriptive analysis.
These secondary contrasts are exploratory, not additional primary tests.

Loss of another previously correct label is measured against the clean response
intersected with the annotations. Unannotated non-target labels are reported in
**88/400 J-OMP25, 93/400 J-OLS25 and 110/400 SVD25** assessments, compared with
108/400 clean and 64/400 masked assessments. These are disagreements with the
annotations, not independently verified false objects, and include labels already
reported in the clean response. The restoration table alone does not establish
selective control.

The native copy uses the full localized clean state as an oracle reference.
Compact behavioral edits are matched to the actual SVD25 BF16 edit norm; geometry
is measured before this scaling. A8 therefore does not directly replicate A6's
unscaled interventions or demonstrate donor-independent steering.

## Categories and effective sample size

| Dedicated focal cohort | Photos | Clean focal reports / prompt assessments | Eligible photos / pairs | Native restored | SVD25 restored | J-OMP25 restored | J-OLS25 restored |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lamp broken | 80 | 29/160 | 21/28 | 20/28 | 19/28 | 2/28 | 4/28 |
| Dent | 60 | 99/120 | 0/0 | — | — | — | — |
| Scratch | 60 | 57/120 | 21/25 | 21/25 | 14/25 | 12/25 | 10/25 |

The full 200-photo geometry sample is available. The **lamp conditional sample is
21 photos**, below the frozen minimum of 25. Dent has no eligible omission pair:
masking reports dent in 105/120 assessments, versus 99/120 clean. Zero dent
eligibility is not a failed-restoration rate; this study cannot estimate dent
conditional recovery. Clean lamp reporting is also low. These limits remain
visible despite completing every planned record.

All six damage labels are tracked in responses. **Crack, glass shatter and tire
flat have no dedicated restoration cohort in A8**; their presence as collateral
labels is not six-category causal coverage. All 224 selected photos have prior
baseline-behavior exposure, criteria exposure is unresolved, and exact-byte
uniqueness does not certify vehicle/scene independence. The 374-photo final test
remains untouched.

The [200-photo aggregate](evaluation.json), [engineering-pilot aggregate](pilot.json)
and [class/conditional behavior details](behavior-details.json) retain the separate
denominators. The measured eight-panel figure is below; private points, identities,
responses and tensors are excluded from Git.

![A8 200-photo exploratory study](evaluation.png)

## Next experiment and resource outcome

The [follow-up plan](../../docs/experiment-a8-next-plan.md) first diagnoses coverage
using saved artifacts, validates the corruption task on development data, then
freezes reusable direction sets and tests transfer plus collateral behavior on
different photos. A claim covering all categories requires dedicated crack,
glass and tire cohorts as well. The documented eligible TRAIN lamp pool is
exhausted; independent lamp evaluation needs additional data or a separately
reviewed access decision. No new GPU run or fitting is initiated by this plan.

Both four-hour leases terminated. The original study finished in the first window;
there is no recorded continuation launch. The local monitor did not finish
preservation or cancel the unused overnight backup, so that reservation elapsed.
Eight reserved H100 hours imply **32 SUs at the recorded 4-SU/hour rate**; the actual
billing ledger was not checked. The archive was recovered later, and fresh API
checks verified the A8 server/boot-volume absence and deletion of the approved
leftover credential/security group. Unrelated volumes and all private backups were
preserved. See the resolved [budget record](budget-extension.json).

## What changed from A6

A6's eight development photos cannot establish broad generalization. A8 freezes
**24 engineering photos plus 200 different evaluation photos**, with two prompts
each and annotated lamp/dent/scratch regions. The evaluation allocation is80/60/60.
All224 photos are multilabel and historically behavior-exposed; these are exploratory
comparisons disjoint from documented source fitting/causal development, not unseen
data or final confirmation. All374 final-test photos remain untouched.

The new comparison changes only the sparse selector: original shared signed OMP
versus shared signed OLS at K10/K25. Ordinary vocabulary, the frozen lamp-trained
SVD transfer reference and a fixed random projection remain explicit controls.
Behavioral comparisons match actual BF16 edit norms to SVD25, so they differ from
A6's unscaled interventions. Native copying is an oracle reference. No new
Jacobian/SVD fit is performed.

## Actual retrospective findings

Source: all compatible A5 captures (40 prompt pairs/24 photos), full-A6 captures
(ten prompt pairs/eight photos), four saved Jacobian matrices/three fitting photos,
and the October2 810-photo behavior records plus published readout aggregates.
No new neural-network generation was performed for these results.

| Photo-weighted unscaled relative error | K10 | K25 |
|---|---:|---:|
| Original J-OMP |0.983926|0.967831|
| J-OLS |0.979923|0.960710|
| Reduction |0.004003|0.007122|

OLS improves the reconstruction slightly, but its K25 error remains much larger
than the historical SVD25 error of about0.6405. This weakens a solver-only account
of the failure. It does not identify the dictionary, fitting context or support
sharing as the sole cause, and it says nothing yet about OLS-generated recovery.

The four context matrices have pairwise cosines .2411–.9958 and cosines to the saved
mean .9089/.9064/.5658/.5550. Their numerical condition numbers are about2.9–4.5
million; the saved mean is about14.6 million. The original equal-context average
uses **three `closed_v1` and one `closed_v2` context** from three photos. The old
artifact label `equal_prompt_mean` refers to equal image-prompt-context weights,
not balanced prompt-template weights. Holding the original mean-J25 token supports
fixed, individual-context errors are .9720/.9723/.9754/.9760 versus mean .9678.
This post-hoc diagnostic does not select a new estimator or establish what would
happen after a refit.

A5 SVD25 errors are .6161 on fit16 and .6419 on development8 photo means. The
historical810-photo study supplies behavior and six-category/eight-layer readout
descriptions; native activation files were unavailable locally. It is not an
810-photo intervention replication or an independent confirmation dataset.

![A8 retrospective diagnostics](retrospective.png)

The first panel uses eight A6 photos/ten repeated prompt pairs; the second uses
four existing context matrices and their saved mean; the third uses the published
fixed readout matrix on810 previously used validation photos. Different cohorts
and transport estimators are not pooled. OLS squares contain geometry only.

## Reproduction and interpretation

* [Frozen protocol](../../docs/experiment-a8-v2.md)
* [Execution, exact commands, forecast and cleanup](../../docs/experiment-a8-execution.md)
* [Readiness/inventory/validation snapshot](readiness.json)
* [Actual retrospective aggregates](retrospective.json)

New code covers deterministic sampling, exposure/material validation, CPU diagnosis,
checkpointed one-GPU execution, paired photo statistics, artifact replay and eight
measurement-only views. The 504-test CPU suite passes, including14 new A8 tests;
strict typing passes across72 source files. Changed Python lint/format passes.
Whole-repository lint/format currently has pre-existing failures in the unchanged
deliverables/progress-report figure-generation script; no prior report/result was rewritten.

The primary larger-study contrast is photo-mean unscaled error J-OMP25 minus
J-OLS25. At N200, a worst-case binary95% interval is approximately13.7 percentage
points wide; the80-photo lamp stratum is approximately21.4 points wide. Conditional
restoration has its own observed denominator and may be much smaller. Engineering
results never substitute for the200-photo scientific sample. A9 can use these
diagnostics to freeze selective interventions, but requires independent evaluation
and collateral-label checks; neither a geometry gain nor a reporting gain proves
a reasoning workspace.
