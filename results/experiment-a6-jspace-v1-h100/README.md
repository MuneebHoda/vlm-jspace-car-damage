# A6 follow-up — full J-Space built and tested

**The complete J-Space dictionary was constructed and independently verified.
Its compact interventions restored 0/10 missing lamp reports at every tested
budget: K=1, 5, 10 and 25.** SVD K=10 reproduced 8/10 recoveries; native lamp-region
copying reproduced 9/10. The previously blocked J-Space arm now has a measured
negative behavioral result on this fixed cohort.

The successful GPU producer is `80e03972bd57f545c80d81b65965bb0d1d5dc440`.
All **290 slots completed**, with zero failed/unavailable slots and zero invalid
JSON outputs. The [measured table](gpu/README.md), [aggregate data](gpu/aggregate.json),
[independent audit](gpu/independent-audit.json), [validation](gpu-validation.json),
[cross-run comparison](cross-run-comparison.json), [execution status](execution-status.json)
and [resource/backup outcome](resource-outcome.json) preserve the evidence.

## What J-Space is

J-Space is a dictionary of internal directions linked to the model's output
tokens: words, word pieces and other vocabulary entries. A **Jacobian** describes
how small changes in an earlier hidden state propagate to a later state. Applying
that map to token readouts gives candidate directions at the earlier layer.
The [Jacobian-lens reference](https://transformer-circuits.pub/2026/workspace/#the-jacobian-lens)
and our [pinned implementation contract](../../docs/methods/jlens-contract.md)
define this construction.

Here the source is after zero-indexed decoder block 0 and the target is after
block 27 before final normalization in Qwen2.5-VL-7B. The model's existing weights
remain frozen. We computed every row of a **3,584-by-3,584 transport matrix in
four clean fitting contexts**: 14,336 full-fit vector-Jacobian products. Their
exact equal-context mean has 12,845,056 entries. The dictionary contains
**151,651 eligible token directions, each with 3,584 coordinates**, as unit rows of
`(W_U * learned_final_RMS_gain) @ J`. Special tokens and undecodable padded output
rows are excluded by the original eligibility rule.

The dictionary is overcomplete; its rows are not 151,651 independent dimensions.
Image and text positions use the model's shared hidden coordinates. In this
experiment the edits are applied at the frozen lamp-region image-token positions.
A token label alone does not establish a clean semantic feature, a visual-only
axis, or a reusable damage-steering direction. Full means complete **width at this
layer pair**, with four-context coverage and native-BF16 derivatives.

## Actual generated restoration

The original eight photographs / ten eligible prompt pairs and all 24 parent
screening records were reused unchanged. Their earlier A6 outcomes were known;
this follow-up is **not new blind confirmation**. No new photographs were screened.
The four Jacobian contexts remain in the original fitting partition, separate
from these eight photographs. All ten eligible pairs, including the native-copy
failure, remain in every arm's denominator.

| Method | Shared-component budget K | Recovered pairs | Photo-averaged recovery | Applied relative L2 error | Newly introduced unannotated non-lamp labels / photo |
|---|---:|---:|---:|---:|---:|
| Native lamp-region copy | Full state | 9/10 | 87.50% | 0.0000 | 0.7500 |
| Full clean-minus-masked difference | Full state | 9/10 | 87.50% | 0.0000 | 0.7500 |
| SVD | 1 | 1/10 | 6.25% | 0.8983 | 0.0625 |
| SVD | 5 | 7/10 | 75.00% | 0.7925 | 0.7500 |
| SVD | 10 | 8/10 | 81.25% | 0.7281 | 0.8125 |
| SVD | 25 | 7/10 | 68.75% | 0.6405 | 0.9375 |
| J-Space | 1 | 0/10 | 0% | 0.9985 | 0.1250 |
| J-Space | 5 | 0/10 | 0% | 0.9905 | 0.0000 |
| J-Space | 10 | 0/10 | 0% | 0.9839 | 0.1250 |
| J-Space | 25 | 0/10 | 0% | 0.9678 | 0.1875 |
| Ordinary token dictionary | 1 / 5 / 10 / 25 | 0/10 each | 0% each | 0.9830 at K=25 | 0.1250 at K=25 |
| All three rank/norm-matched random families | 1 / 5 / 10 / 25 | 0/10 each | 0% each | See complete table | See complete table |
| Sham / masked baseline | 0 | 0/10 each | 0% each | 1.0000 for sham | 0.0000 |

Means average eligible prompts within each photograph before averaging the eight
photographs. Pair proportions and photo means differ because two photographs
contribute both prompts. The complete inventory is 270 intervention slots plus
20 clean/corrupted baseline slots. All rank/actual-BF16-norm matched controls were
available; none were removed from the comparison.

## What the results establish

Computing the full transport resolved A6's construction-budget limitation.
J-Space modestly improved reconstruction relative to the ordinary token dictionary:
at K=25, applied error was 0.9678 versus 0.9830. The applied squared-magnitude
ratio to the full delta was 6.33% for J-Space, 3.36% for ordinary and 58.89% for SVD.
This ratio describes edit magnitude, not semantic information; the random controls
also match it by design. The reconstruction improvement did not produce lamp
recovery at any tested K.

The useful compact result remains the task-fitted SVD basis. Its best observed
setting is K=10, with 8/10 pair recoveries, versus 9/10 for native copying. It has
not established improved collateral-label selectivity: K=10 introduced 0.8125
unannotated non-lamp labels per photo versus 0.7500 for native copying. J-Space's
low collateral counts accompany zero lamp recovery. Unannotated labels are not
automatically false damage.

K counts shared dictionary atoms or basis vectors. Every selected visual position
has its own signed coefficients. Pre-cast span ranks equal K here; BF16 rounding
makes the applied nonzero edit matrices have mean rank 130. The full coefficients,
actual applied rows, norms and ranks are preserved privately and independently
reconstructed. A small K is not a claim of only K scalars per image.

This negative result applies to this block-0-to27, four-context, native-BF16
estimator and the frozen signed solver at K<=25. It does not establish a universal
failure of J-Space or identify a unique reason for the poor task coverage.
All interventions use a clean-reference difference and annotated region;
transferable, donor-independent steering remains unvalidated. A7 and the frozen
374-image test split were not run.

## Verification and reproducibility

The 70-cell GPU numerical gate passed all 44 identity comparisons. Independent
CPU auditing passed for 57 source modules, eight photograph hashes, ten processor
maps, all **270 applied patches**, **80 exhaustive signed-selection certificates**,
**7,047 hook calls** and **62,541 generated-coordinate comparisons**. Maximum native
or unselected-coordinate error was zero. Existing numerical, norm and protected
coordinate tolerances were retained.

The auditor reconstructed all four full context matrices and their exact mean,
verified immediate and full/averaged probe replay at maximum error **0**, and
checked 96 independent dictionary weight/gain samples per method. Maximum sample
error was **5.3644e-7**, within the original tolerance. The final four context
matrices also reproduced the previous completed full fit bit for bit. All **210
previously completed A6 generations** reproduced exactly at the token-ID level;
the 80 formerly unavailable J-Space/control slots are now completed. The ordinary
dictionary's material hash is unchanged.

Producer validation passed **457 CPU tests**, Ruff lint/format, strict mypy on
62 files and [Linux CPU CI](https://github.com/MuneebHoda/vlm-jspace-car-damage/actions/runs/40012623609).
The independent saved-data audit took 259.55 seconds. All six figure pairs below
use measured aggregate data and were visually reviewed. No individual photographs,
identities, answers, coefficients, raw tensors or credentials enter Git.

## Resource and failure records

The successful full fit took **624.16 seconds (10.40 minutes)**, with a buffered
forecast of 1,465.87 seconds admitted under its remaining 1,513.82-second cap.
All full fitting across attempts is conservatively bounded by **30.17 minutes**
inside the original 45-minute allowance. The complete final GPU runner took
32.29 minutes. Total reserved time across all attempts is bounded by **83.82
minutes**, inside the shared four-hour resource ceiling. At the
[published four-SU/hour rate](https://chameleoncloud.org/learn/frequently-asked-questions/)
this is a duration-based estimate of 5.59 SUs; the billing ledger was not reconciled.
The authorization ceiling was 16 SUs. Only one full H100
and one execution queue were active at a time.

The [first attempt](attempt-01.json) saved four matrices but failed probe replay;
those matrices remain unvalidated. Deterministic gradients and saved immediate
probes addressed repeatability. The [second attempt](attempt-02.json) completed
a verified full fit, then stopped at a fit-metadata/checksum filename collision.
Fit metadata now uses `transport-fit.json`; a regression test exercises actual
dictionary build/save/reload. Both failures retain verified private archives and
independent resource cleanup. No behavioral conditions ran in either failure.

The successful **4,910,591,060-byte** private archive has SHA-256
`cbaffda87588b144803167ed38a634253017f6e98453c79f753b28e7bbacd497`.
Complete cloud/local preservation and hash verification preceded instance deletion.
A fresh OIDC check independently verified the active/private/hidden cloud backup,
local bytes, removal of the exact 150 GiB boot volume, instance, lease, security
group and scoped credential. Independent cleanup verification completed at
**20:22:21 UTC** on October 23.

The [protocol](../../docs/experiment-a6-jspace-v1-h100.md) and
[config](../../configs/experiment-a6-jspace-v1-h100.json) preserve the frozen study.
Original [A6 results](../experiment-a6-v1-h100/README.md) and their 20-minute cap
remain unchanged. This branch depends on A6 `d66e402` / draft PR #43 and A5 / #42.
Human scientific cross-review remains pending; keep draft PR #45 unmerged.

## Measured figures

All arms are available in this run. Zero-height curves/bars denote measured zero
recovery, including J-Space at every K.

![Full difference and compact reconstruction profiles](gpu/figure-1-reconstruction.png)
![Applied reconstruction error](gpu/figure-2-comparison.png)
![Actual generated lamp recovery](gpu/figure-3-comparison.png)
![Newly introduced unannotated non-lamp labels](gpu/figure-4-comparison.png)
![Actual edit magnitude and recovery](gpu/figure-5-norm.png)
![Matched K=25 method comparison](gpu/figure-6-methods.png)
