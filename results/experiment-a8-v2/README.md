# A8 v2 — Larger J-Space study

The CPU implementation and retrospective analysis are complete. The authorized
H100 job has launched; see [execution.json](execution.json) for its timestamped
state. Completed A8 scientific results are still pending.
The initial cap was **four H100 hours / 16 SUs**. The user subsequently approved
**four additional hours**, for a cumulative **eight H100 hours / 32 SUs**.
The [backup reservation](budget-extension.json) is October 31, **1:26–5:26 AM
Central**; earlier continuation attempts were rejected for capacity. The current
job still ends October 30 at 4:53 PM. The backup is canceled if the initial run
completes; otherwise it can resume verified saved work after a budget stop.
The pilot must pass independent replay and a measured forecast before evaluation.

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
Progress Report figure-generation script; no prior report/result was rewritten.

The primary larger-study contrast is photo-mean unscaled error J-OMP25 minus
J-OLS25. At N200, a worst-case binary95% interval is approximately13.7 percentage
points wide; the80-photo lamp stratum is approximately21.4 points wide. Conditional
restoration has its own observed denominator and may be much smaller. Engineering
results never substitute for the200-photo scientific sample. A9 can use these
diagnostics to freeze selective interventions, but requires independent evaluation
and collateral-label checks; neither a geometry gain nor a reporting gain proves
a reasoning workspace.
