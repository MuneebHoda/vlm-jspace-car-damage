# After A8: coverage, then selective control

The next scientific step is to determine why the current vocabulary-derived
directions retain little of the localized visual change, then test a frozen set
of reusable directions. Increasing the number of evaluation photos alone does
not improve the representation. A8's per-photo oracle coefficients are a useful
diagnostic, but they are not a reusable steering rule.

## 1. Use A8 as development evidence

Keep the original producer, cohort, controls and results fixed. Compare error,
support conditioning, support stability across prompts, edit strength, generated
reports and collateral-label changes by focal class. Use the saved A5/A6 context
diagnostics to distinguish hypotheses about context averaging and dictionary
coverage from the small improvement obtained by changing the sparse selector.
None of these post-hoc associations identifies the cause by itself.

Check the corruption task before interpreting restoration. A8 has no dent prompt
pair in which a correctly reported dent disappears after masking. On separate
development data, validate whether a revised corruption produces a useful
reporting deficit. Freeze that procedure before evaluation; do not select only
favorable evaluation photos or reinterpret zero eligible cases as failed recovery.

Inspect candidate token directions using their signed coefficients, stability
and causal effects. A direction's token name is an interpretive clue; it does
not establish that the direction exclusively represents an image concept, a
damage category or text. No new model forward pass is necessary for the first
round of saved-artifact analysis.

## 2. Design a bounded representation comparison

Before another fit, freeze a small comparison of the current averaged transport
against an explicitly labeled alternative using more balanced image/prompt
contexts. Keep the checkpoint, intervention sites, K budgets, norm controls,
ordinary-token controls, random controls and SVD reference explicit. Fit any new
transport or basis on a separate fitting cohort, select settings on development
data, and reserve different photos for evaluation. Record fitting cost separately
from evaluation cost and measure a pilot before allocating a larger GPU window.

This is a proposed follow-up, not an approved change to A8 or an already fitted
multiclass dictionary. The evidence does not yet establish that a new transport
estimator will fix restoration.

## 3. Test reusable, selective interventions

Freeze each candidate direction set, coefficient rule and strength using fitting
and development data only. On different evaluation photos, derive the edit from
the allowed donor or learned rule, without using that photo's clean-minus-masked
activation. Compare with A8's oracle restoration as a reference.

Measure target reporting together with loss of previously correct other labels,
introduced unannotated labels, exact annotation agreement, negative controls and
invalid responses. Include annotation-negative photos and both positive and
negative edit signs where the hypothesis calls for them. A successful result
must transfer across photos and prompts and show acceptable collateral behavior;
a lower reconstruction error alone is insufficient.

## Category and data requirements

| Category | A8 dedicated restoration cohort | Follow-up requirement |
|---|---:|---|
| Lamp broken | 80 photos | More independent eligible data; review conditional sample size |
| Dent | 60 photos | Validate that the mask actually removes a correctly reported dent |
| Scratch | 60 photos | Independent fitting/development/evaluation allocation |
| Crack | None | Add a separately budgeted annotated-mask cohort |
| Glass shatter | None | Add a separately budgeted annotated-mask cohort |
| Tire flat | None | Add a separately budgeted annotated-mask cohort |

A8 tracks all six labels in generated responses. Only lamp, dent and scratch
receive dedicated causal interventions; co-occurring labels do not constitute
six-category intervention coverage. A follow-up claiming all-category control
must include all six dedicated cohorts with reported denominators and uncertainty.

All 224 A8 photos have historical baseline-behavior exposure, and criteria-run
membership remains unresolved. The documented eligible TRAIN lamp pool is
exhausted by A8's eight pilot and 80 evaluation photos. A new independent lamp
evaluation therefore requires additional data or a separately reviewed access
decision. The 374-photo final test remains untouched; use requires the independent
review specified by the frozen protocol and issue #21. Do not silently reuse A8
photos as an independent confirmation set.

No further GPU run, new fitting, test access or new spending is initiated by this
plan. Freeze the follow-up design, data allocation, success criteria and measured
resource forecast before requesting its execution budget.

Before the next paid reservation, put preservation and backup cancellation under
durable monitoring and verify cancellation through the API. A8's unused backup
elapsed when the local monitor did not complete its follow-through; another run
must not depend on the chat process staying alive.
