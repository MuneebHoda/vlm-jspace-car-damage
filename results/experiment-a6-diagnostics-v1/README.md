# A6 saved-data diagnosis: reconstruction and transfer limits

This CPU-only exploratory analysis uses the completed full-J-Space follow-up:
producer `80e03972bd57f545c80d81b65965bb0d1d5dc440`, 290 completed/audited cells,
10 selected image/prompt pairs from eight original training photographs. A6 and
its full follow-up are merged into main (PRs #43 and #45). No model inference,
new fitting, final-test access, or historical result edits were performed here.

The existing pair-level results remain: native copying 9/10, SVD K10 8/10,
J-Space K1/5/10/25 0/10. These are restoration results on an exploratory cohort
chosen for baseline lamp omission, with known earlier A6 outcomes. They do not
establish a universal J-Space failure or generalization to unseen evaluation data.

## Measured geometry

The table averages prompts within original photographs before averaging photos.
Error is `||original_delta − applied_edit|| / ||original_delta||`; cosine compares
the complete flattened updates. The magnitude ratio is squared edit norm divided
by squared original-delta norm. It is not a percentage of semantic information.

| Method | K | Relative error ↓ | Cosine ↑ | Squared magnitude ratio | Photo-mean recovery |
|---|---:|---:|---:|---:|---:|
| SVD | 10 | 0.7281 | 0.6846 | 0.4694 | 0.8125 |
| SVD | 25 | 0.6405 | 0.7670 | 0.5889 | 0.6875 |
| J-Space | 10 | 0.9839 | 0.1785 | 0.0319 | 0.0000 |
| J-Space | 25 | 0.9678 | 0.2514 | 0.0633 | 0.0000 |
| Ordinary vocabulary | 25 | 0.9830 | 0.1831 | 0.0336 | 0.0000 |

![Measured A6 reconstruction and photo-level recovery](geometry-and-recovery.png)

J-Space K25 barely approximates the target difference compared with SVD K25.
Thus poor reconstruction and alignment are plausible contributors to the negative
behavioral result. This is an association, not an identified causal mechanism.
Also, increasing SVD from K10 to K25 improves geometry while reducing recovery;
better approximation alone does not guarantee the generated behavior. The native
copy reference in the figure is photo-averaged 0.875, corresponding to 9/10 pairs.

BF16 rounding L2 relative to the reconstructed edit was 0.00219 for SVD K25 and
0.00590 for J-Space K25. Mean absolute relative-error changes before/after BF16
were about 0.000003 for both; mean absolute cosine changes were about 0.000007
for SVD K10 and 0.000012 for J-Space K25. These small geometric changes make
rounding alone an insufficient account of the large reconstruction gap, but do
not rule out sensitivity of individual generations to numerical changes. Actual
BF16 differences can have higher matrix rank than their intended low-rank edits.
Norm-matched controls are magnitude checks, not semantic decompositions.

Photo-mean applied L2 norms were 531.13 for SVD K25 and 173.22 for J-Space K25
(473.62 and 122.61 at K10). Thus alignment and magnitude both differ between
methods; the observed comparison does not isolate a pure direction effect.
Random controls match their corresponding method's norm, not a common norm across
SVD and J-Space. Testing whether a larger J-Space gain changes generation would
require a new frozen, controlled experiment; no rescaling inference was run here.

## Selected vocabulary directions and fitting contexts

The saved dictionary contains 151,651 eligible token-linked directions from the
full 3,584 × 3,584 transport. Selected J-Space K25 vectors were checked against
saved dictionary rows and eligible IDs; component checksums were verified.
The complete aggregate token-frequency list is in [aggregate.json](aggregate.json).
Frequent pieces included `如果玩家` (6 pairs/5 photos), `缭` (6/5), `ovenant`
(4/3), `买卖` (4/3), and `属于自己` (4/4). Counts are support selections, not
independent discoveries. Multilingual fragments are not inherently meaningless;
these labels simply do not establish a validated lamp-damage interpretation.
Signed coefficients, nonorthogonality and context-dependent transport further
prevent treating token names as independently controlled concepts.

The four saved Jacobian contexts cover only **three distinct fitting photos**.
Their flattened Frobenius cosines range from 0.2411 to 0.9958. Two contexts from
one photo are very similar (0.9958); other pairwise similarities are 0.2411–0.3867.
Relative distances from the mean transport are 0.7629, 0.7779, 0.9538 and 0.9729.
The exact producer's ordered FP32 mean was replayed bit for bit. These statistics
show context variation and limited fitting coverage; they do not measure the
causal benefit of fitting more contexts or prove a particular transfer failure.

## What is known and what needs a new experiment

Existing artifacts support reconstruction/alignment/magnitude comparisons,
BF16 before/after geometry, token-selection distributions, context similarity and
within-cohort comparisons with recovery. They support the limited conclusion
that this sparse vocabulary-linked approximation poorly reconstructs these deltas.
They do not isolate causation among dictionary geometry, signed sparse pursuit,
context transfer, intervention site, gain or downstream response thresholds.

New controlled runs are needed to compare context-diverse fits, held-out training
reconstruction, alternative coordinate recovery, gain/sign/site interventions and
cross-task effects. Freeze those designs before outcomes. Do not rerun expensive
Jacobian fitting merely to explore a post-hoc explanation. A7 first tests whether
a fixed SVD-derived rank-1 prototype transfers without evaluation donors; even a
positive A7 result would not validate J-Space directions. Subsequent selective
J-Space and counterbalanced workspace tasks must test specificity and transfer.

## Reproduction

`python -m vlm_jspace.compact_diagnostic --a6-run PRIVATE_A6_RUN
--tokenizer-json PINNED_LOCAL_TOKENIZER_JSON --output NEW_OUTPUT_DIRECTORY`

This reads saved numerical artifacts and a local tokenizer only. It verifies the
A6 producer, component artifact hashes, selected dictionary rows and exact context
mean. Original independent A6 audit records remain authoritative for the rest of
the source run. The aggregate records source protocol/dictionary/tokenizer hashes;
figures use those measured aggregates and have been visually inspected. No raw
photo identities, licensed images, generated answers or private states are exported.
