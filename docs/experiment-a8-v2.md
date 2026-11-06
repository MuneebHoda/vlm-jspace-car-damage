# A8 v2 — Diagnosing and improving J-Space representations

Protocol frozen before new inference on October 30, 2026. The 24-photo pilot and
200-photo evaluation subsequently completed; see the
[results and audit record](../results/experiment-a8-v2/README.md) and
[next-experiment plan](experiment-a8-next-plan.md). The design below is unchanged.
Branch: `research/experiment-a8-v2-jspace`. Configuration:
[`experiment-a8-v2.json`](../configs/experiment-a8-v2.json).
The initial authorization was **one H100, four reserved hours / 16 SUs**,
including setup, pilot, evaluation, preservation and cleanup. The user subsequently
approved **four additional H100 hours**, making the cumulative ceiling **eight
H100 hours / 32 SUs**. See the [resource amendment](../results/experiment-a8-v2/budget-extension.json).
The scientific configuration remains frozen. Each execution phase retains its
four-hour limit; the continuation uses a separate, non-overlapping reservation.
The measured pilot must admit the study; the amendment does not permit silently
shrinking the cohort or changing the methods.

## Motivation and compatibility

J-Space is a vocabulary-indexed dictionary of residual-stream directions. Here
each ordinary readout row (unembedding times final normalization gain) is
transported through the source-faithful, complete 3,584 × 3,584 block-0-to-block-27
Jacobian and normalized. Its 151,651 eligible rows are directions in a common
hidden coordinate system; their vocabulary indices do not establish independent
semantic concepts or an image/text partition of hidden coordinates. See the
[mathematical contract](methods/jlens-contract.md).

| Evidence | Sample and condition | Interpretation |
|---|---|---|
| October 2 | 810 validation photos, two behavioral prompts; six classes/eight readout layers | Development behavior/readouts, not 810 causal interventions; original transport differs from A6 |
| A2 | 35/36 selected report pairs restored by early full-prefix copying | Broad oracle copy establishes a causal path; not sparse/localized/selective steering |
| A5 | 34/40 selected lamp report pairs, 24 photos, localized native copying | Annotation-localized oracle restoration on clean-recognized/masked-omitted examples |
| A6/full J | 10 report pairs, eight development photos; 9/10 native and 8/10 SVD10; J1/5/10/25 each 0/10 | Sparse transported vocabulary failed in this selected setting; not universal ineffectiveness |
| A7 | 16 new documented-exclusion-disjoint photos; 192 cells | Training-derived SVD prototype changed reporting with collateral/negative reporting; possible old criteria exposure |

Do not pool these denominators. Prompt-pair counts differ from independent-photo
counts. A6 SVD25 applied error 0.640537 and J25 0.967834 are photo-weighted;
historical recovery fractions such as 8/10 are prompt-pair fractions. BF16 changes
these errors by roughly a few millionths, which does not explain the large gap.
A8 continues the actual pinned 7B experiments; the original proposal's 3B model
was a planning reference and is not substituted into this comparison.

## Questions and falsifiable expectations

1. **Representation:** J25 error remains higher than the frozen task SVD25
   reference on most photos. Similar errors/energy retention would contradict this.
2. **Generalization:** class and prompt error distributions differ. Stable class
   distributions and small within-photo prompt changes would contradict this.
3. **Solver:** shared signed OLS lowers unscaled K25 error versus original shared
   signed OMP. A paired mean difference at/below zero contradicts improvement;
   a small improvement with high remaining error argues against a solver-only account.
4. **Fit coverage:** existing context matrices/directions differ substantially.
   Near-identical matrices and task alignment would weaken this explanation.
   Variation alone cannot establish that a new fit would improve causal recovery.
5. **Causality:** better reconstruction at matched actual edit magnitude increases
   generated focal reports without excessive other-label loss. Geometry gains
   without generated changes, or collateral changes, contradict that useful linkage.

Only question 3 has a primary contrast. Questions 1/2/4/5 and class/prompt searches
are descriptive exploratory secondary analyses. No significance filter, post-hoc
best seed, gain search or unbounded method/K sweep is allowed.

## Stages, roles and actual inventory

CarDD contains 4,000 photos: TRAIN 2,816, previously used validation 810, protected
final test 374. New preparation loads TRAIN only. The historical 810 behavior
records and published six-class/eight-layer readout aggregates are reused as
development evidence. Their native activation files are unavailable locally;
there is no claimed fresh replay of 810 native states.

The conservative union of A1–A7/source-fit and documented team single-class
exclusions is **2,072 TRAIN identities**, leaving **744**. Exact-byte groups are
also excluded if any member is excluded. Photo hashing and polygon/token-footprint
checks precede inference. The private ledger retains all 2,816 inventory entries,
labels, eligibility and excluded IDs; nothing is selected by generated outcomes.

| Category | All TRAIN | Remaining after documented exclusions | Valid nominal focal mask |
|---|---:|---:|---:|
| Dent | 1,242 | 627 | 627 |
| Scratch | 1,507 | 593 | 593 |
| Crack | 434 | 248 | 248 |
| Glass shatter | 469 | 68 | 68 |
| Lamp broken | 489 | 88 | 88 |
| Tire flat | 219 | 37 | 37 |

Counts overlap because labels are multilabel. All 224 selected photos are
multilabel. All have historical baseline behavior exposure (224/224); criteria
membership is unresolved. They are **not globally unseen**. Exclusion disjointness
is from documented source fitting/causal development, not all historical use.
This exposure limits generalization claims and is carried into every run/report.

* **A, retrospective:** all 40 compatible A5 pairs/24 photos and full-A6 ten
  pairs/eight photos; maintain original SVD fit16/development8 roles. Four full
  Jacobian contexts come from only three distinct photos. No new fit/inference.
* **B, engineering:** 24 distinct remaining TRAIN photos: eight each lamp, dent,
  scratch; both frozen prompts, no favorable outcome screening.
* **C, exploratory:** 200 different TRAIN photos: **80 lamp, 60 dent, 60 scratch**,
  both prompts. The 120 dent/scratch photos have no lamp annotation and use their
  own annotated focal damage masks; no artificial lamp-restoration target exists.
* **D, confirmatory:** all 374 test photos remain untouched. Any future final test
  requires an independently reviewed frozen protocol under issue #21.

The original approximate 100/100 allocation is infeasible after exclusions and
pilot separation: only 88 lamp photos remain. Eight go to engineering and 80 to
evaluation. This uses the remaining documented-eligible lamp pool; an independent
A9 lamp study will need new data or separately reviewed final-test authorization.
The frozen A6 lamp-trained SVD is a **transfer reference** on dent/scratch, not a
new multiclass-fitted upper bound. No new Jacobian or SVD fitting is authorized.

## Sample size and independent unit

The endpoint is broad paired reconstruction, not a claim of 200 conditional
restoration opportunities. The independent unit is a photo/exact-byte duplicate
group; prompts are averaged within photo. Stable hash selection (seed17, study,
stage, focal class, identity) freezes 224 distinct byte identities before inference.
All 2,816 TRAIN files have distinct exact-byte hashes. There is no certification of
perceptual duplicates or independent vehicles/scenes; original-photo identity is
the available grouping unit, and broader scene correlations remain a limitation.
Maximum evaluation screening is 200 photos; no top-up after observing omissions.
Report initially recognized/omitted counts, clean-recognized/masked-omitted prompt
pairs and distinct photos separately. No difficult example is removed.

Worst-case Wilson 95% widths for photo-binary endpoints are approximately 13.7
percentage points at N200, 21.4 at N80, 24.5 at N60 and 36.5 at N25. A planning
paired-binary discordance of .2 gives approximate half-widths 6.2, 9.8 and 11.3
points at N200/80/60. These are precision scenarios, not promised power. The pilot
does not select favorable endpoints. A complete 200-photo paired primary is the
target; at least 180 complete photos is the minimum useful coverage flag. Any
missing photo makes the full-cohort primary estimate null, with explicitly labeled
complete-case descriptions and conservative bounds. A conditional lamp subgroup
below 25 photos is flagged as inadequate for useful restoration precision.

The primary effect is the photo-mean **unscaled relative L2 error of OMP25 minus
OLS25**, paired on identical deltas and dictionaries. Positive means OLS improved.
Use 2,000 paired photo-cluster bootstrap resamples, seed17. Original allocation is
the target mixture, not population prevalence. Confidence intervals are descriptive
and include no model-selection correction; every secondary comparison is labeled
exploratory. Missing/invalid/failed/unavailable generated outputs remain in planned
reporting denominators as no valid report; continuous available-case metrics
explicitly state their sample sizes. No prompt or condition is an independent photo.

## Bounded method and intervention matrix

Keep pinned Qwen2.5-VL-7B revisions, official processor, greedy decoding, native
BF16, source post-block0 and annotation-focal image-token subset, target block27,
1% original-pixel polygon overlap and RGB128 masking. Verify actual processor
patch order, prefix/token/RoPE alignment, checkpoint bytes and source hashes.

Reconstruct at **K10/K25** using frozen SVD, ordinary vocabulary OMP, J-Space OMP
and the separately named **shared signed OLS**. OLS selects maximal fully corrective
SSE drop: squared group residual correlation divided by the candidate atom's
squared norm after projecting out selected support. It retains shared support and
signed per-position coefficients, FP32 correlations, FP64 conditioning and CPU
`gelsd` with rcond1e-6. Reject residual atom norm² ≤1e-6 of original. No change to
the Jacobian estimator or vocabulary eligibility is implied.

Logical generated conditions: clean, masked, sham, native focal copy, SVD25,
ordinary25, J-OMP10/25, J-OLS10/25, and one frozen seed17 random rank25 projection.
All non-native reconstructed behavior uses the **same pair's actual unscaled
SVD25 BF16 edit norm**, tolerance0.001. Report scales and actual ranks. This is a
new normalized intervention comparison, not a replication of A6 unscaled behavior.
The rank25 random control does not support a rank10-matched-control claim.
All use the same site/inputs; native copying is an explicitly labeled oracle.

Pilot executes sham separately plus zero/native-copy identities and a final-block
copy numerical sanity pair per prompt: **624 complete generation/scoring
assessments plus 48 numerical sanity comparisons (96 extra prefill forwards)**,
or 672 engineering accounting units. Evaluation uses **4,000 physical complete
assessments, 4,400 logical cells**: masked includes the passive no-op hook and sham
reuses exactly that assessment with a source-record hash. It contributes no extra
independent inference. Geometry: 448 total pilot/evaluation prompt pairs × eight
method/K payloads =3,584 payloads. Capture forwards, autoregressive token forwards
and teacher-forcing forwards are additional; one assessment is not one model call.

## Measurements, artifacts and verification

Record unscaled relative error, cosine, squared magnitude, rank, coefficient slots,
support/coherence/condition number/SVD alignment and unscaled applied BF16 quality.
Save actual norm-matched BF16 rows/scales, whole-prefix native captures, generation
token IDs/JSON, all token likelihoods, focal with/without margin, source/input/
photo/config hashes, mapping, timing and peak VRAM. Candidate helper legacy keys
`with_lamp`/`without_lamp` denote the declared focal class; this is explicit for
dent/scratch. Sources are private; Git contains aggregates/figures only.

For all annotated positives measure focal reporting, conditional restoration,
initially omitted cases, clean-answer and exact annotation agreement, other-label
loss/additions, invalid outputs and actual norm. Annotation-negative means absent
annotation, not verified absence. Distribution/class/prompt/support figures are
drawn only from recorded data. Historical six-class readouts do not establish
six-class causal generalization.

Independent CPU replay verifies the full selected-input mapping, all component
signed coefficients and geometry, saved BF16 rounding intervals/norms, protected
hook coordinates, JSON decoded from saved token IDs and likelihood sums/margins.
Greedy optimal selection is exhaustively checked against every dictionary atom
at every step on the **first cohort photo of each class, first prompt**, OMP/OLS25
(six sequences); other supports receive full coefficient replay, not a claim of
full exhaustive winner auditing. FP32 winner score tolerance1e-4 is frozen.
Pilot parity requires identical generated IDs and likelihood/logit differences
≤1e-5 for sham, zero and native-copy; the final-block copy must meet1e-5. This
replays saved measurements without a fresh CPU model forward pass.

Cells and numerical artifacts are atomic/immutable. A clean producer checkout,
fixed preparation, a single GPU lock and a hard lease-end deadline guard execution.
Completed cells are reused on resume; changed inputs/artifacts fail. A failed cell
is retained and blocks an unreviewed retry. Interruptions preserve prior cells;
missing planned cells remain in reports. No outcomes or private tensors enter Git.

## Retrospective result and next decision

Actual CPU analysis: OMP→OLS photo-mean error decreases **0.983926→0.979923 at
K10** and **0.967831→0.960710 at K25**. K25 improvement is only **0.007122**,
leaving far more error than SVD25 (~0.6405). No OLS generation has been measured
in this retrospective analysis. Context matrix pairwise cosines span .2411–.9958;
condition numbers are ~2.9–4.5 million individually and ~14.6 million for their
mean. These are numerical descriptions, not proof of a causal failure mechanism.
A5 SVD25 errors are .6161 on fit16 and .6419 on development8 photo means.

Additional fitting is **not yet necessary** to run the bounded solver/coverage
diagnosis. A future fit would be justified only after separating solver, magnitude,
context and task-transfer effects, with new disjoint fitting data and explicit
source-faithful versus alternative estimator labels. A9 should freeze selective
directions on fitting/development data and test collateral labels/negative controls
on independent evaluation photos; oracle A8 decompositions are not deployable
donor-independent control.

See [execution and cleanup](experiment-a8-execution.md) and
[retrospective evidence](../results/experiment-a8-v2/README.md). No new scientific
result should be described as completed until its execution/audit records exist.
