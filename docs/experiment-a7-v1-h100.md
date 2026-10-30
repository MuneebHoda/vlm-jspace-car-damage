# Experiment A7 v1: donor-independent steering

Status: exploratory H100 execution and independent CPU replay completed on 2026-10-30.
All 192 scientific cells completed; see the [audited results](../results/experiment-a7-v1-h100/README.md).
Study: `experiment-a7-donor-independent-v1-h100`. The machine-readable design is
[`configs/experiment-a7-v1-h100.json`](../configs/experiment-a7-v1-h100.json).
Execution and preservation commands are in [the resource plan](experiment-a7-execution.md).

## Approved exposure amendment — 2026-10-30

Before any new A7 inference, the user explicitly approved: "Run as exploratory:
keep the 192-cell design and document possible prior criteria exposure."
The criteria-run photograph IDs could not be located in the available repository,
local files or connected Drive. Its reported 489 lamp-positive photographs equal
the entire TRAIN lamp-positive count, but actual membership remains unverified.
Therefore the unused-photo requirement for that team criteria exposure is waived
for this attempt. Do not label the cohort untouched, globally unseen, or independent
of all team work. It remains disjoint from the documented A1–A6/source-fit union
and the conservative single-class exclusion. Three available swap CSV ledgers
were checked: all their photos were single-class TRAIN images and none overlaps
the prepared A7 cohort.

The prepared cohort, prototype, magnitude, site, prompts, six conditions, 192-cell
inventory, numerical tolerances and endpoints remain unchanged. This is an
exploratory feasibility run with possible prior criteria exposure. Record this
limitation in every scientific summary and preserve the explicit approval with
the raw run. Publication and final-test access remain outside the authorization.

## Question and frozen intervention

Can one fixed training-derived update influence damage reporting on new evaluation
photographs without an evaluation donor, damage polygon, or fitted coefficients?
This is a feasibility experiment with an SVD-derived prototype. It does not test
validated J-Space semantic steering or establish a general multimodal workspace.

Use the existing A6 handoff unchanged: Qwen2.5-VL-7B-Instruct revision
`cc594898137f460bfe9f0759e9844b3ce807cfb5`, its pinned processor, native BF16,
post-decoder-block 0, every image-token position in the actual prepared input.
Prompts `closed_v1` and `closed_v2` and decoding are imported unchanged from
`experiments.py`; the executed protocol also records their full contents.

The immutable prototype is the existing mean clean-minus-masked training update
projected into the training K=25 SVD space. Its file SHA256 is
`ac0edb6fae97f40ed82a5862971b802c1c1f4101374fcc50dce16ae2fd6cb625`.
Its fixed unit direction is broadcast across all selected positions. The target
Frobenius norm is the frozen training median per-token magnitude
`64.28855495523112` times the square root of the number of image positions.
The existing BF16 constructor realizes that magnitude with deterministic numerical
scale search; it does not optimize a generated answer or use an evaluation donor.

The intended real-valued update is `ones(number_of_image_tokens) outer direction`:
rank 1. K=25 describes the training projection space, not 25 independently applied
directions. BF16 addition to distinct native hidden states can make the *actual
quantized difference* higher rank. Save both ranks, actual rows, scale, and norm;
do not claim the realized BF16 matrix is exactly rank 1 when it is not.

In A6, the clean evaluation donor and its lamp-region mask supplied a different
target delta and fitted reconstruction coefficients for each pair. A7 applies
the same direction and training magnitude to natural, unmasked photographs.
The operator interface accepts hidden state, prepared positions, prototype, and
photo identity. Evaluation labels are supplied only to scoring and metadata.
No polygon, donor, label, or per-image coefficient input exists in the operator.

## Cohort and exposure boundary

Select eight annotation-lamp-positive and eight annotation-lamp-negative TRAIN
photographs. Exclude the exact A1–A6/source-fit union of 379 photo identities;
its sorted-content SHA256 is
`7f41fd03a689eeafe70b3e3832d10c063b1a7a624e61f0dfa0fbdec4890edeb5`.
Also exclude additional documented team exposures. Order eligible candidates by
`stable_hash([17, study, photo_identity])` within each stratum and take eight each.
Selection occurs before inference; baseline reporting never determines eligibility.
Both prompts are retained for all 16 photos, including initially reported lamps.
The 374-image final test split is neither loaded nor used.

The prepared candidate cohort additionally excludes all 1,732 single-class training
photos described in Chenxin's preserved neuron-study draft. This adds 1,677 IDs
beyond the old union, producing 2,056 exclusions. There were 96 positive and 664
negative eligible candidates left. This conservative exclusion restricts this
candidate cohort to multilabel photos; conclusions must name that population.
The preparation's SHA-bound private ledger records its source and rationale.

Other team swap/criteria experiment memberships still require review. The legacy
600-photo readout ledger is not globally reconstructable. Thus this is separation
from documented A1–A6/source-fit and additional exposures, **not a global
never-exposed claim**. Review additional memberships before execution. If newly
identified exposures intersect the frozen candidate cohort, preserve this
preparation and make a new deterministic preparation before any A7 inference;
update the approval's manifest hash. Do not silently substitute photographs.

## Conditions and numerical gates

For each photo/prompt, execute baseline, sham, prototype, and rank-1 random
directions generated once using seeds 1, 2, and 3. There are exactly
16 × 2 × 6 = **192 scientific cells**. Control directions are fixed across all
photos and prompts. They match each pair's prototype **actual BF16 applied norm**
within relative tolerance 0.001. Save the best attempt and mark an unattainable
control `unavailable`; do not change direction, seed, tolerance, or design.

Before science, reuse the previously exposed A6 engineering photograph for both
prompts: six conditions plus zero-edit and native-copy identity (16 assessments),
then final-block native-copy logit sanity (two assessments). These 18 checks
are excluded from scientific denominators. Unavailable engineering controls stop
execution. Sham/zero/native-copy generation, likelihood, and initial-logit parity
must pass at 1e-5. The final-block copy must pass at 1e-5.

Each edited prefill, generation forward, and teacher-forced score must verify:
source layer 0; exact prepared image positions; exact applied native-BF16 rows;
zero change at all unselected positions; generated positions checked against the
current sequence length; and the actual norm within 0.001. A 1e-5 scalar replay
comparison allowance is separate from the frozen norm tolerance. No tolerance
is increased to obtain a completed cell. Cache-free generation reuses the same
frozen image rows while protecting every newly generated position.

## Frozen outcomes and inference unit

The primary endpoint is the positive-photo mean of prototype lamp reporting minus
the mean reporting of the three random controls. Compute the contrast per prompt,
average both prompts within each original photograph, then average eight photos.
An actual parsed generated `lamp broken` label is the reporting endpoint. Invalid
JSON is a reporting failure (zero), separately counted, not an excluded example.

Report each condition separately for positive and annotation-negative strata:

- Generated lamp reporting and invalid JSON; introduced lamp reports relative to
  a valid baseline; initially omitted/reported baseline subgroups with explicit Ns.
- Exact agreement with the complete CarDD annotation label set; per-category
  reporting and its baseline change; other damage labels added/removed; and loss
  of non-lamp labels that baseline correctly reported.
- Actual BF16 edit norm, complete annotated-answer log likelihood gain, and gain
  in the full-answer `with_lamp` minus `without_lamp` log-likelihood margin.

The margin candidates retain the other annotated labels and vary lamp presence;
their token lengths can differ. This is a complete-answer numerical endpoint,
not a length-normalized concept score or a substitute for actual generation.
Annotation-negative means no lamp annotation, not verified absence of all lamp
damage. Changes to other labels and negative-photo reporting constrain specificity.

Average prompts within photos. Report descriptive image-bootstrap intervals
(2,000 resamples, seed 17); no significance claim from eight photos per stratum.
Degenerate bootstrap intervals do not imply population certainty. Baseline-defined
subgroups are descriptive and can overlap at the photo level across prompts.
Keep all planned denominators. Missing, failed, and unavailable cells are distinct
from completed invalid generations. Full-cohort estimates are null if incomplete;
report known/unknown bounds and complete-photo counts rather than silently
analyzing only successful cells. Preservation metrics requiring two valid JSON
answers also report their complete-photo coverage.

## Provenance, persistence, audit, and reporting

Preparation pins config, prototype, seeded controls, train annotation SHA, all
selected photo bytes, exclusions, fit-photo disjointness, checkpoint lineage, and
the preparation manifest. It reads no generated outcomes. Private inputs and
raw outputs must remain outside Git worktrees. Public readiness files disclose
aggregate counts and hashes, not licensed photos, photo identities, or raw states.

Execution requires a clean immutable producer checkout and a fresh approval bound
to that commit, config, and prepared manifest. It verifies committed module bytes,
dependency lock, checkpoint shards, processor implementation, photo bytes,
cohort ordering, and frozen model dtype/architecture before science. Exactly one
full H100 80 GB and one execution queue are allowed; no fitting is performed.

Atomic `CellStore` records are immutable. Resume reuses completed outcomes;
failed cells remain failed and require a separately reviewed retry. A resume must
retain the same protocol, approval, reservation deadline, prepared inputs, and
producer. Saved input and edit artifacts must reproduce exactly. A deadline or
failure stops further science and preserves partial records and accounting.

`reusable_report` independently rebuilds processor inputs, selected positions,
seeded controls, BF16 rounding and norms from saved native states; verifies
source/artifact hashes and protection traces; redecodes generated token IDs;
checks complete-answer sums and margin arithmetic; and audits engineering
identities. This is saved-artifact replay, not independent model inference.
Likelihood correctness itself still relies on the pinned inference implementation.
A second contributor should review the audit and exposure ledger before any
scientific claim is published. Reporting runs only after audit and renders actual
positive/negative photo-level rates, with `NA` for incomplete arms. No A7 outcome
figure or scientific result exists at preparation time.

## Interpretation and return to J-Space

If the prototype exceeds matched controls on positives while preserving other
correct labels and limiting negative-photo reports, that supports reusable,
partially selective steering in this small training-only cohort. It does not
validate vocabulary-linked directions, test-set generalization, or a workspace.
If lamp reports rise in both strata, the result is compatible with a generic
reporting bias. If only likelihood changes, the numerical effect has not transferred
to the generated endpoint. If controls perform similarly, there is no evidence
of prototype-specific benefit. A null result limits this frozen direction/site/gain;
it does not establish that all reusable steering or all J-Space interventions fail.
Engineering failures support no scientific conclusion.

After A7, return to selective J-Space tests: train-only context-diversity and
conditioning diagnostics, held-out training reconstruction checks, nonorthogonal
coordinate interventions with the appropriate pseudoinverse, direction/sign and
norm-matched controls, category-specific preservation, and counterbalanced tasks
that require the same visual evidence without printing the same damage word.
Freeze each new experiment separately. See issues [#16](https://github.com/MuneebHoda/vlm-jspace-car-damage/issues/16),
[#18](https://github.com/MuneebHoda/vlm-jspace-car-damage/issues/18), and
[#21](https://github.com/MuneebHoda/vlm-jspace-car-damage/issues/21).
