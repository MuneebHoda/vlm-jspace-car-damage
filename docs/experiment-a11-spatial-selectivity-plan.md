# A11: Spatial Selectivity of Donor-Independent Steering

Exploratory protocol proposed on 2026-11-20. **Plan only: A11 is not implemented,
tested or executed.** A10 results are unavailable and are not an input. Approval
of this plan does not authorize paid CPU/GPU resources. Existing A10 execution
authorization and reservations do not cover A11.

The question is whether the frozen A7 lamp prototype changes lamp reporting more
when applied at annotated lamp locations than at equally sized other locations.
Annotation-negative photographs separately measure induction of lamp reports at
prespecified control locations. This is an annotation-guided location experiment,
not an annotation-free damage detector.

## Verified reuse and artifact gate

- Checkpoint and processor: `Qwen/Qwen2.5-VL-7B-Instruct`, revision
  `cc594898137f460bfe9f0759e9844b3ce807cfb5`, native BF16, post decoder block 0.
- Original A7 SVD25-derived broadcast prototype, unchanged bytes and metadata:
  artifact SHA256 `ac0edb6fae97f40ed82a5862971b802c1c1f4101374fcc50dce16ae2fd6cb625`;
  direction SHA256 `fb42401c1e09672f9942fce5a028947c7ffe36161c71377a42bae14d99121c80`.
- Exact A7 evaluation cohort: eight lamp-positive and eight annotation-lamp-negative
  TRAIN photographs. Consume its saved `prepared/cohort.json`; do not run cohort
  selection again under an A11 study name. Preserve the fitting/evaluation
  exclusions and original cohort order. No final-test files or split loader.
- Both exact prompts, `closed_v1` and `closed_v2`, and existing greedy decoding
  (`do_sample=false`, `num_beams=1`, `max_new_tokens=96`).

During planning, the existing private file
`~/.local/share/vlm-jspace/experiment-a7-h100-20261030-attempt01/preparation-inputs.tar.gz`
was read without extraction or model loading. All eight manifest-listed members
matched their SHA256 values; the config matched the public A7 config, the prototype
matched its frozen digest, and the private cohort contained exactly 8+8 TRAIN
entries. The manifest digest was
`a5fb84d92e19fc12241a8f0d16921745bc4e59638c15bf428db0f4126b1be3b8`.
This verifies input bytes, not runtime compatibility or the current dataset cache.

The preserved `private-results` extraction directory is empty. The historical
private `preserved.json` record contains the full-results cloud archive pointer:
1,025,626,052 bytes, SHA256
`0ffc52e7612687d6ce47fee016892db418feb190095dda7861568d7ba06a5274`.
Its present cloud accessibility was not checked. Do not infer archive loss from
the empty directory. A11 needs the verified preparation bundle, not an A7
inference rerun or the full A7 results archive.

Before implementation is frozen, validate the preparation through A7's existing
validator, including tensor/direction checks and exposure lineage. On the approved
execution host, verify TRAIN annotation/image hashes, prototype and random-control
bytes, processor implementation hashes, actual pixel tensors/grid/token positions,
and checkpoint/environment compatibility. Missing inputs or permissions stop the
affected stage with their exact identity; they never trigger a refit or replacement
cohort. Originals remain unchanged; all A11 outputs use a separate private root.

## Six conditions and magnitude

The scientific inventory is **16 photographs × 2 prompts × 6 conditions = 192
assessments**, including fresh baseline and sham assessments. Geometry failures,
invalid outputs and failed norm matches retain their planned cells and reasons.

| Condition | Applied intervention |
|---|---|
| `baseline` | Original unmasked photograph; no intervention hook. |
| `sham` | Same all-image hook path as A7, with no edit. |
| `all_image_prototype` | Exact A7 `reusable_source` over all prepared image tokens. |
| `target_region_prototype` | Same frozen prototype over the target/control-region token set. |
| `wrong_region_prototype` | Same prototype over an exact-shape, equal-count, disjoint translation. |
| `target_region_random` | A7's frozen seed-1 hidden-space direction, broadcast on the target/control set; matched to the achieved target-prototype BF16 norm. |

For a prototype support with `n` tokens, preserve A7's original requested magnitude
`64.28855495523112 × sqrt(n)`. Use the existing `compact.bf16_source` construction
and deterministic 32-step scalar search, with unchanged relative tolerance
**0.001**. Equal-area target/wrong edits have equal requested norms. Their actual
BF16 norms and multipliers can differ because their underlying states differ.
Do not increase a regional edit to the all-image total norm or tune strength using
outputs. The random arm matches the *achieved* target-prototype norm, not its ideal
norm. Use one fixed random direction across photographs/prompts, with no seed search.

Record token count, direction norm, requested norm, pre-rounding scaled-edit norm,
applied multiplier, achieved BF16 norm, relative mismatch, rounding L2 residual,
changed-token count and source/state hashes. Save best attempts for unrepresentable
matches and mark them unavailable; never relax tolerance. Prototype metadata still
says A7's original all-image policy; A11 support policy belongs in A11 records,
without modifying the artifact. All-image construction must match A7 byte for byte
for identical synthetic inputs and real pilot states.

## Output-blind spatial rules

Use A5's `models/spatial.py` mapping: verified pinned processor, actual smart-resize
geometry, merged-token grid, patch ordering and exact original-prefix image-token
positions. No assumed correspondence to an unresized 28-pixel grid. Keep the existing
inclusive annotation rasterization and **at least 1%** pixel-overlap threshold.
No gray masking or donor clean-minus-masked state is used in A11.

**Positive photographs:** target is the union of annotated lamp regions mapped to
merged image tokens. Use A5 `select_controls` for the wrong region: an in-bounds
translation of the exact token footprint, disjoint from target, minimizing overlap
with all annotated damage, then resolving ties by the existing seed-17 hash rule.
Keep minimum-overlap controls even when overlap is nonzero, as A5 permits. Record
overlap with lamp and every other annotation and the annotation-negative flag;
never call such a region undamaged. Provide an annotation-free-control sensitivity
summary alongside the full-cohort primary; do not replace the primary with it.

**Negative photographs:** filter the frozen A7 cohort order into its positive and
negative lists and pair their first entries, second entries, and so on. Express
the paired positive's footprint as exact integer offsets `(r-r_min, c-c_min)`.
Transfer these offsets and their token count unchanged to the negative grid, with
no relative-grid scaling or resampling. Select
site A from all in-bounds translations by minimum total annotated-damage overlap,
then stable-hash tie-breaking with `[17, "a11-negative-site-a", image_sha256, dr, dc]`.
Select site B as a disjoint exact-shape translation of site A with A5's control
rule. Site A fills the target-region arm, site B the wrong-region arm. These are
prespecified control regions, not presumed lamp locations. Save their annotation
overlaps. If the positive footprint is empty, cannot fit, or has no valid disjoint
control, preserve unavailable cells; no clipping, resizing, smaller substitute,
new photograph, or outcome-guided fallback.

Select and freeze all supports before inference or inspection of saved A7 answers.
Use the same grid cells for both prompts, mapped independently to each prompt's
verified sequence positions. A grid mismatch is a compatibility failure. Store the
private pairing, geometry, annotation hashes, translations, tie inputs and selection
hash in the run manifest. Public figures use aggregate plots or token schematics,
not private photographs or identifiable support maps.

## Primary comparison and saved-record analysis

For each of the **eight positive photographs**, compute lamp-report indicator in
target minus wrong region separately for each prompt, then average its two paired
differences. The primary estimate is the mean of those eight photo values. Include
baseline successes and failures; do not restrict to newly recovered or responsive
cases. Use the existing descriptive photo bootstrap, **2,000 resamples, seed 17,
95% percentile interval**, retaining both prompts together. Publish the eight-photo
denominator and paired both/target-only/wrong-only/neither counts at the prompt-pair
level: 16 comparisons per stratum, 32 overall. Keep uncertainty at the photograph
level, with eight photos per stratum; the two-prompt photo means are not binary.
The sample is
small and a degenerate interval does not establish population certainty.

Report negative site-A versus site-B results separately, together with each arm's
lamp-report increase over its own baseline. On negatives, lamp introduction is
annotation disagreement, not recovery. All six arms receive stratum-specific
lamp-report rates, baseline transitions and photo-level uncertainty. All-image
versus local comparisons are secondary because edited area/total magnitude differ.
Prespecify target-versus-random as a secondary direction-control comparison.

For each valid baseline/condition pair, let `T` be annotation labels, `B` baseline
labels and `C` condition labels. Record all added `C−B` and removed `B−C` labels;
correct non-lamp labels lost `((B∩T)−{"lamp broken"})−C`; newly introduced
unannotated labels `(C−T)−B`; and unannotated labels already present in baseline.
Report every non-lamp class separately. Joint outcomes distinguish target recovery
with/without correct-label loss and with/without newly introduced unannotated labels.
Also retain destruction of an already-correct lamp report and negative lamp induction.
Report pairwise lamp success/failure overlaps for all methods, not just the primary.

Invalid JSON remains a completed invalid-output cell; follow A7's explicit
lamp-report scoring convention of no reported lamp and report invalid rates beside
it. Do not treat an invalid baseline as an empty label set for collateral analysis:
those paired label transitions are undefined. Failed, missing and unavailable cells
remain distinct. If either prompt of a required photo comparison is unavailable,
the full-cohort estimate is null; publish coverage, any complete-photo descriptive
estimate and worst/best-case bounds rather than silently shrinking the cohort.

## Implementation order and engineering gates

1. Add a narrow A11 configuration, spatial application/runner and saved-data
   report adapter. Reuse `reusable_run.prepared_material`, `assess`, `candidates`,
   `persist`/`CellStore`, `compact.bf16_source`, `restoration_sites` execution,
   A5 `region_site`, existing intervention hooks and `reusable_report.interval`.
   A7's condition and
   all-image validators are intentionally strict: do not weaken or rewrite them.
   No generic experiment framework, new dictionary, K change or layer search.
2. Before any real inference, add and run CPU-only synthetic checks for odd/aspect
   ratio geometry and overlap boundaries; prompt-specific token indices; exact-shape
   equal-area controls; disjointness; deterministic ties; output-independent negative
   pairing/selection; impossible geometry; all-image parity; sham/zero/native-copy
   parity; selected image-only hook scope in generation and teacher forcing;
   untouched unselected/text/generated/padding coordinates; original magnitude per
   token; actual BF16 scale/norm/rounding accounting; zero direction, overflow and
   unrepresentable targets; and all 192 inventory cells including invalid/failure
   states. Test collateral set arithmetic and photograph-level grouping using
   synthetic saved records. Run relevant existing regressions and required lint/type
   checks. Publish actual commands/results, never inherited A7 test counts as A11.
3. Freeze code/config/prototype/cohort/geometry hashes and an executable command
   after those checks. The command does not exist yet and is not presented as ready
   to run. Keep raw images, activations, answers and per-image records outside Git.
4. **After separate paid-resource authorization**, run a small engineering pilot on
   one previously exposed TRAIN positive and one previously exposed TRAIN negative,
   both outside A11 and prototype fitting. Prespecify them by annotations and hashes,
   never model answers. Reuse A7's engineering photo if eligible; select the negative
   from the recorded exposure pool by seed-17 hash. No eligible engineering pair
   means a stated prerequisite, not use of scientific photos for tuning.
5. Pilot workload: `2×2×6=24` study-arm assessments, eight additional zero/native-copy
   assessments, and four existing final-block identity/logit checks: **36 engineering
   work units**, separate from 192 scientific assessments. This is numerical sanity,
   not a new scientific intervention layer. Gates: exact scope; sham/zero/copy
   logits parity `1e-5` and matching generated outputs; all-image replay parity;
   actual norm tolerance `0.001`; valid frozen geometry; no unavailable controls.
   Invalid outputs are retained and diagnosed without tuning prompts/prototype;
   model-reporting success is not an engineering pass criterion.
6. Preserve all pilot outcomes and measure rate, peak memory and disk growth.
   Any correction requires a versioned record and rerun of affected gates, with no
   outcome-based choices. Admit the 192-cell study only under an authorized budget
   after the engineering gates pass. Independently replay saved edit/norm/scope and
   reporting calculations on CPU before exporting approved aggregates.

## Resource planning and deliverables

Historical A7 measurements, not A11 measurements: the same 192 scientific cells
plus 18 engineering checks took **535.27 seconds in the runner** and **611.64 seconds
including worker setup** on one full H100 with 99,981,918,208 bytes VRAM. The existing
preflight is H100-specific; A100 execution is not claimed compatible without review.
No current capacity, price or booking was checked for A11.

With 36 engineering units, the analogous conservative planning formula is
`228 × max(5 seconds, measured pilot seconds/unit) × 1.25 + 1,500 seconds`, or
**48 minutes 45 seconds at the floor**. This is an initial estimate, not a measured
A11 guarantee; heterogeneous copy checks and geometry overhead must be reconciled
with the actual pilot. Preserve A7's minimum **2 GiB free-space floor** throughout
execution. Before scientific admission, require capacity for measured projected
remaining outputs plus a stated margin and that free-space floor. Output capacity
has not yet been measured for A11. Existing model/TRAIN caches are additional
prerequisites, not included in the output projection or free-space floor.
Stage only required TRAIN material on approved execution storage; do not download
raw datasets, activations or weights to the laptop. Preserve originals and use a
new private A11 output directory. No A10 reservation is consumed or altered.

The eventual concise report will include one comparative figure: six-arm lamp
reporting by stratum with photo intervals, the paired target/wrong comparison,
recovery/collateral outcomes, actual norm summaries and unavailable/invalid counts.
The reproducibility record will contain code/config/environment hashes, exact
private input-manifest hashes, frozen geometry and seeds, tested run/replay commands,
workload/resource measurements and public aggregate checksums. Raw private records
remain private. Null, failed and unfavorable results appear with the same visibility
as positive results.

A positive location contrast would show spatial dependence of this one frozen
prototype at this site and magnitude on these photographs. It would not establish
anatomical localization in negatives, an exclusive visual receptive field,
annotation-free detection, unique neurons, causally isolated semantic features,
or independent test-set generalization. Annotation-negative does not verify true
absence. This reuses A7's explored cohort and possible prior criteria exposure;
all findings remain exploratory. A null result remains informative but cannot
exclude selectivity at other magnitudes, sites or data; those searches are outside A11.

Evidence reviewed: `configs/experiment-a7-v1-h100.json`, A7 public README and
`execution.json`, `docs/experiment-a7-v1-h100.md`, `docs/experiment-a7-execution.md`,
`compact.py`, `reusable.py`, `reusable_run.py`, `reusable_report.py`, A5 spatial
mapping/hooks, and the hash-validated private preparation bundle. No A11 code,
CPU tests, engineering pilot, scientific inference, cloud allocation or final-test
access occurred during this planning pass.
