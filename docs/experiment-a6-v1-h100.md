# Experiment A6 — compact block-0 restoration

Status: the separately authorized H100 study completed on October 23, 2026,
and its independent saved-data audit passed. Eight new training photographs /
ten eligible pairs produced 210 completed and 80 explicitly unavailable scientific
slots, with no failed cells. SVD K=10 recovered 8/10 lamp reports; native copying
recovered 9/10. Collateral additions did not improve. The compatible block-0
J-Space fit was blocked by the unchanged buffered 20-minute feasibility gate.
See the [results](../results/experiment-a6-v1-h100/README.md) and
[execution status](../results/experiment-a6-v1-h100/execution-status.json).
The [config](../configs/experiment-a6-v1-h100.json) and protocol settings below
were frozen before confirmation outcomes. A7 remains unexecuted.

## Evidence and dependency

PRs #38–41 are merged; current `origin/main` is `5eb6eb1`. A5 [PR #42](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/42)
is open and draft. This separate A6 worktree/branch is based on its verified head
`7b4535ad63be1d07ad1b71bf34e12c38c7f6fa44`; the A6 PR targets that research branch.
Neither A5's worktree nor its original GPU producer/data are modified.

A5's immutable GPU producer is `c606181`. Its saved-data audit passed after a
JSON tuple/list reporting fix; science data were unchanged. On 24 fresh training
photos / 40 eligible pairs, native lamp-region, all-image and full-prefix copying
recovered 34/40, 38/40 and 39/40. The lamp region used photo-averaged 20.00% of
visual positions. Thus **case A is frozen: post-decoder block 0, A5 lamp-region
positions**, even if A6 has failures there. No A6 outcome may switch the site or
remove a native-copy failure. Spatial origins do not imply exclusive receptive
fields: image preprocessing, vision attention and decoder attention mix regions.

The older layer-22/pre-generation J100 intervention recovered **0/48** eligible
pairs. Its K=25 whole-state reconstruction error was **0.9889**, versus **0.9771**
ordinary. These are retained negative findings at a different site and on a
different reconstruction target, not directly comparable A6 delta errors.
The old J100 has source blocks 19/22/26 and is **incompatible with block 0**.

## Mathematical definition

At exactly the same prepared prefix coordinates, let native BF16 arrays be
`H_clean`, `H_masked`. Compute `Delta = H_clean.double() - H_masked.double()` at
the frozen selected positions, shape `[n_positions, 3584]`. Projection and signed
least squares use floating-point matrices; the actual replacement is always
`(H_masked + reconstructed_delta).to(BF16)`. Native copying and full difference
must agree exactly at selected coordinates, independently of whether either
recovers the label.

The component budgets are **K = 1, 5, 10, 25**, without an adaptive search.

| Arm | Definition |
|---|---|
| Native | Exact original clean BF16 states at the selected coordinates |
| Full difference | Float64 clean-minus-masked addition, then BF16; exact native reference parity |
| Sham | Masked-to-masked copying; true observer/no-op and zero modes also run in engineering |
| SVD | Projection onto the first K rows of the frozen training-only uncentered SVD basis |
| Ordinary | Signed shared-support pursuit over same-checkpoint untransported vocabulary rows |
| J-Space | Same pursuit over a **complete compatible newly fitted** block-0 transported dictionary |
| Random controls | One seeded random subspace per method/K, matching the primary selected span rank and actual BF16 edit norm |

For vocabulary methods, rows are unit-normalized
`(W_U * learned_final_RMS_gain) @ J`; ordinary uses `J=I`. Eligibility is every
decodable tokenizer ID except declared specials, excluding undefined output
padding. Save unembedding/gain/eligible-ID/transport/dictionary material hashes.
Dictionary row indices resolve through the saved eligible-token-ID vector.
Token pieces name dictionary vectors; they are not validated damage concepts.

Signed group orthogonal matching pursuit selects the row maximizing the summed
squared residual correlation over selected positions. It then refits **signed**
coefficients by float64 least squares (`gelsd`, relative cutoff `1e-6`) over all
selected atoms. This is a bounded greedy heuristic, not globally optimal sparse
coding or the old nonnegative pursuit. Supports are nested; K snapshots retain
component indices, full signed coefficient matrices and selection history.

K is the number of shared dictionary atoms. **Every selected position has its
own K coefficients**; this is not K scalar coefficients for the entire image.
Record actual selected-span rank, reconstruction matrix rank, nonzero coefficient
count, coefficient magnitudes, coefficient/dense-coordinate ratio and between-photo
support Jaccard. For each pair, report Frobenius relative error, cosine, retained
energy before casting, and actual applied BF16 error/cosine/energy/rank, norm,
rounding error and modified-token count. Rounding may inflate the applied rank.

Random bases use seeded Gaussian QR with the primary span rank. Project the
same oracle delta, then use bounded 32-step scalar bisection to match that primary
method/K's **post-BF16** norm within the existing **0.1%** tolerance. Unattainable
matches become unavailable cells; no tolerance relaxation or outcome-based retry.
Seeds depend on identity/prompt/method/K, never observed behavioral outcomes.

## Compatible Jacobian feasibility

Follow [the pinned mathematical contract](methods/jlens-contract.md), not a
single-logit or class-loss gradient. Source is post-block 0; target is post-block
27 **before final normalization**. Matrix orientation is `[target, source]`.
Sum target cotangents over unpadded valid prefix positions, average source
gradients over the same positions (`skip_first=16`, exclude final prompt token),
then average four clean training prompt contexts equally. Final normalization
gain is used once in dictionary construction, not inside J. The four contexts
are the first four A5 eligible pairs whose photos belong to the frozen fit set;
actual image hashes and prepared inputs must reproduce A5's inputs.

Use frozen model parameters, a differentiable residual root after block 0 and
one target-coordinate VJP at a time. This is a full-width, native-BF16 derivative
estimate with higher-precision accumulation; four contexts do not equal J100's
corpus coverage. All 3,584 target dimensions are required in every context.

First probe dimensions 0–3 in all four contexts: **16 representative VJPs**, at
most five minutes. Extrapolate the measured full forward-plus-backward time by
`3584/4`, with **25% buffer**. This conservatively repeats forward overhead in
the forecast. Fit the full matrix only if that forecast fits a **20-minute**
fit cap and the remaining execution budget. OOM/time-cap or an invalid transported
dictionary produces an explicit blocked J-Space arm; partial rows are discarded.
No late J100, ordinary gradient, PCA direction or reduced matrix is relabeled
as a completed compatible fit. Other engineering/contract errors stop the run.

## Cohorts and exposure

Verified source preparation binds A5's original archive SHA-256
`73571b9692c4fc623a7347f3f7fe1b18d5fdbdb60d620854c398648cd595819b`,
152 screening records, 42 native-state files and its completed independent audit.
The union has **367 A1–A5 exposed training photographs**, including screening,
development and engineering, rather than only the 24 A5 evaluation photos.
This is an A1–A5 ledger, **not** a global never-exposed claim for the legacy
600-photo sparse-readout corpus. Older validation remains development evidence.

Before new outcomes, sort A5's 24 photos by
`stable_hash([17, 'a6-partition', identity])`: first **16 fit**, remaining **8 CPU
development**. No photo is split by prompt. The uncentered randomized SVD uses
`q=33, niter=4, seed=17`, with float64 QR orthonormalization. Training rows give
each photo equal weight and each of its eligible prompts equal weight, correcting
for different position counts. The exact basis bytes are frozen in the config.

Confirmation targets **8 new training photos / at most 16 eligible pairs**,
screened in fixed seed-17 hash order, both prompts recorded, capped at **60 photos**.
Exclude all 367 prior photos and therefore every fitting/development photo.
Freeze all eligibility records and the complete cohort before compact outcomes.
Eligibility is original clean generation reporting lamp and gray-masked generation
omitting it, with valid JSON. It never depends on patch success or geometry-control
availability. Keep a smaller valid cohort at the cap; retain unavailable/invalid,
failed, ineligible and native-copy failure records without substitutions.

No test file is read: the frozen **374-image final test split remains untouched**.
These are small, preregistered training-only diagnostic cohorts, not held-out
population confirmation. Average prompts within each original photo before all
cohort means/medians and paired native-reference differences.

## Behavioral endpoints and audit

Primary endpoint: actual cache-free greedy generated lamp reporting. The original
prompts, gray fill 128 and checkpoint/processor revision
`cc594898137f460bfe9f0759e9844b3ce807cfb5` are unchanged. Complete-answer likelihoods
and lamp margins for annotations and clean-generated labels are secondary.

Record retained annotated clean-reported non-lamp labels, newly introduced
unannotated labels, missing annotated labels, exact clean-answer/annotation
agreement and JSON validity. Unannotated predictions are not automatically false
damage. Invalid JSON is unrecovered, with unknown collateral outcomes. Incomplete
full-cohort metrics are null; paired comparisons retain their proper denominators.

Engineering reuses all 64 A5 cells / 40 identity checks and adds native/full-delta/
sham assessments for both prompts: **70 cells / 44 identity comparisons** plus
explicit next-token checks. Native copied values and all unselected/generated
coordinates require exact zero error; identity LL/logit tolerance remains `1e-5`.
The final-block sanity check, grid/modality/RoPE checks and immutable result cells
are retained. Model, source, config, lock, processor, corpus, tensor and coefficient
lineage are saved. One GPU lock enforces one execution queue.

The offline audit uses saved BF16 states, original-photo hashes and independently
prepared processor inputs. It reconstructs all patches, projection/least-squares
solutions, seeded random controls, post-cast norms/ranks, raw generated-label and
collateral metrics, and secondary score differences. It exhaustively checks each
signed-pursuit support step's winner against all dictionary rows; a preregistered
`1e-5` relative score allowance handles CPU/GPU reduction ties, while all existing
native-copy and unselected-coordinate tolerances remain unchanged. Exact applied BF16 rows and the chosen scale are also retained privately. The audit checks their rounding intervals at float64 tolerance `1e-12`, rather than repeating the scalar norm search on another CPU. These audit rows are not counted as compact representation size. Audit data stay
private; exports contain aggregate statistics and measurement-derived figures only.

Immutable completed stages/cells can resume under the same source and deadline.
Failed cells remain durable and require a corrected new run, not overwrite.
An interrupted fit is not a complete J-Space checkpoint or scientific failure result.

## Resources and publication

The [resource proposal](../results/experiment-a6-v1-h100/resource-proposal.json)
uses measured A5 H100 engineering time and measured A6 CPU replay, with new GPU
feasibility and decomposition admission gates. **Fresh A6 GPU authorization was
received on October 23, 2026.** Execute on one full H100, one queue, at most **4 hours / 16 SUs**, with an owned
150 GiB boot disk. GPU execution stops 45 minutes before lease end for private
preservation; no automatic extension. Archive/dictionary hashes must verify before
early owned-resource cleanup. The independent CPU audit follows compute release.
Preserve raw cloud artifacts if local networking interrupts retrieval; no audited
success is declared until the local archive and numerical audit pass.

There are 27 patch conditions per eligible pair plus clean/masked baselines:
at most **464 scientific slots**, plus 70 engineering assessments. A blocked
J-Space arm remains explicit at all eight of its method/K/random slots per pair.
Wrong-image/wrong-concept arms are deferred to keep this first bounded comparison
interpretable and affordable. No additional dependency or model is introduced.

Reporter figures derive from actual run records: (1) aggregated full-difference
versus compact RMS profiles, (2) error versus K, (3) generated recovery versus K,
(4) non-lamp collateral changes, (5) actual BF16 norm versus recovery, and (6)
method comparison at K=25. Public profiles average hidden-coordinate bins and
photos; individual activation vectors and licensed figures remain private.
CPU reconstruction plots are explicitly labeled as such; no unrun behavior panel
is fabricated. Human scientific review remains pending; do not merge automatically.

## Execution record — October 23, 2026

GPU producer `379af7280f7631517082d77e6a3555ae036100ee` passed the complete
70-cell / 44-identity engineering gate on one native-BF16 H100. The four-context
16-VJP probe forecast 1,255.13 seconds with the required 25% buffer, above the
unchanged 1,200-second full-fit cap. No full transport or transported dictionary
was fit; ordinary/SVD/random methods continued as prespecified. The successful
runner took 1,018.87 seconds. All 290 cohort slots, including 80 unavailable
J-Space/control slots, and 24 screening records were preserved privately.

An earlier adapter error stopped before screening and was corrected in a new
immutable producer with real-adapter/BF16-hook regression coverage. An independent
reporter correction handles exact float32-mediated BF16 midpoint casts; no GPU
outcomes, scientific tolerances or frozen methods changed. The complete audit
verified 190 patched cells, 40 signed-selection certificates, 5,103 hook calls
and 46,765 generated-coordinate comparisons, with zero native/unselected error.
The six exported figures are derived from those audited measurements.

Both attempts' owned VM/disk/lease/security-group resources were independently
confirmed absent, credentials revoked, and private cloud/local archives verified.
Their aggregate lease-start-to-teardown upper bound is 31.01 minutes (about
2.07 SUs at four SUs/hour, an estimate rather than a billing statement), within
the original four-hour / 16-SU authorization. The A1–A6/source-fit exclusion
ledger now covers 379 photographs, including all 12 newly screened photos.

## Donor-independent A7 handoff

`fit_reusable` creates a training-only mean-delta prototype projected into the
fixed SVD space and a training-derived per-token magnitude. It is implemented
and may be constructed from fit photos, but **no reusable behavioral evaluation
has run**. `reusable_source` accepts only masked states, prepared input, training
direction/magnitude/provenance and the evaluation identity. It rejects overlapping
photos and selects **all image tokens from the prepared input**, requiring neither
an evaluation clean donor, annotation region nor correct missing label. A single
broadcast prototype is rank 1, even when represented inside a 25-dimensional basis.

Conditional A7 design: after A6 review, freeze this rank-1 training prototype and
training-median magnitude; evaluate eight new lamp-positive and eight new
annotation-lamp-negative untouched training photos with both prompts. Exclude all A1–A6
fit, development, screening and engineering exposures. Use unchanged baseline,
sham and three rank-1/norm-matched seeded random directions. Do not select K,
sign, magnitude, site or eligibility using an evaluation clean donor or label.
Report target changes and collateral/annotation-relative additions on both strata,
including initial omissions and already-reported cases. Annotation-negative is
not guaranteed damage-free. Any oracle reference is a separate diagnostic, never
an input to reusable inference. Selection is prospective, not an A6-validated
deployment recommendation; A7 needs its own evidence and authorization. The
[handoff](../results/experiment-a6-v1-h100/a7-handoff.json) freezes six future
conditions per prompt (unchanged, sham, prototype, three seeded rank/norm-matched
random controls), for 192 scientific slots before engineering checks.
