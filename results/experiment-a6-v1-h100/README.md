# Experiment A6 — compact restoration on a full H100

**Ten SVD components recovered 8/10 missing lamp reports (81.25% after averaging
prompts within each of eight photographs).** Native lamp-region copying recovered
9/10 (87.50%). Ordinary vocabulary directions and all available rank/norm-matched
random controls recovered 0/10 at every K. Compact SVD therefore reproduced much
of the privileged intervention's behavior, but **did not improve collateral-label
selectivity**. J-Space was blocked by its preregistered fitting budget and has no
behavioral result in this study.

The corrected GPU producer is `379af7280f7631517082d77e6a3555ae036100ee`.
The [validation record](gpu-validation.json) binds numerical-audit and rendered-artifact hashes.
The [full measured table](gpu/README.md), [aggregate data](gpu/aggregate.json),
[independent audit](gpu/independent-audit.json), [execution record](execution-status.json)
and [resource/backup proof](resource-outcome.json) contain the complete results.
The frozen [protocol](../../docs/experiment-a6-v1-h100.md) and
[config](../../configs/experiment-a6-v1-h100.json) retain all settings and failures.
This branch depends on verified A5 commit `7b4535a` / draft PR #42; neither A5 nor
A6 is merged automatically. Human scientific cross-review remains pending.

## Actual generated behavior

The site was selected before A6 outcomes: A5's block-0 lamp-region copy recovered
34/40 eligible pairs, supporting a localized positive reference. A6 screened 12
fresh training photographs under its fixed order and froze eight photographs /
ten eligible prompt pairs before any compact intervention outcomes. All 367
prior A1–A5/source-fit exposures were excluded. Both prompts were screened for
every candidate; all 24 screening records, including ineligible cases, remain
private. The frozen 374-image test split was not accessed.

| Method | K / span rank | Recovered pairs | Photo-averaged recovery | Applied relative error | Newly introduced unannotated non-lamp labels |
|---|---:|---:|---:|---:|---:|
| Native lamp-region copy | Full state | 9/10 | 87.50% | 0.0000 | 0.7500 |
| Full clean-minus-masked difference | Full state | 9/10 | 87.50% | 0.0000 | 0.7500 |
| SVD | 1 | 1/10 | 6.25% | 0.8983 | 0.0625 |
| SVD | 5 | 7/10 | 75.00% | 0.7925 | 0.7500 |
| SVD | 10 | 8/10 | **81.25%** | 0.7281 | 0.8125 |
| SVD | 25 | 7/10 | 68.75% | **0.6405** | 0.9375 |
| Ordinary dictionary | 1 / 5 / 10 / 25 | 0/10 each | 0% each | 0.9830 at K=25 | 0.1250 at K=25 |
| SVD-matched random | 1 / 5 / 10 / 25 | 0/10 each | 0% each | 1.2085 at K=25 | 0.1250 at K=25 |
| Ordinary-matched random | 1 / 5 / 10 / 25 | 0/10 each | 0% each | 1.0016 at K=25 | 0.1250 at K=25 |
| Sham / masked baseline | 0 | 0/10 each | 0% each | 1.0000 for sham | 0.0000 |
| J-Space / J-Space-matched random | 1 / 5 / 10 / 25 | Unavailable | NA | NA | NA |

All means average eligible prompts within the original photograph first. Raw
pair proportions differ because two photographs contribute both prompts. The
complete 290-slot inventory contains **210 completed and 80 unavailable slots,
zero failed scientific cells, and zero invalid generated JSON outputs**. All
ten pairs remain in every planned condition's denominator, including the native
copy failure. J-Space means are unavailable, rather than zero-recovery results.

K=10 is the best measured compact setting here, not a statistically established
winner or a deployable direction. Its recovery is 6.25 percentage points below
native copying. Five components recovered substantially more behavior than one;
25 reduced reconstruction error further but recovered fewer lamp reports than
ten. Better reconstruction was therefore not monotonically better restoration.

## Compression, signed coefficients and collateral effects

The training-only uncentered SVD uses 16 A5 fitting photographs; eight separate
A5 photographs supplied CPU development measurements. New confirmation photos
did not fit the basis. At K=25 the new cohort's applied SVD edit retains 58.89%
of the full delta's squared magnitude, with relative error 0.6405. Ordinary
signed group pursuit retains only 3.36% at K=25, with error 0.9830 and no lamp
recovery. This supports poor coverage by this particular ordinary dictionary /
25-atom solver, without establishing a unique explanation for behavioral failure.

K counts shared basis vectors or dictionary atoms. Every selected visual
position has its own signed coefficients: the K=10 condition averages **1,300
nonzero coefficient slots per photograph**, not ten scalars per image. The
pre-cast span ranks equal K, while native BF16 quantization yields a mean
**applied matrix rank of 130** for the nonzero edits. Exact ranks, coefficients,
norms, rounding, modified positions and provenance are distinct in the aggregate.
Full coefficients, dictionaries and state tensors remain private. For scaled
random controls, applied squared-magnitude ratios are imposed by norm matching;
they do not mean that the random direction retained that much target information.

At useful recovery levels, selectivity did not improve: SVD K=10 introduced
0.8125 previously absent, unannotated non-lamp labels per photo, versus 0.7500
for native copying. K=5 matched native collateral additions with lower recovery;
K=25 increased them to 0.9375. Native and SVD K=5/10/25 lost zero annotated
non-lamp labels that the clean model had reported, and each missed 0.125 annotated
non-lamp labels per photo. Exact annotation agreement was 37.50% for native,
12.50% for SVD K=10, and 0% for SVD K=25. Exact label-set agreement with clean generation was 81.25%,
37.50%, and 25.00%, respectively. Clean generation is not ground truth, and an
unannotated addition is not automatically false damage.

## J-Space feasibility and earlier negative evidence

The native-BF16 block-0-to-block-27 adapter measured all 16 preregistered VJPs
across four clean fitting contexts. Their measured forward-plus-backward times
were 0.3086, 0.2667, 0.2615 and 0.2839 seconds for four rows each; peak graph VRAM
was about 19.46 GiB. The complete 3,584-dimensional fit's **25%-buffered forecast
was 1,255.13 seconds (20.92 minutes)**, exceeding the frozen 1,200-second cap.
No full fit or transported dictionary was constructed. The eight J-Space/control
slots per pair remain explicitly blocked; no gradient subset or late-layer J100
was substituted. **A6 cannot establish a J-Space advantage or behavioral failure.**

Earlier layer-22/pre-generation J100 recovered 0/48 eligible cases and had about
0.9889 relative whole-state reconstruction error. Those genuine negative results
remain evidence at a different site and reconstruction target; they are not
directly comparable to the block-0 delta errors above.

## Figures and verification

All six panels use actual saved measurements; unavailable J-Space panels remain
marked NA. The full-difference comparison uses aggregate hidden-coordinate RMS
profiles, not individual state vectors or photographs.

![Full delta versus compact edits](gpu/figure-1-reconstruction.png)
![Applied reconstruction error versus K](gpu/figure-2-comparison.png)
![Generated lamp recovery versus K](gpu/figure-3-comparison.png)
![Collateral additions versus K](gpu/figure-4-comparison.png)
![Applied edit norm and recovery](gpu/figure-5-norm.png)

Native/full-difference points coincide. Several ordinary/random points coincide
because their applied norms and measured recovery are identical.

![K=25 method comparison](gpu/figure-6-methods.png)

The 70-cell GPU numerical gate passed at 2.7406 seconds/cell and 15.66 GiB peak
VRAM, including 44 identity comparisons. Independent saved-data verification
reconstructs input geometry, native states, greedy-selection certificates,
signed coefficients, exact applied BF16 source hashes, generated labels,
teacher-forcing gains and protected coordinates. Native, unselected and generated
position errors remain exactly zero; existing 1e-5 numerical and 0.1% norm
tolerances are unchanged.

The [first GPU attempt](attempt-01.json) stopped before screening because the A6
engineering adapter omitted an existing required argument. All 64 completed
base/spatial checks and the failed compact cell were preserved; the correction
has real-adapter/BF16-hook regression coverage. A subsequent reporter correction
recognizes the exact float32-mediated BF16 conversion used by the saved x86
edits. [Conversion evidence](bf16-conversion-audit.json) checks all 78,446,592
saved compact coordinates, with zero explicit-conversion disagreements. This
analysis-only fix changes no model generation, coefficient or tolerance.

The successful runner took **16.98 minutes** on one full H100, native BF16, pinned
Qwen2.5-VL-7B revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, Torch
2.14.0/CUDA 12.6 and Transformers 5.17.0. The private 2,413,558,475-byte archive
has SHA-256 `792014d8523d4530924cb0335b8a425f2631581b29d297fbf3063b55739bb28f`;
cloud and local hashes verified before cleanup. Both attempts together reserved
at most **31.01 minutes**, approximately **2.07 SUs** at four SUs/hour by a
conservative wall-time estimate, within the original four-hour / 16-SU cap.
This is an estimate, not an invoiced usage statement. Independent cloud inspection
confirmed both attempts' compute/storage/lease cleanup and credential revocation.

The earlier [CPU reconstruction](cpu-reconstruction.json),
[NumPy audit](independent-cpu-audit.json) and [CPU validation snapshot](cpu-validation.json)
are preserved as historical readiness evidence. The current implementation has
445 passing CPU tests, formatting/lint/type/file-policy checks and Linux CI.
No new dependency was added. No individual answers, labels, IDs, tensors,
photographs, credentials, slides or demos are published or changed here.

## Exact A7 recommendation

Proceed only as a separately authorized donor-independent feasibility study.
Freeze the existing model-tagged training-only mean-delta prototype inside the
K=25 SVD space, with its training-median per-token magnitude. This broadcast
prototype has **rank 1**, not rank 25; A6's oracle K=10 result does not validate it.
Use post-block 0 and all image positions from the actual prepared input. Evaluate
eight new lamp-positive and eight new annotation-lamp-negative, untouched
training photographs, both fixed prompts, excluding the private 379-photo
A1–A6/source-fit exposure union. Preserve the historical readout-ledger caveat;
this is not a global never-exposed claim.

Freeze six conditions per prompt: unchanged baseline, sham, fixed prototype and
three seeded rank-1 controls matched to the prototype's applied BF16 norm
(192 scientific slots before engineering checks). Select no direction, sign,
magnitude, K or spatial site using evaluation donors, labels, outcomes or region
annotations. Report all photographs, natural lamp omissions and already-reported
cases, annotation-relative additions, annotated-label retention and JSON validity
separately in both strata. Annotation-negative does not guarantee damage-free.
The private prototype/provenance and updated exclusion ledger are prepared.
**Reusable efficacy is unvalidated; A7 has not been authorized or executed.**
