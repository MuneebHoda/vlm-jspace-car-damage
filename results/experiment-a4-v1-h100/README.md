# Experiment A4 — which token groups make restoration work?

**Completed, independently audited, backed up and compute released. Human scientific cross-review remains pending.**

On 24 fresh CarDD training photographs (34 qualifying prompt–image pairs), block-0 native image-only copying recovered **32/34** generated lamp reports, non-image-only copying **0/34**, and privileged full-prefix copying **33/34**. The photograph remained masked in every patched condition. All 442 planned scientific cells completed, including 68 separately labeled magnitude diagnostics; no cell failed and no generated JSON was invalid.

This is the explicitly authorized [single-H100 amendment](../../docs/experiment-a4-v1-h100.md) of the original [A100 protocol](../../docs/experiment-a4-v1-a100.md). It is a fresh H100 cohort, not a hardware-equivalence replication or pooled A100/H100 result. The pinned model, BF16, prompts, masking/scoring, token comparisons and numerical thresholds were retained.

## Actual generated behavior

Pair counts below are descriptive repeated-prompt counts. The primary mean averages eligible prompt outcomes within each original photograph, then averages the 24 photographs; repeated prompts are not independent samples. All rows have 34 eligible, completed and parse-valid pairs on 24 photographs.

| Condition | Lamp reports / 34 pairs | Mean within-photo recovery | Photos with any recovery / 24 | Clean-answer agreement (photo mean) | Annotation-answer agreement (photo mean) |
|---|---:|---:|---:|---:|---:|
| masked | 0/34 | 0.00% | 0/24 | 0.00% | 0.00% |
| image | 32/34 | 93.75% | 23/24 | 91.67% | 16.67% |
| non_image | 0/34 | 0.00% | 0/24 | 0.00% | 0.00% |
| prefix | 33/34 | 95.83% | 23/24 | 95.83% | 16.67% |
| image_question | 33/34 | 95.83% | 23/24 | 95.83% | 16.67% |
| image_assistant_prefix | 33/34 | 97.92% | 24/24 | 95.83% | 16.67% |
| image_template | 33/34 | 97.92% | 24/24 | 91.67% | 16.67% |
| prefix_without_question | 33/34 | 97.92% | 24/24 | 95.83% | 16.67% |
| prefix_without_assistant | 33/34 | 95.83% | 23/24 | 95.83% | 16.67% |
| prefix_without_template | 33/34 | 95.83% | 23/24 | 91.67% | 16.67% |
| prefix (scaled diagnostic) | 34/34 | 100.00% | 24/24 | 100.00% | 16.67% |
| image_assistant_prefix (scaled diagnostic) | 32/34 | 93.75% | 23/24 | 87.50% | 16.67% |

![Generated recovery](lamp-recovery.png)

## What the matched cases show

Only **one eligible pair on one photograph** failed with image-only copying and recovered with full-prefix copying. In that small subgroup, image-plus-question recovered the lamp; image-plus-assistant and image-plus-template did not. Removing question tokens from full prefix lost that recovery, while removing assistant or template tokens preserved it. This is a narrow within-case result, not evidence that question tokens are universally necessary.

Across all 34 pairs, image-plus-assistant and full prefix each recovered 33, but they were not the same 33: both recovered 32, each recovered one different pair, and neither jointly failed. Removing question tokens likewise exchanged one full-prefix success for one different success. Equal totals therefore do not establish equivalent mechanisms. Adding question, assistant or template tokens each produced 33/34 overall, with different photo-weighted means and success sets. The [paired outcomes](paired-outcomes.json) retain every fixed comparison and the rescue subgroup.

## Other-label preservation and annotation disagreements

All image-containing native scopes retained every non-lamp label that was both annotated and present in the clean answer: mean retained count 1.500, mean lost count 0.000 per photograph. However, they also reintroduced non-lamp labels absent from CarDD annotations. Image-only and full-prefix copying each averaged **1.458 non-lamp annotation disagreements**, versus **1.167** for the masked baseline; newly introduced unannotated labels averaged **0.792** and **0.771** respectively. These are annotation disagreements, not a claim that every unannotated label is visually absent. Clean-answer preservation and agreement with annotations are different goals.

| Condition | Non-lamp annotation disagreements (mean / median) | New unannotated non-lamp labels vs masked (mean / median) | Correct clean non-lamp labels lost (mean / median) |
|---|---:|---:|---:|
| masked | 1.167 / 1.000 | 0.000 / 0.000 | 0.500 / 0.000 |
| image | 1.458 / 1.000 | 0.792 / 1.000 | 0.000 / 0.000 |
| non_image | 1.167 / 1.000 | 0.000 / 0.000 | 0.500 / 0.000 |
| prefix | 1.458 / 1.000 | 0.771 / 0.750 | 0.000 / 0.000 |
| image_question | 1.458 / 1.000 | 0.771 / 0.750 | 0.000 / 0.000 |
| image_assistant_prefix | 1.458 / 1.000 | 0.792 / 1.000 | 0.000 / 0.000 |
| image_template | 1.500 / 1.000 | 0.833 / 1.000 | 0.000 / 0.000 |
| prefix_without_question | 1.458 / 1.000 | 0.792 / 1.000 | 0.000 / 0.000 |
| prefix_without_assistant | 1.458 / 1.000 | 0.771 / 0.750 | 0.000 / 0.000 |
| prefix_without_template | 1.500 / 1.000 | 0.812 / 1.000 | 0.000 / 0.000 |
| prefix (scaled diagnostic) | 1.458 / 1.000 | 0.771 / 0.750 | 0.000 / 0.000 |
| image_assistant_prefix (scaled diagnostic) | 1.500 / 1.000 | 0.833 / 1.000 | 0.000 / 0.000 |

![Other-label outcomes](other-labels.png)

## Token counts, edit magnitude and answer scores

Image-only copying changed roughly 908 prefix positions per photograph on average, while full prefix copied roughly 997; actual changed and copied counts are separately reported. These were the exact frozen original-prefix positions, never generated answer positions. Question, assistant and template groups exactly partition non-image positions, and all unions/complements were independently reconstructed. The schematic uses the excluded engineering photograph and shows sequence indices, not a claimed pixel-to-region mapping.

![Exact token group schematic](token-groups.png)

The two fixed scaled diagnostics matched the same-pair image-only edit L2 within the prospective 0.1% tolerance for **68/68** pairs. Scaled full prefix recovered **34/34**; scaled image-plus-assistant recovered **32/34**. Every scaled source differed from exact native clean copying. These are BF16-rounded interpolations with slightly different directions/values, not additional native-copy comparisons. Matching total norm does not match token counts, local norm distribution or semantics; the result does not isolate a pure magnitude effect.

| Condition | Mean copied positions | Mean changed positions | Mean prefill L2 | Annotation LL gain (mean / median, nats) | Annotation margin gain (mean / median, nats) |
|---|---:|---:|---:|---:|---:|
| masked | 0.00 | 0.00 | 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| image | 907.50 | 907.50 | 1082.219 | 2.522 / 2.194 | 4.499 / 3.937 |
| non_image | 89.21 | 74.21 | 4.315 | 0.023 / 0.020 | 0.012 / -0.000 |
| prefix | 996.71 | 981.71 | 1082.228 | 2.515 / 2.166 | 4.478 / 3.891 |
| image_question | 975.71 | 975.71 | 1082.226 | 2.463 / 2.169 | 4.486 / 3.968 |
| image_assistant_prefix | 910.50 | 910.50 | 1082.219 | 2.450 / 2.160 | 4.485 / 3.899 |
| image_template | 925.50 | 910.50 | 1082.219 | 2.502 / 2.332 | 4.495 / 3.936 |
| prefix_without_question | 928.50 | 913.50 | 1082.220 | 2.482 / 2.247 | 4.489 / 3.989 |
| prefix_without_assistant | 993.71 | 978.71 | 1082.227 | 2.524 / 2.216 | 4.490 / 3.893 |
| prefix_without_template | 978.71 | 978.71 | 1082.227 | 2.511 / 2.227 | 4.505 / 3.959 |
| prefix (scaled diagnostic) | 996.71 | 981.71 | 1082.228 | 2.548 / 2.257 | 4.495 / 3.958 |
| image_assistant_prefix (scaled diagnostic) | 910.50 | 910.50 | 1082.219 | 2.459 / 2.123 | 4.465 / 3.895 |

![Answer scores](answer-scores.png)

Full-answer LL, lamp-vs-no-lamp margins and clean-report score families remain separate from actual generated recovery. Full-prefix copying matched the clean first-token logits on all 34 pairs but recovered only 33 lamp reports; first-token parity is not complete generated-answer parity. Exact native copying applies only to the frozen prefix; generated positions are protected from editing. Full aggregate JSON retains both score families, initial KL/RMS/argmax statistics, mean/median counts and norms, label counts, valid-pair denominators and zero missing/invalid counts. Scores are not calibrated probabilities.

## Cohort and provenance

Both prompts were recorded for **50 screened photographs / 100 pairs**. Of these, 66 pairs were ineligible because the clean answer did not report the lamp. The first 24 qualifying photographs supplied 34 eligible pairs, below the frozen 200-photo screening cap. All 240 A1–A3 exposed photographs plus one engineering photograph were excluded; the independent audit verified original photograph hashes, eligibility, ordering and no overlap. The 374-image test split was never accessed.

The GPU producer is `dd8724978d4f0cb5ab04707dab93cfec5d050f47`. Its Linux CPU CI passed 360 tests, formatting/lint, strict mypy, tracked-file policy and synthetic CLI smoke. The run used native BF16 on NVIDIA H100 (99,981,918,208 VRAM bytes), pinned Qwen2.5-VL-7B revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, one visible full PCI GPU and one execution queue. The runner took **34.74 minutes**; scientific peak VRAM was **15.72 GiB**. Raw job finished October 22 at **10:50 PM Central**; early compute cleanup completed **10:52 PM Central**. The four-hour reservation would have ended at 2:12 AM, but no owned compute remains. The original authorized maximum was 16 SUs; this is a cap, not a verified billed charge.

All **86 engineering cells / 58 identity comparisons** passed, including no-op, zero-add, masked-state copy, exact native/unselected/generated preservation, grid/RoPE alignment and final-block logit sanity. The independent audit verified 48 frozen source modules, 36 native-state files, 24 original photo hashes, 374 scientific patches, 11,141 hook-call records and 110,557 generated-coordinate comparisons. Native/unselected replacement error remained exactly zero; no scientific tolerance was relaxed.

Post-run portability correction: the original report compared float64 magnitude metadata dictionaries by exact equality. Recomputing on the local CPU differed only in floating reductions (maximum absolute difference 9.33e-12; no count/flag/text differences). The report now compares those metadata floats at 1e-12 relative/absolute tolerance. The scientific norm comparison remains 1e-5; LL/logit parity remains 1e-5; magnitude qualification remains 0.1%; native/unselected copying still requires zero error. Original GPU records and the stopped local audit are preserved privately. The local report reproduces the remote aggregate, paired and numerical-audit JSON exactly. This analysis-only change is versioned separately from the GPU producer.

The 479,936,463-byte private archive was verified against cloud SHA512 and local SHA256 before deletion. A second live cloud check verified the owned VM, boot volume and egress-only security group are absent and the lease is inactive. Run-scoped credentials were revoked. Raw answers, images, activations and operational credentials remain outside Git.

## Interpretation and next question

A4 supports image-containing copying as sufficient for most eligible lamp recoveries in this cohort, while non-image copying alone had no behavioral recovery. The small full-prefix advantage involved only one fresh rescue case, and the other-label results do not show a selective lamp-only intervention. The next useful prospective experiment is **fixed image-region token restoration with matched-size, wrong-region/source and magnitude controls**, to test whether visual copying can be made more selective. That follow-up has not been run. The present study does not identify a sparse J-Space concept or establish universal token-role necessity, population equivalence or deployment-time omission correction.

These are exploratory, eligibility-selected training-image results on one model, corruption and hardware type. No held-out confirmation, confidence intervals or population significance claim is made. Human scientific cross-review is pending, and the draft PR must not be merged automatically.

[Complete aggregate](aggregate.json) · [Counts CSV](comparison.csv) · [Paired outcomes](paired-outcomes.json) · [Numerical audit](numerical-audit.json) · [Independent audit](independent-audit.json) · [Portability check](report-portability-audit.json) · [Provenance](run-provenance.json) · [Independent cloud teardown](teardown.json)
