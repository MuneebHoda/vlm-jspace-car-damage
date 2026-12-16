# CarDD causal follow-up: retained information and reported damage

**Question:** Does Qwen2.5-VL-7B retain image-dependent damage information that its answer omits, and does its sparse J-Space component help determine that answer?

Lamp damage is strongly readable even when the answer omits it. All four studies are complete. Region masking supports sensitivity to annotated damage. At the frozen layer-22/pre-generation site, **J100 restoration did not recover lamp reports and scored below its controls**. Validation remains exploratory, and all **374 test images remain frozen**.

| Experiment | Completed evidence |
|---|---|
| Supervised probes | 2,780 train/810 validation images; two prompts per family; eight layers × two positions; 32 settings/384 class-prompt groups |
| Sparse decomposition | 600 training images; two label-free prompts; layers 19/22/26; ordinary and J100 dictionaries; k=5/10/25; **21,600 completed cells**, 18 groups of 1,200 prompt states from 600 original images |
| Region grounding | 240 validation images, seven conditions and two prompts; **3,360 logical cells**, including 2,936 completed and 424 unmatched-control exclusions |
| Clean-reference restoration | 120 annotation-selected lamp-positive validation images, 12 arms and two prompts; **2,880 logical cells**, 2,785 completed and 95 retained norm-policy exclusions |

At layer 22/pre-generation with `closed_v1`, the original answer reported lamps in **27/139** lamp-positive images. Every score below uses the **same 112 omitted positives and 671 lamp-negative images**, linked to the exact captured input. Negatives can contain other damage; AP prevalence is **0.1430**.

| Score on this 783-image subset | AUROC | Average precision |
|---|---:|---:|
| Supervised probe | **0.9688** | **0.8650** |
| Ordinary vocabulary proxy | 0.4027 | 0.1200 |
| J100 vocabulary proxy | 0.6034 | 0.2024 |
| Permuted-label probe | 0.5417 | 0.1617 |
| Probe on paired blank captures | 0.4752 | 0.1380 |

AUROC/AP measure discrimination, not answer accuracy. Blank captures are out of distribution and use original labels for content-sensitivity analysis. Label-free probes are separate; their omissions cannot be evaluated because generated answers were not stored.

Across all 810 images, six-class macroAUROC at this site is **0.9549**, versus 0.5161 ordinary and 0.4810 J100. Aggregate CSVs retain both positions, all eight layers and both prompt families.

Preserved 80-iteration fits were refined to 400 following a **training-only** numerical audit, without validation tuning. All 64 final real/permutation fits stopped below the cap; selected L2 values stayed unchanged. Maximum real gradient was 5.16e-5; 95/288 CV fold fits reached the cap, including one of 96 selected-L2 fits. Loss-based stopping does not certify the optimum.

Sparse dictionaries contain **151,651 eligible token IDs**. At layer 22/k25, relative reconstruction error averages **0.9889 J100 versus 0.9771 ordinary**; paired prompt-support Jaccard is **0.1762 versus 0.2750**. Stability varies by layer. No selected ID matched the 25 frozen English class-proxy IDs, yet Chinese **损伤** (“damage/injury”) appeared in **1,167/1,200 J22/k25 states**. Zero English overlap is not zero semantic content. All selected-token frequencies and coefficients are exported. Token pieces label basis directions, not generated words or causal concepts; greedy pursuit remains heuristic.

Production scoring had zero audited FP32 transport/unembedding/identity errors; BF16 differences reached 0.1295 logits. Training QA measured up to **0.3402 nats** difference between seven-candidate and singleton scoring. Causal comparisons fix batching at seven, where no-op/zero parity passed. Scores are actual complete-response log likelihoods, not calibrated label probabilities.

Region target-minus-control continuation log likelihood is **−0.8281 nats**, 95% image-bootstrap CI **[−1.0995, −0.5666]**, on **134 matched images**. Its unadjusted bootstrap p-value is 0.00049975; the four-comparison Holm-adjusted value is **0.001999**. Generated focal-label reporting in this matched cohort drops from **66.04% clean** to **41.23% target-occluded**, versus **63.43% matched control**. The paired target-minus-control reporting change is **−22.20 percentage points**, descriptive CI **[−29.66, −14.74]**.

The 106 unmatched images have larger masks and a different class mix: average masked area is 42.78%, versus 6.77% matched. Only one glass-shatter focal case has a matched control. Focal masks also overlap other damage annotations in 36 images, including 20 matched cases, so the intervention is not necessarily class selective. All grid, source-position, area and overlap checks passed. Two out-of-taxonomy “rust” responses remain recorded and count as unreported.

The four predeclared primary contrasts use 2,000 original-image bootstrap resamples, seed 17. Prompts and fills or random seeds are averaged within the original image. Each restoration comparison requires its own complete eligible pair; arm-specific secondary sample sizes cannot replace these matched denominators.

| Primary comparison | Eligible images | Mean difference, nats | 95% image-bootstrap CI | Holm p |
|---|---:|---:|---|---:|
| Region target − matched control | 134 | −0.828104 | [−1.099539, −0.566589] | 0.001999 |
| Restoration J100 − random mean | 101 | −0.036376 | [−0.049308, −0.022897] | 0.001999 |
| Restoration J100 − ordinary | 102 | −0.035732 | [−0.053593, −0.017881] | 0.001999 |
| Restoration J100 − remainder | 100 | −0.031517 | [−0.048110, −0.014743] | 0.001999 |

All four differences are negative. The restoration findings provide no advantage for the tested J component. Clean images report lamps in **51/240 prompt cases** (21.25%); corrupted inputs and every eligible patch arm report none. J100 recovers **0/48 eligible clean-recognized/corrupt-omitted prompt pairs across 34 complete images**. The uncapped privileged full-clean-state patch also recovers **0/51 pairs across 36 images**. Complete two-prompt J100 arm reporting covers 110 images, whereas its primary matched contrasts cover 101/102/100. The frozen clean-image strata contain 15 recognized by both prompts, 84 omitted by both and 21 mixed.

These negative results describe one layer-22/pre-generation coordinate, gray corruption, fixed prompts and BF16 execution; they do not establish whether damage information is used elsewhere or whether all restoration methods fail. Observed zero counts and degenerate empirical bootstrap intervals do not imply an exactly zero population recovery probability. Clean-minus-corrupted components and norm calibration use privileged clean information; wrong-image components additionally use privileged training donors. The full-state comparator is uncapped. Remainder need not be orthogonal.

The independent final restoration audit verifies all 2,880 ordered cells, 240 private state pairs and cross-stage material dictionary hashes. No-op/zero scores and generated tokens have **zero error in every pair**; full clean-state replacement also has zero state error. Across 24,808 eligible forwards, maximum actual BF16 edit/source fraction is **1.99902%** and norm mismatch is **0.99888%**, within the frozen 2%/1% bounds. All 717 retained decomposition solver records have converged corrections. A CPU audit reduction was corrected to FP64 for comparison with recorded H100 norms; experimental settings and bytes were unchanged. The exact private audit script and original failure log are retained. The final report audit names its 2,880 audited logical records separately from 2,785 completed measurements and 95 norm exclusions; the original audit output is preserved with its inclusive count definition in provenance.

Validation findings remain exploratory; human review is pending, and the **374 test images were never evaluated**. The subsequent six-question roadmap was outside this study. Readability is not causal use; zero reporting recovery does not prove that readable information is unused.

Four completed figure sets are available in PNG, SVG and PDF: [readability](readability.png), [sparse reconstruction](sparse-reconstruction.png), [region grounding](region-grounding.png), and [restoration](restoration.png). The restoration plot includes the larger clean-input effect; use the primary table for the smaller patch comparisons. Region secondary plots show condition-specific cohorts (target N=240, control N=134), so their plotted differences cannot reconstruct the matched primary contrast. Full safe metrics are in [aggregate.json](aggregate.json).

The private offline demo has four experiment tabs, class/family/position selectors, 12 frozen training examples for sparse inspection, all 240 region cases and all 120 restoration cases. It shows saved generated labels, likelihoods, actual edit norms and exclusions alongside original photographs and masks. It uses completed evidence and performs no live inference. Open `demo/index.html` in the separate private `2026-10-02-followup` deliverables folder. Photograph assets, image-level outputs, masks and tensors remain outside Git. Browser validation and the preserved service status are recorded in [demo-verification.json](demo-verification.json) and [service-restoration-summary.json](service-restoration-summary.json).

All **717 canonical remote files / 818,024,378 bytes** were copied locally and SHA256-verified without errors. The final private catalog SHA256 is `7c8cdc1f8bbf9798800c77afe522d057f9be455ac22450e9aff45cb629458851`. Original 80-iteration probes, the training-only 400-iteration refinement, startup rejection records and the immutable partial prefix are preserved; only the completed canonical stages feed final analysis. Source hashes, resource admission, producer commits, archive verification and release inventory are in [study-provenance.json](study-provenance.json) and [release-sha256.json](release-sha256.json).

Experiments finished at 06:33:44 UTC on October 2, about 3h24 after the 03:09:24 start, within the approved 12h experiment budget. The sparse expansion to 600 images passed its 50-cell admission forecast; both causal workloads passed their 50-cell forecasts with 25% buffers. Recorded durable-disk checks stayed above the 2 GiB reserve. Preservation, analysis and packaging exceeded the planned 4h wall-clock allocation after the final GPU stage. The package remains within the overall 16h study window (deadline 19:09:24 UTC), with no additional GPU experiments. This overrun is recorded explicitly in the provenance. The original October 2 presentation is preserved as a separate release. The original private Gradio service is restored, warm and bound to localhost only.

The pinned model/processor revision is `cc594898137f460bfe9f0759e9844b3ce807cfb5`; J100 checkpoint SHA256 is `0f4816c45bbe3ee01cc1cc5ffc6744c2de44500f749394643a4db60a8e830ae1`. Clean producer commits are `8a0deb390ca825da4660c5a0c9425a0a809944a2` for refined probes, `c5fdc82eb8db0db800db43c80630fdb3453b35a8` for sparse decomposition, `ab280560e9c2b453205292d903313931d68cce4f` for regions and `025a655b7667f3bde061aedeb3367d765626d27b` for restoration. Final reporter/demo source is `aff8c9ac4d1dd9ca261704e0ec4b171739c5c3b4`; its metadata clarification leaves every scientific value unchanged. Local regression checks pass **236 tests**, Ruff formatting/lint, strict mypy, locked dependencies and tracked-file policy; see [local-verification.json](local-verification.json).

Rebuild from the verified private archive with the committed CLI modules. `PRIVATE`, `DELIVERABLES`, `CARD_DATASET` and `CARD_MANIFEST` are local locations outside Git; each output must be a new directory. The complete experiment runner is `scripts/run_followup.py --help` and uses the frozen configuration plus annotation-selected private protocol/donor maps. No fresh test run is part of reproduction.

```bash
python -m vlm_jspace.followup_report \
  --probes "$PRIVATE/artifacts/probes-refined" \
  --sparse "$PRIVATE/artifacts/sparse" \
  --regions "$PRIVATE/artifacts/regions" \
  --restoration "$PRIVATE/artifacts/restoration" \
  --protocol "$PRIVATE/protocol/region-protocol.json" \
  --training-qa "$PRIVATE/artifacts/causal-training-qa.json" \
  --output "$DELIVERABLES/report"

python -m vlm_jspace.followup_demo \
  --report "$DELIVERABLES/report" \
  --protocol "$PRIVATE/protocol/region-protocol.json" \
  --regions "$PRIVATE/artifacts/regions" \
  --restoration "$PRIVATE/artifacts/restoration" \
  --sparse "$PRIVATE/artifacts/sparse" \
  --dataset-root "$CARD_DATASET" --manifest "$CARD_MANIFEST" \
  --output "$DELIVERABLES/demo"
```

`vlm_jspace.followup_demo` was later removed from the repository; run that second
command from Git commit `04b5e02`.
