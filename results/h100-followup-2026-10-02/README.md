# CarDD causal follow-up: retained information and reported damage

**Question:** Does Qwen2.5-VL-7B retain image-dependent damage information that its answer omits, and does its sparse J-Space component help determine that answer?

Lamp damage is strongly readable even when the answer omits it. The completed probe and sparse studies establish readability and decomposition behavior; **the region study supports sensitivity to damaged regions; restoration is running**. Validation remains exploratory, and all **374 test images remain frozen**.

| Experiment | Completed evidence or pending target |
|---|---|
| Supervised probes | 2,780 train/810 validation images; two prompts per family; eight layers × two positions; 32 settings/384 class-prompt groups |
| Sparse decomposition | 600 training images; two label-free prompts; layers 19/22/26; ordinary and J100 dictionaries; k=5/10/25; **21,600 completed cells**, 18 groups of 1,200 prompt states from 600 original images |
| Region grounding | 240 validation images, seven conditions and two prompts; **3,360 logical cells**, including 2,936 completed and 424 unmatched-control exclusions |
| Clean-reference restoration | **Running; no final restoration finding yet.** Frozen target: 120 lamp-positive validation images, 12 arms and two prompts, 2,880 logical cells |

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

Region target-minus-control continuation log likelihood is **−0.8281 nats**, 95% image-bootstrap CI **[−1.0995, −0.5666]**, on **134 matched images**. Its unadjusted bootstrap p-value is 0.00049975; final Holm inference awaits all four primary contrasts. Generated focal-label reporting in this matched cohort drops from **66.04% clean** to **41.23% target-occluded**, versus **63.43% matched control**. The paired target-minus-control reporting change is **−22.20 percentage points**, descriptive CI **[−29.66, −14.74]**.

The 106 unmatched images have larger masks and a different class mix: average masked area is 42.78%, versus 6.77% matched. Only one glass-shatter focal case has a matched control. Focal masks also overlap other damage annotations in 36 images, including 20 matched cases, so the intervention is not necessarily class selective. All grid, source-position, area and overlap checks passed. Two out-of-taxonomy “rust” responses remain recorded and count as unreported.

Restoration is running under the frozen protocol. Final causal inference will use 2,000 image bootstrap resamples and Holm correction across four prespecified contrasts. Secondary region plots use condition-specific cohorts; they cannot substitute for the matched primary comparison. Restoration uses privileged clean references; remainder need not be orthogonal. Human review remains pending.

Readability, numerical/CV, omitted-lamp, token-frequency and stability exports have source/output SHA256 provenance. Private images, image-level records and tensors stay outside Git. Archive verification and final demo provenance: **pending completion**.

The pinned model/processor revision is `cc594898137f460bfe9f0759e9844b3ce807cfb5`; J100 checkpoint SHA256 is `0f4816c45bbe3ee01cc1cc5ffc6744c2de44500f749394643a4db60a8e830ae1`. Recorded clean source commits are `8a0deb390ca825da4660c5a0c9425a0a809944a2` for refined probes and `c5fdc82eb8db0db800db43c80630fdb3453b35a8` for sparse decomposition. This follow-up is a separate release from the original October 2 presentation.


Completed source hashes and aggregate exports are committed while restoration runs. The production and sparse audits, dictionary material hashes, frozen region geometry audit, and final region/behavioral audits are included here. Full private archive verification, four figure sets, the finished demo, and all restoration contrasts will be added when the run finishes.
