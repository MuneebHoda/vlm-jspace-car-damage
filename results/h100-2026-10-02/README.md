# Real CarDD + Qwen2.5-VL-7B: October 2 preliminary results

> Only this README, `concept-spec.json`, `fixed-validation-interpretation.json`
> and `resources.json` remain here. The other files named below are in Git
> history: [full folder at `3c7778e`](https://github.com/MuneebHoda/vlm-jspace-car-damage/tree/3c7778e/results/h100-2026-10-02).

The central question is whether vehicle-damage information is readable inside
Qwen2.5-VL-7B, whether Jacobian readouts improve that visibility, and whether
controlled internal perturbations produce changes beyond matched random controls.
These are preliminary validation results. Human second-contributor review is
pending; all 374 test images remain frozen.

## Questions investigated

| Question | Completed evidence and finding |
| --- | --- |
| How accurately does the 7B model recognize real vehicle damage? | All 810 validation images under two frozen prompts. Micro-F1 is 0.675 / 0.711; exact-set accuracy is 46.5% / 44.3%. Both prompts parsed successfully on 810/810 images. Lamp-broken recall is 19.4% / 23.0%, and exact-set accuracy for 3+ labels is 5.0% / 8.0%. |
| Do predictions depend on visual evidence? | Original, blank and shuffled controls cover 810 base images and both prompts. Blank damage claims occur on 49/810 versus 810/810 cells, exposing prompt-dependent unsupported output. Gray blanks are OOD evidence-removal controls, not undamaged-car false-positive estimates. Shuffled donor accuracy equals baseline by construction; paired output changes and exclusive replaced-label retention provide the useful diagnostics. |
| Where do damage concepts become readable through the model? | Eight declared source layers and three positions were measured for every class. Scores/ranks and AUROC vary by class and layer. Frozen concept Recall@10 is zero throughout validation; these vocabulary proxies do not establish reliable top-ten concept emergence or prove information is absent. The final target block is an alignment reference and is excluded from primary scoring. |
| Does the Jacobian lens improve on an ordinary readout? | Every 1/5/10/25/50/100-prompt checkpoint was applied to stored validation activations. In the fixed label_free_v1 / pre_generation / J100 class-layer matrix, median AUROC is 0.565 ordinary versus 0.496 Jacobian. Among 48 paired AUROC intervals, 15 are above zero, 18 below, and 15 include zero. Results are mixed and checkpoint quality is non-monotonic. Intervals are unadjusted. |
| Is a true concept readable when the final answer omits it? | Class-specific predicted/omitted cohorts and multilabel analyses are retained. Top-ten recovery remains zero. Label-free prefills are joined by image to closed_v1 answers but use different inputs; proxy-rank patterns cannot locate where generation failed or distinguish causal failure mechanisms. |
| Do internal perturbations outperform matched random perturbations? | 200 validation images, four strengths and six logical controls. Baseline/no-op/zero-strength parity error is zero. All maximum-logit and KL paired intervals include zero. Positive 2% has one exploratory L2 difference of +1.93426, unadjusted 95% CI [0.52065, 3.38971], N=200. This is numerical sensitivity against one shared seed-17 random direction, not validated semantic steering. |

## Completed scale and protocol

- Pinned model, processor and tokenizer revision:
  `cc594898137f460bfe9f0759e9844b3ce807cfb5`.
- 810 validation images x two behavioral prompts; all 2,780 eligible train
  discovery images, excluding 36 reserved engineering images.
- 4,860 logical grounding cells with exact full-input reuse where valid.
- Compact BF16 captures for eight source blocks plus the final target reference,
  at image-pooled, final-user and pre-generation positions; closed-set and
  label-free inputs remain separate.
- Full-width nested WikiText-103 fits at 1/5/10/25/50/100 prompts; sequence length
  128, skip first 16 positions, dim_batch=8 without OOM fallback.
- 9,267,840 main ordinary/Jacobian readout records preserved in the private
  canonical archive. Aggregate metrics here retain all completed checkpoints,
  conditions, layers, positions, classes and analysis cohorts.
- 200 images x four strengths x six logical intervention controls = 4,800 cells.
  Positive/random eligibility is 200 at every strength; negative/random counts
  are 163/169/162/200. Excluded rows remain in the private raw diagnostics.
- Concept scoring and cohorts were frozen before examining outputs. Bootstrap
  intervals use 2,000 base-image resamples. Validation-selected settings and
  repeated cells remain exploratory, not independent held-out confirmation.
- Code verification: 180 tests, lint, formatting, types and tracked-file checks
  passed. [Completed work and limitations](completed-vs-incomplete.md) records
  deferred richer image-token analysis, sparse dictionary discovery and steering.

## Inspect the committed results

- [Scientific summary](scientific-summary.json), [full metric index](metrics-index.json)
  and the `metrics/` directory preserve every field of all 14 completed run
  metrics. Compact JSON changes whitespace only; the indexed mapping reconstructs
  the original metrics object exactly.
- `manifests/` preserves all 14 sanitized completed manifests and their actual
  code/dependency/input identities. [Completion audit](completion-provenance-audit.json),
  [inventory](completion-inventory.json), [resource audit](resources.json),
  [concept specification](concept-spec.json), and [queue ledger](queue-ledger.json)
  preserve the execution chain, including incomplete engineering work.
- [Fixed class-layer matrix](fixed-validation-class-layer.csv),
  [validation interpretation](fixed-validation-interpretation.json),
  [grounding contrasts](fixed-grounding-control-pairs.json) and
  [perturbation selection](perturbation-selection.json) retain the analysis
  settings and paired results. PNG/PDF figures accompany the metrics.
- [Six-slide PDF](briefing.pdf),
  [five-minute script](presentation-script.md), and
  [aggregate walkthrough](offline-walkthrough.webm) are presentation-ready.
- The HTML briefing, aggregate HTML viewer and illustration preview page were
  later removed from the repository and remain in Git history at `04b5e02`.
  The checksum and inventory files here still list them as originally packaged.

## Private preservation boundary

CarDD photographs, licensed annotations, individual derived labels, per-image
inspection pages, raw streams, model weights, compact activations, fitted tensor
checkpoints and machine-local launchers remain outside Git. The full private
archive and presentation package are retained; no scientific aggregate fields
were dropped to meet file-size limits.

[Preservation inventory](preservation-inventory.json) records their scope and
hashes, including the verified 24,363-file private archive catalog and the authored
workbench recording that exceeds the repository file-size limit. The recording
uses an original illustration and numerical CarDD results, with no CarDD pixels.
