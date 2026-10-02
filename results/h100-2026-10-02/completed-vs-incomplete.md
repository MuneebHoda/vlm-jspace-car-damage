# Completed experiments and remaining research

Real CarDD and pinned Qwen2.5-VL-7B are the research inputs. Synthetic fixtures and the separately authored vehicle illustration are engineering/demo inputs only and have no accuracy target.

Completed: all 810 validation images under two frozen behavioral prompts; all 2,780 eligible train discovery images (36 engineering images reserved); compact closed-set and separate label-free captures; all 4,860 grounding cells; full-width nested WikiText lens checkpoints at 1/5/10/25/50/100 prompts; ordinary versus every checkpoint on validation; largest-checkpoint train/control readouts; correct/omitted and multilabel analyses; 200 validation images with six logical controls at all four configured strengths.

- `validation`: `baseline-20261001T212817Z-b3557c0e`
- `train`: `baseline-20261001T214015Z-e8b2a672`
- `fit`: `lens-fit-20261001T222224Z-c9072f74`
- `grounding`: `grounding-20261001T225352Z-b018e02a`
- `validation-readouts`: `readouts-20261001T230843Z-efefe6ee`
- `train-readouts`: `readouts-20261001T232453Z-d0af39c7`
- `grounding-readouts`: `readouts-20261001T233801Z-3754ead7`
- `perturb`: `perturb-20261001T235137Z-b0f8bf3f`

The image-level viewer contains validation/original ordinary and J100 readouts. The aggregate viewer and metrics preserve every completed checkpoint, condition and analysis cohort. Canonical full readout streams, compact tensors and checkpoints remain in the separate private archive.

## Limits and incomplete work

- All 374 test images remain frozen: no inference, tuning or qualitative browsing. One final held-out evaluation is future work after methodology freeze.
- Frozen vocabulary scores/ranks are readout proxies, not phrase probabilities. Validation Recall@10 is zero throughout the measured matrix. This is not proof that damage information is absent from the representations. AUROC improvements are class/layer dependent and fit-size quality is non-monotonic.
- Closed-set prompts contain the category taxonomy; image-specific ground truth never enters model inputs. Label-free captures are separate. Gray blank inputs are out-of-distribution evidence-removal controls, not undamaged-car false-positive estimates.
- Shuffling is a fixed full donor permutation. Its displayed-image aggregate accuracy equals the original baseline by construction. Exact full-input reuse does not add independent images; score contrasts and exclusive replaced-label retention are the useful paired diagnostics.
- Bootstrap intervals use 2,000 base-image resamples and are unadjusted across many comparisons. Validation-selected settings and repeated cells are exploratory, not independent held-out confirmation.
- Perturb layer/position maximizes mean six-class/two-label-free-prompt J100 validation AUROC among the declared final-user/pre-generation positions. Intervention uses closed_v1, fixed coordinate0 and all four preconfigured strengths. One seed17 random direction is shared across images; contrasts are conditional on this direction and selected setting, not an average over random directions. Actual applied norms determine eligibility. The exported selection JSON and source-metrics hash preserve the decision.
- In strength order 0.0025 / 0.005 / 0.01 / 0.02, positive/random eligibility is 200 at each strength; negative/random eligibility is 163 / 169 / 162 / 200, excluding 37 / 31 / 38 / 0 images. All maximum-logit and KL paired intervals include zero. The sole L2 interval above zero is positive 2%: mean difference +1.93426, unadjusted 95% interval [0.52065, 3.38971], N=200. This is bounded exploratory sensitivity against the one fixed control direction.
- The final target block is captured as an alignment reference; primary scoring uses only the eight declared source blocks. Sparse J-Space dictionary discovery, validated semantic directions and semantic steering remain incomplete/disabled. Numerical sensitivity does not establish semantic steering or a causal failure mechanism.
- Optional richer image-token histories were deferred to protect the aggregate workload and the 2 GiB durable-disk reserve.
- Second-contributor human review remains pending. These are preliminary results, not a completed semester-wide causal or held-out study.

The queue was restarted once after correcting a model-revision field in orchestration; completed validation/train outputs were reused only after matching exact command hashes. The original failure log and migration record are preserved in the private archive. Live QA subsequently caught a numeric image-token count being removed by the export privacy filter. The validated-count fix and regression test passed; no canonical scientific measurements were modified or regenerated.
