# CarDD causal follow-up

The prospectively frozen implementation protocol is [cardd-followup.json](../configs/cardd-followup.json). This study asks whether Qwen2.5-VL-7B retains visually grounded damage information it omits from its generated answer, and whether its sparse J-Space component contributes to that answer.

Reuse the completed 2,780-image training and 810-image validation captures for supervised probes and the full-vocabulary sparse study. Closed-set omissions are joined only to activations from the exact closed-set input. Label-free probes remain a separate analysis. Training-only image-group cross-validation selects regularization; validation cannot select it.

The initial 80-iteration probe fits reached their solver cap. A training-only numerical audit at layer 22, across both prompt families and positions, increased the cap to 400: these audited fits stopped after 94–322 iterations, with maximum gradients around 2e-5. This refinement was selected using training objectives and solver diagnostics, without evaluating validation outputs. Retain the immutable 80-iteration artifacts separately and report the refined run's actual stopping criteria, gradients and remaining caps; loss-based stopping does not certify the mathematical optimum.

Region experiments develop geometry on 60 training images, then freeze a 240-image validation cohort. The focal class is the least prevalent annotated class under training prevalence. Target masks are annotation polygon unions. Controls translate the same bitmap without clipping and avoid all annotated damage; unmatched controls remain explicit exclusions. Image dimensions and processor visual grids must agree across conditions.

Restoration uses 120 annotation-selected lamp-positive validation images, including recognized and omitted cases. At layer 22/pre-generation, decompose the clean-minus-occluded residual using J100 and the ordinary full-vocabulary dictionary. Compare 12 arms, using three independent random seeds and actual BF16-applied norm matching within 1%. Component and control edits stay at or below 2% of the corrupted residual norm. Full clean-state replacement is a separately labeled privileged reference.

Measure edit norms by subtracting the two actual BF16 states in FP32, matching the hook trace exactly. A zero or unrepresentable clean-minus-corrupted difference excludes bounded arms for that pair while retaining the independent reference evaluations. A failed donor decomposition excludes the wrong-image arm only; preserve its private states and solver diagnostics.

Both causal stages use deterministic generated multilabel answers and actual teacher-forced likelihoods of fixed complete canonical JSON continuations. Cache is disabled. No-op and zero hooks must preserve generated tokens and likelihoods; scoped hooks are removed after errors. Candidate continuation scores are not calibrated category probabilities. No unchanged-accuracy target is assigned to occluded images.

The four predeclared primary contrasts use 2,000 original-image bootstrap resamples and Holm multiplicity adjustment. Other findings are descriptive. Previously exposed validation remains exploratory. All 374 test images stay frozen pending methodology lock and human review.

Each workload benchmarks approximately 50 cells and requires a 25% time buffer before admission. Dictionaries live only in memory. A stage stops with durable partial records at its cap or before disk falls below 2 GiB. Private captures, masks, images, model tensors and image-level records remain outside Git; only code, aggregate results, material hashes and provenance are committed. This release is separate from the original October 2 presentation package.

Completed measurements, exclusions, four Holm contrasts, private-demo status and archive provenance are in the [final follow-up results](../results/h100-followup-2026-10-02/README.md). The negative single-position restoration outcome does not establish that damage information is unused elsewhere.
