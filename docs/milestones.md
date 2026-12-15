# Research milestones and delivery gates

Current plan: October 1, 2026. This document and the
[capacity checkpoints](../planning/weekly-plan.md) implement the
[J-Space-first roadmap (#7)](https://github.com/MuneebHoda/vlm-jspace-car-damage/issues/7)
and the user's October 2 preliminary-study request. The
[dated scope decision](decisions/2026-10-01-research-scope.md) records their
relationship and preserves the historical plan.

The research core is source-faithful J-lens reproduction, full eligible-vocabulary
sparse J-Space decomposition, visual grounding, selective intervention and
cross-task use. Real CarDD and Qwen provide the testbed. A behavioral benchmark
and an explorer support the science. Sparse decomposition is core work (#14),
not a post-delivery stretch goal.

## Completed preliminary study and its boundary

The [October 2 results](../results/h100-2026-10-02/README.md) preserve completed
measurements, immutable manifests, figures and limitations:

- All 810 validation images under two closed-set prompts, with separate
  label-free prefill captures; all 2,780 eligible train discovery images.
- Eight source blocks plus the final reference, three compact positions,
  ordinary/Jacobian readouts, all six nested WikiText fit checkpoints through
  100 prompts, correct/omitted and multilabel analyses.
- All 4,860 original/blank/shuffled grounding cells, and a 200-image numerical
  sensitivity study with four strengths and six logical controls.
- Private Gradio assessment/inspection/diagnostics, GPU-free viewers, figures,
  six-slide PDF/HTML briefing, five-minute script and offline-safe recordings.

These complete the requested preliminary workload, not the broader semester
research issues. Text-fitted readouts are vocabulary proxies, not validated sparse
J-Space decomposition or phrase probabilities. Coordinate-0 perturbations establish
numerical sensitivity; semantic steering remains disabled. Whole-image blanks
and donor swaps do not complete region-matched grounding or component restoration.
All 374 test images remain frozen. Human second-contributor review is pending.

## Readiness gates

Gates depend on artifacts and capacity, not the old scheduled week numbers.
Independent CPU implementation, synthetic checks, data access and reference
reproduction can proceed in parallel; they do not wait for a universal GPU gate.
Protocol drafting starts now, while confirmatory execution comes after review.

| Gate | Work and issue links | Evidence needed to pass | Current boundary |
| --- | --- | --- | --- |
| A — Foundations | Package/config #8; provenance/CPU CI #9; authorized data #2/#10; reference math #4 | Reproducible offline skeleton, validated split/group manifests, source-faithful analytic/autograd/finite-difference checks | Infrastructure and measured artifacts exist; independent final reproduction remains pending. |
| B — Instrument | Compute #1; Qwen adapter #11; concept/prompt contracts #12; fitted lenses #13; same-checkpoint calibration #3 | Verified hooks/positions/gradients/no-op parity, pinned compatible checkpoints, measured costs, audited scoring and fit-transfer limits | Real 7B/H100 smoke, large calibration, captures and nested text fits completed; broader issue acceptance, protocol review and modality-transfer work remain open. |
| C — Sparse science | Full-vocabulary dictionary/pursuit #14; controlled maps #15; selective operators #16 | Versioned dictionary, nonnegative sparse coefficients/support/reconstruction/residual, stable controlled maps and paired semantic intervention controls | Readout maps and numerical sensitivity are complete; real-state full-vocabulary decomposition and validated semantic operators remain incomplete. |
| D — Grounding and task use | Region-matched perturbation/restoration #17; counterbalanced cross-task operations #18 | Paired region controls and clean-component restoration; independently scored operations with frozen transferable directions and selectivity/degradation measures | Global blank/shuffled controls exist; actual region/restoration and cross-task experiments remain open. |
| E — Reviewed delivery | Bounded neuron attribution #19; pure-vision definition/prototype #20; confirmatory protocol #21; evidence-linked report/explorer #22 | Reviewed bounded extensions or explicit agreed feasibility limits; signed-off protocol; one held-out evaluation; clean-checkout reproduction and traceable final report | Preliminary viewers/briefing/recordings exist; extensions, human review, held-out evaluation and semester report remain open. |

Each gate preserves failed, weak, mixed and null outcomes. A negative result can
satisfy a properly executed experiment; a missing experiment cannot. Closing an
issue requires its acceptance evidence or an explicit documented scope revision.

## Re-adopted preliminary execution settings

The October 1 user request explicitly selects these settings for the October 2
study; they are not inherited confirmatory thresholds:

- Qwen2.5-VL-7B model/processor/tokenizer revision
  `cc594898137f460bfe9f0759e9844b3ce807cfb5`; Python 3.11 and locked CUDA 12.6
  dependencies. Compare baseline/interventions within this same checkpoint.
- Post-block sources 0/4/7/11/15/19/22/26, with target 27 before final RMSNorm.
  The target is captured for alignment and excluded from primary source scoring.
- Frozen WikiText ordering, sequence length 128, skip first 16 positions and
  nested 1/5/10/25/50/100-prompt checkpoints. Begin `dim_batch=8`; reduce to
  4/2/1 only after measured OOM. Preserve compatible prefixes and resumable state.
- Use 3B only if 7B fails at `dim_batch=1` or measured/projected fitting exceeds
  72 GPU-hours. A fallback requires its own compatible within-checkpoint
  baseline/lens/control evidence; a 7B baseline cannot establish a 3B causal effect.
- Six/30-image runs are engineering checks. Benchmark approximately 50 real
  cells before scale selection; batch sizes beyond one are tested only when
  supported. Use measured throughput/storage to scale the train and grounding
  cohorts, with a 25% time buffer and the durable-disk reserve.
- GPU freeze: **October 2, 2026, 9:00 AM Central**. Preliminary package target:
  **noon Central**. Preserve/copy completed outputs before the allocation ends.
  Those are the user-requested preliminary deadlines, not semester submission dates.

The actual H100 resource/dependency/cost record is in the
[resource audit](../results/h100-2026-10-02/resources.json). The historical 80 GB
hardware assumption is replaced by that measurement. The inherited four-of-six
rule, adjacent-layer success test and 60-second demo guarantee are not current
confirmatory acceptance criteria. Final endpoints, aggregation, uncertainty,
multiplicity and failure policy require #21 review. Any latency commitment needs
review and actual target-host measurements under #22.

## Split discipline and scientific claims

Use train for exploration and validation for the preliminary benchmark and
method selection. Keep original images, crops, controls and repeated prompts in
one base-image group. Never tune, infer on or browse test images before the
methodology and reviewed exposure log are frozen. Then execute one held-out
evaluation, recording justified infrastructure reruns.

Keep ordinary/Jacobian scores, sparse coefficients and actual model likelihoods
distinct. Resample base images, not repeated layer/token/prompt cells. Report
selection effects, missingness, class counts, failed runs and multiplicity.
Readout correlation, numerical sensitivity, causal specificity and cross-task
function are different evidence levels. None establishes a universal workspace
or consciousness.

## Research and demo delivery

The local app reuses research functions and completed artifacts. It validates
uploads, runs one GPU request at a time, exposes loading/error/reset states and
exports metadata without image bytes or private paths. Semantic controls become
available only after validation. Recorded/saved fallback results remain visibly
distinct from a live assessment. Distributed presentation materials contain
authored examples and aggregates, not licensed CarDD photographs.

The final report must retain all supplied deliverable categories: VLM/pure-vision
J-Space, image perturbation, neuron attribution and steering. Keep #19 and #20
bounded and visible; any feasibility-based scope change needs a recorded decision.
The supplied `CCC-jspace-capstone-final.pptx` is available locally. Whether it is
the required submission template, plus final audience/format/deadline/destination,
still needs confirmation. No automatic submission or visibility change follows
from preparing a package. Final review and a clean-checkout reproduction remain
requirements; owner/reviewer assignments wait for team agreement.

Current commands and reproduction boundaries are documented in
[setup](setup.md), [provenance](reproducibility.md) and
[the private demo guide](research-demo.md). Synthetic fixtures validate code;
they are not CarDD research results. Keep licensed data, model weights, raw
tensors, large checkpoints, caches and secrets outside Git; preserve approved
aggregates and their immutable provenance.

Fine-tuning, SAE training, a custom web stack, multi-user serving, public hosting
and model-weight hosting remain outside the critical path. Full-vocabulary
decomposition, controlled semantic interventions and cross-task tests do not.
