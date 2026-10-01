# Milestones and Delivery Gates

This document is the execution contract for the Fall 2026 capstone. Dates and
weekly deliverables are tracked in [the weekly plan](../planning/weekly-plan.md).

## Success model

Engineering success, scientific evidence, and demo quality are evaluated
separately.

### Engineering success

The project succeeds operationally when a clean checkout, an authorized
`CARDD_ROOT`, and the documented environment reproduce the aggregate results;
every table and figure traces to an immutable run manifest; and train,
validation, and test roles remain separated.

### Scientific evidence

Positive evidence requires at least four of six damage concepts to:

1. beat shuffled-image and random-label controls across two adjacent layers;
2. show a held-out causal effect whose paired-bootstrap 95% confidence interval
   excludes zero.

Mixed or null results remain valid outcomes. Thresholds, exclusions, layer
selection, and intervention strengths may not be changed after final-test
results are inspected.

### Product demo success

The product demo succeeds when a user can upload an authorized image, obtain a
baseline assessment, inspect J-space concepts, apply a validated intervention,
and compare the two conclusions in one reliable session. The interface must
show provenance and errors clearly, avoid retaining uploaded images, and finish
a warmed-up request within 60 seconds on the target GPU.

## Milestone summary

| Milestone | Dates | Exit artifact |
|---|---|---|
| M0 — Foundation and preregistration | Sep 1–4 | Repository, data request, frozen research and demo criteria |
| M1 — Dataset and behavioral baseline | Sep 7–18 | Validated manifests and baseline report |
| M2 — J-lens reproduction and fitting | Sep 21–Oct 2 | Reproduction evidence and fitted lens checkpoints |
| M3 — Multimodal workspace discovery | Oct 5–23 | Controlled discovery and stability results |
| M4 — Causal manipulation | Oct 26–Nov 13 | Locked held-out intervention results |
| M5 — Product demo | Oct 12–Nov 20 | Stable end-to-end research demo |
| M6 — Analysis and delivery | Nov 23–Dec 4 | Report, demo, presentation, reproduction log, release tag |

## M0 — Foundation and preregistration

### Objective

Establish the legal, methodological, compute, and collaboration foundations
before experiments begin.

### Work products

- Private Apache-2.0 GitHub repository with the initial documentation.
- Submitted CarDD license form and recorded approval status.
- Written hypotheses, dataset-split uses, prompt protocols, metrics, controls,
  exclusions, evidence thresholds, and fallback policy.
- Confirmed A100/H100 80 GB access and an estimated GPU-hour budget.
- Product-demo workflow and measurable acceptance criteria.
- Second-review rule for reported results.

### Dependencies and risks

- CarDD access may be delayed. Use only synthetic or separately licensed images
  for plumbing until written approval is received.
- The CSO slide template is not yet available in the workspace. Add it only when
  the original attachment is supplied.
- Contributor GitHub usernames are not yet known. List names now and send
  invitations when handles are available.

### Exit criteria

- Repository settings and clean-clone verification pass.
- No licensed data, secrets, weights, or generated artifacts are tracked.
- The protocol is reviewed by one teammate and ready for advisor feedback.
- CarDD and GPU access statuses are recorded.

## M1 — Dataset and behavioral baseline

### Objective

Create a reliable behavioral benchmark before interpreting internal states.

### Work products

- Python 3.11 project managed by `uv`, created only after the CUDA compatibility
  spike succeeds.
- `CARDD_ROOT`-based loader that converts official COCO annotations to
  image-level multilabel targets for all six categories.
- Dataset manifest containing image ID, split, relative path, labels, annotation
  hash, and exclusion reason where applicable.
- Fixed label-free and closed-set prompt templates.
- Deterministic baseline predictions and aggregate metrics.

### Evaluation

- Macro/micro F1.
- Per-class precision and recall.
- Exact-set accuracy.
- JSON parse success.
- Confusion and failure-case summaries.

### Dependencies and risks

- Multi-label images can make single-class causal interpretation ambiguous.
  Preserve all labels for baseline metrics and use pre-registered eligibility
  rules for intervention subsets.
- Category names in prompts can produce false interpretability signals. Use the
  label-free protocol for discovery and the closed-set protocol only for
  quantitative behavior.

### Exit criteria

- Official split IDs are disjoint and their annotation hashes are recorded.
- Two authorized images pass deterministic end-to-end inference on the target
  GPU.
- All validation predictions match the result schema and parse-success rate is
  reported rather than silently dropping failures.
- No test examples influence prompt selection.

## M2 — Jacobian-lens reproduction and fitting

### Objective

Reproduce the reference method before extending it to multimodal activations,
then fit a stable lens for the selected VLM language decoder.

### Work products

- Anthropic `jacobian-lens` pinned to an immutable Git revision.
- Text-only reproduction on a small Qwen model.
- One-prompt 7B benchmark with elapsed time, peak memory, and projected total
  fit cost.
- Lenses fitted on 25, 50, and 100 fixed WikiText-103 sequences.
- Fit metadata containing model revision, corpus IDs, seed, layers,
  `max_seq_len=128`, `skip_first=16`, target layer, and `dim_batch`.

### Fit policy

- Use eight evenly spaced source layers below the final post-decoder-block target,
  before the final RMSNorm. The October 1 infrastructure correction aligns this
  wording with the already validated mathematical and Qwen hook contracts.
- Start at `dim_batch=8`; halve to 4, 2, and 1 after an out-of-memory error.
- Checkpoint atomically and resume rather than restarting interrupted work.
- If the projected 7B fit exceeds 72 GPU-hours or fails at `dim_batch=1`, use
  Qwen2.5-VL-3B for interpretability and retain 7B for the behavioral baseline.

### Exit criteria

- The small-model reproduction produces meaningful intermediate readouts and
  records exact commands.
- At least the 25-prompt primary-model checkpoint can be loaded and applied.
- Direction cosine similarities across 25/50/100 checkpoints are computed for
  the pre-registered concept tokens.
- Any fallback decision follows the measured policy and is documented before
  multimodal test evaluation.

## M3 — Multimodal workspace discovery

### Objective

Determine whether damage concepts appear in image-conditioned residual states
before the model verbalizes them and whether those signals are stable.

### Work products

- Thin adapter around the official Qwen processor and existing J-lens transport
  operation; no fork of the reference implementation.
- Activation capture at image-token positions, the final pre-answer user
  position, and teacher-forced response positions before the first damage word.
- Tokenizer audit fixing one-token targets for dent, scratch, and crack, and
  attribute/part pairs for glass shatter, tire flat, and lamp broken.
- Class-balanced discovery results and layer-by-position heatmaps.

### Controls and metrics

- Controls: blank image, shuffled image, prompt paraphrase, and random label.
- Metrics: reciprocal rank, Recall@10, target-control AUROC, first-emergence
  layer, direction cosine similarity, within/between-class consistency, and
  bootstrap 95% confidence intervals.
- Use training images for discovery and validation images for choosing the
  candidate layer band. Do not inspect test intervention outcomes.

### Exit criteria

- Real and control inputs use identical text and generation settings.
- At least two label-free prompt paraphrases have complete discovery results.
- A validation-selected layer band and concept mapping are frozen in the run
  manifest before causal test runs.
- Negative and inconsistent concepts remain in the report.

## M4 — Causal manipulation

### Objective

Test whether identified directions causally influence damage conclusions rather
than merely correlating with them.

### Work products

- Positive steering, projection/suppression, and compatible concept swaps.
- Validation-only strength sweep with normalized directions scaled by per-layer
  residual RMS.
- No-op, norm-matched random, wrong-class, blank-image, and shuffled-image
  controls.
- Locked held-out test results and paired-bootstrap analysis.

### Evaluation

- Target-label log-probability change.
- Target flip rate.
- Non-target label disturbance.
- Output parse success.
- Paired effect size and 95% confidence interval against each control.

### Exit criteria

- Intervention code passes synthetic-tensor invariants for addition,
  projection, swapping, and norm matching.
- Layer, strength, eligible-example rule, seed, and sample cap are frozen using
  validation data.
- Final test runs execute once under the frozen configuration, barring recorded
  infrastructure failure.
- Results are classified as positive, mixed, or null using the original
  thresholds.

## M5 — Product demo

### Objective

Deliver a polished, working interface that makes the research workflow
understandable and testable without creating a separate implementation path.

### Work products

- One local Gradio application launched through the project CLI.
- Authorized image upload with type, size, and decode validation.
- Baseline damage assessment with model and run provenance.
- J-space layer view showing top concepts and their scores.
- Validated concept, intervention-mode, and strength controls.
- Side-by-side baseline and intervened results with an explicit research-use
  disclaimer.
- Downloadable JSON result record that excludes image bytes and local paths.
- Clear model-loading, inference, invalid-input, missing-lens, GPU-memory, and
  reset states.

### Product policy

- Reuse the research package functions; the interface contains no duplicate
  model, lens, or evaluation logic.
- Run locally or on an approved GPU host with a single-user queue.
- Do not retain uploads after the session or bundle licensed CarDD examples.
- Restrict controls to concepts, layers, and strengths validated by the
  research pipeline.
- Display findings as experimental evidence, not calibrated repair-cost or
  insurance decisions.

### Exit criteria

- `python -m vlm_jspace demo --config <path>` launches the complete workflow.
- A clean session completes upload, baseline, inspection, intervention,
  comparison, export, and reset without manual terminal steps.
- A warmed-up successful request completes within 60 seconds on the target GPU.
- Invalid images and missing runtime resources produce actionable messages
  without crashing the process.
- A scripted smoke test covers the UI's underlying end-to-end function on
  synthetic or authorized local input.

## M6 — Analysis and delivery

### Objective

Turn the frozen experiment record and stable demo into an auditable technical
report and clear final presentation.

### Work products

- Paper-style report separating behavioral performance, correlational readouts,
  causal results, failure cases, limitations, and future work.
- Compact result JSON/CSV files, final figures, and immutable manifests.
- Stable product demo with a documented launch command and fallback recording
  for presentation resilience.
- Final slides built from the supplied CSO template and a clean-checkout
  reproduction log.
- Final Git tag after advisor review.

### Exit criteria

- A clean checkout plus an authorized `CARDD_ROOT` reproduces aggregate metrics
  through documented commands.
- Every table and figure identifies its source run manifest.
- No licensed image or restricted model artifact appears in Git history.
- Claims match the pre-registered thresholds and include null findings.
- Repository visibility remains private until CCC, university, advisor, and
  dataset-license approval is recorded.

## Planned command contract

Beginning in M1, expose one module CLI:

```text
python -m vlm_jspace prepare
python -m vlm_jspace baseline
python -m vlm_jspace fit-lens
python -m vlm_jspace inspect
python -m vlm_jspace intervene
python -m vlm_jspace evaluate
python -m vlm_jspace demo
```

Commands will consume versioned TOML configuration and produce a run manifest,
predictions JSONL, aggregate metrics JSON, and figures. Manifests must record the
Git commit, model revision, lens hash, dataset annotation hash, environment,
seed, and exact command.

## Verification contract

- Unit checks: COCO-to-multilabel mapping, response parsing, concept-token
  validation, metrics, intervention projection, and split overlap.
- CPU CI: synthetic data only; no model or dataset download.
- GPU integration: two authorized local images covering baseline inference,
  activation capture, J-lens readout, and deterministic intervention.
- Demo smoke: upload-to-comparison workflow, invalid input, missing lens, export,
  and reset without storing the uploaded image.
- Final reproduction: clean checkout plus authorized data location.

## Deferred stretch work

Full-vocabulary sparse decomposition, VLM fine-tuning, sparse-autoencoder
training, a custom frontend/backend, multi-user serving, public cloud hosting,
and model-weight hosting begin only after M6's core acceptance criteria are
satisfied.
