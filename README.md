# Discovering and Manipulating Reasoning Workspaces in Vision-Language Models using J-Space

CCC | UIUC Capstone Project #1 · Fall 2026

## Overview

This project investigates whether a vision-language model (VLM) uses stable,
verbalizable internal representations while reasoning about vehicle damage. We
will apply the Jacobian lens (J-lens) to Qwen2.5-VL activations, locate latent
damage concepts, test whether manipulating those directions causally changes
the model's conclusions, and expose the resulting workflow through a polished
working demo.

The research core is source-faithful J-lens reproduction, full-vocabulary sparse
J-Space decomposition, visual grounding, selective intervention and cross-task
use. The demo supports inspection
of that evidence. A carefully measured null result is valid; preliminary findings
and pending confirmatory review are distinguished in
[the milestone plan](docs/milestones.md).

```mermaid
flowchart LR
    A[Licensed CarDD images] --> B[Qwen2.5-VL baseline]
    C[Generic text corpus] --> D[Fit Jacobian lens]
    B --> E[Capture multimodal residuals]
    D --> E
    E --> F[Discover and validate concepts]
    F --> G[Causal interventions]
    G --> H[Held-out evaluation]
    H --> I[Research report]
    H --> J[Working product demo]
```

## Research questions

1. Do CarDD damage concepts become readable in Qwen2.5-VL's J-space before the
   model verbalizes its answer?
2. At which layers and token positions do those concepts emerge?
3. Are concept directions stable across images, prompt paraphrases, and lens-fit
   checkpoints?
4. Do targeted interventions change the intended damage conclusion more than
   norm-matched random and wrong-class controls?

### Current evidence and protocol status

The completed [H100 causal follow-up](results/h100-followup-2026-10-02/README.md) adds supervised probes, 21,600 sparse decomposition cells, 3,360 region cells and 2,880 restoration cells on real CarDD with pinned Qwen2.5-VL-7B. It finds readable omitted damage and region sensitivity, with no lamp-report recovery from the tested J-Space patch. Its four-tab private findings demo and aggregate figures are complete; validation remains exploratory and the test split is frozen.

[Experiment A v1](docs/experiment-a-v1.md) extends restoration to selected decoder
layers and aligned prefix positions, with separate numerical, complete-answer and
behavioral endpoints. Its implementation has CPU validation; the H100 pilot is
[pending available capacity](results/experiment-a-v1/README.md).
The separately authorized [A100 pilot is complete](results/experiment-a-v1-a100/README.md):
full-prefix patches improved answer scores and reproduced clean next-token logits,
but every tested site had zero generated lamp-report recovery. All numerical
controls passed; the training-only results and image-disjoint confirmation are
reported separately from the unrun H100 replication.

[Experiment A2 is complete](results/experiment-a2-v1-a100/README.md): full clean-prefix
copying at block 0 recovered lamp reports in **35/36 eligible pairs from 24 fresh
training photographs**, versus **0/36** at the block-19 patched reference. Mean
within-photo recovery was **95.8%** (median 100%). Numerical checks and independent
audit passed; compute was released. This is privileged full-prefix restoration,
with exploratory training-only scope and human cross-review pending.

[Experiment A3 is complete](results/experiment-a3-v1-a100/README.md): on 24 fresh
training photographs (34 eligible pairs), image-only/non-image/full-prefix copying
recovered **29/34**, **0/34** and **33/34** lamp reports.
The report keeps collateral labels, scores and conditional exploration separate.
Independent audit passed; compute was released. Results remain exploratory and
privileged; human cross-review is pending.

[Experiment A4 completed on H100](results/experiment-a4-v1-h100/README.md): on 24 fresh
training photographs (34 eligible pairs), image-only/non-image/full-prefix copying
recovered **32/34**, **0/34** and **33/34** lamp reports. Fixed component and
leave-one-out scopes, paired cases, collateral labels and magnitude diagnostics
are reported separately. Independent audit and private backups passed; all owned
compute was released. Human scientific cross-review remains pending.

[Experiment A5 completed on H100](results/experiment-a5-v1-h100/README.md): on 24
fresh training photographs (40 eligible pairs), lamp-region/all-image/full-prefix
copying recovered **34/40**, **38/40** and **39/40** lamp reports. The lamp region
uses a photo-averaged **20.00%** of visual tokens; unavailable controls and collateral
changes are explicit. The saved-state audit passed, private backups are verified,
and owned compute was released. Human scientific cross-review remains pending;
A5 remains open as PR #42; A4 / PR #41 is now merged into main.

[Experiment A6](results/experiment-a6-v1-h100/README.md) completed an independently
audited H100 study at A5's verified block-0 lamp region: on eight new training
photos / ten eligible pairs, SVD K=10 recovered **8/10** lamp reports (81.25%
photo-averaged), versus **9/10** (87.50%) for native copying. Ordinary vocabulary
and available rank/norm-matched random controls recovered **0/10** at every K.
Collateral-label additions did not improve. A compatible J-Space fit was blocked
because its buffered 20.92-minute forecast exceeded the frozen 20-minute cap;
no J-Space behavioral advantage was measured. All 290 slots and six real-data
figures are preserved; raw backups verified and owned compute released. A7's
training-only interface is prepared but unvalidated. A6 / draft PR #43 depends
on unmerged A5 / PR #42.

The completed [A6 J-Space follow-up](results/experiment-a6-jspace-v1-h100/README.md)
built and independently verified the full 3,584-by-3,584 transport and 151,651-token
dictionary. J-Space restored **0/10** missing lamp reports at K=1,5,10,25; SVD K=10
reproduced **8/10**, and native copying **9/10**. All 290 slots completed. The fixed
cohort has known parent outcomes, so this is not new blind confirmation. The H100
and owned resources are released; original A6 results and its cap remain unchanged.

[Experiment A8](results/experiment-a8-v2/README.md) completed a 24-photo pilot and
all 200 exploratory evaluation photos (80 lamp, 60 dent, 60 scratch). J-OLS25
reduces unscaled reconstruction error from **0.967701 to 0.961385**, versus
**0.708687 for SVD25**. J-OMP25 and J-OLS25 each restore **14/53** eligible prompt
cases, versus **33/53** for SVD25 and **41/53** for native copying; these cases come
from only 42 photos. Lamp conditional coverage is below the planned minimum and
dent has no eligible omissions. Other labels and unannotated-label reports are
explicit; all six categories are tracked, but only three have dedicated causal
cohorts. The [next plan](docs/experiment-a8-next-plan.md) addresses representation
coverage, reusable selective edits, independent data and the remaining categories.

[Experiment A9](results/experiment-a9-position-coverage/README.md) completed its
24-photo pilot, all 200 geometry photos and the 60-photo behavioral subset on
Chameleon. The predeclared coverage criterion was **not met**: image→prediction
retained **5.91%** of activation-change energy, versus
**7.67%** for balanced pooled→pooled and the 20% requirement.
Its relative reconstruction error was higher; the pooled-minus-image/prediction
mean was **-0.009156**, with 95% photo-bootstrap interval
**[-0.009768, -0.008586]**. Behavioral recovery had only
nine eligible prompt pairs from eight photos; dent recovery was not estimable.
Independent remote replay passed. Both complete private archives remain on
Chameleon; compute, working volumes and temporary access were released after
verification. Only the approved small reports/figures reached the Mac. Results
remain exploratory, with human scientific review pending.

[Experiment A10](results/experiment-a10-remainder-v1/cpu-analysis-recovery-2026-11-27/report.md)
compared J-OLS25 with the remaining activation change at the early visual-token
site on 200 training photos. At matched BF16 magnitude, the paired difference in
focal reporting was **+1.25 percentage points** for J-OLS25
(95% photo-bootstrap interval **−1.50 to +4.00**). The report includes conditional
recovery, collateral labels and the recovery of the original GPU outputs.

[Experiment A11](results/experiment-a11-spatial-selectivity-v1/README.md)
completed its engineering pilot and saved all **192 evaluation records** on
Chameleon on November 28. The independent saved-edit audit failed after
inference. The verified inference archive remains on Chameleon and aggregate
results are pending.

The completed preliminary study measures closed-set behavior, vocabulary
readouts, whole-image grounding controls and numerical sensitivity. It does not
establish sparse decomposition or semantic steering. Final primary contrasts,
precision, multiplicity and exposure handling require second-contributor review
under [issue #21](https://github.com/MuneebHoda/vlm-jspace-car-damage/issues/21)
before the one held-out test evaluation.

The inherited adjacent-layer and four-of-six rules are historical proposals,
not current preregistered acceptance thresholds. Their source and the current
execution decision remain traceable in
[the dated scope decision](docs/decisions/2026-10-01-research-scope.md).

## Team

- Contributors: Muneeb, Chenxin, and ShangMing.
- Technical advisors: Prateek Burman and Kasra Darvish.

Every reported result must be reviewed by a second contributor.

## Research design

### Dataset

[CarDD](https://cardd-ustc.github.io/) contains 4,000 vehicle-damage images and
more than 9,000 annotated instances across six categories: dent, scratch,
crack, glass shatter, tire flat, and lamp broken.

CarDD requires prior written consent and may not be redistributed. The dataset,
sample images, annotations obtained under the license, and derived image crops
must never be committed to this repository. See the official
[CarDD license](https://cardd-ustc.github.io/docs/CarDD_license.pdf).

The official splits have fixed roles:

- Train: concept discovery.
- Validation: prompt, layer, and intervention-strength selection.
- Test: one final held-out evaluation.

### Model and method

- Behavioral and primary interpretability model:
  [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).
- Fallback interpretability model: Qwen2.5-VL-3B only if the measured/projected
  7B lens fit exceeds 72 GPU-hours or still fails at `dim_batch=1`.
- Lens implementation: Anthropic's Apache-licensed
  [`jacobian-lens`](https://github.com/anthropics/jacobian-lens), pinned as a
  dependency rather than copied.
- Measured compute: NVIDIA H100 with 95,830 MiB total memory; the 7B lens fit
  completed at `dim_batch=8`. See the
  [resource audit](results/h100-2026-10-02/resources.json).
- No VLM fine-tuning is part of the core study.

Two prompt protocols prevent a behavioral benchmark from being confused with
the interpretability measurement:

- **Label-free:** category-name-free description prompts, used for activation
  discovery. The current study captures prefills only; generated open-ended
  descriptions remain pending.
- **Closed-set:** deterministic, machine-parseable JSON classification, used
  for behavioral and causal evaluation.

The implementation sequence, controls, metrics, risks, and exit criteria are in
[docs/milestones.md](docs/milestones.md). Capacity checkpoints are in
[planning/weekly-plan.md](planning/weekly-plan.md).

## Product demo

The project will ship a local, GPU-backed Gradio application that uses the same
versioned experiment functions as the research CLI. It will:

- accept a user-owned or authorized vehicle image;
- show the baseline damage assessment;
- visualize the strongest J-space concepts across the selected layer band;
- let the user steer, suppress, or swap an available concept within validated
  strength limits once those directions have validation evidence;
- compare baseline and intervened conclusions side by side; and
- export a result record without persisting the uploaded image.

The demo will include input validation, clear loading and error states, a reset
path, run/model/lens provenance, and a single-user GPU queue suitable for a live
presentation. No licensed CarDD image will be bundled with it.

### Separate 3B exploratory tools

The older paired-steering workflow is retained in `vlm_jspace.steering_demo`
(`vlm-jspace-steering-demo`). It uses the pinned 3B model, a single-label
forced-choice prompt, and local proxy-token gradients; it is not a fitted
7B semantic-steering result. Its CPU replay, `vlm_jspace.jlens_view`, and the
clean-reference restoration workflow below remain available. The current 7B
research app stays at `python -m vlm_jspace.demo` and keeps semantic steering
disabled. See [setup commands](docs/setup.md#3b-exploratory-tools).

### Exploratory clean-reference restoration workflow

The Qwen2.5-VL-3B prototype configured in
[`configs/jspace-restoration.toml`](configs/jspace-restoration.toml) implements
pinned upstream Jacobian-lens fitting on project-authored generic text,
calibration on a balanced validation subset and evaluation on a disjoint
balanced validation subset. Its controls are clean, degraded, no-op, full-reference, sparse J-Space,
ordinary-logit-lens, decomposition-remainder, and three norm-matched random
conditions. The clean image is privileged reference information; this protocol
does not claim autonomous robustness or image enhancement. This merged code has
CPU checks; no executed GPU restoration result is claimed.

```bash
CARDD_ROOT=/authorized/CarDD \
  python -m vlm_jspace.restoration run --config configs/jspace-restoration.toml

CARDD_ROOT=/authorized/CarDD \
  python -m vlm_jspace.restoration replay --artifacts runs/jspace-restoration
```

The replay is CPU-only and reads incrementally persisted records, including
running, interrupted, and failed runs. Licensed images remain outside Git.

## Semester cadence

- Weekly meeting: Friday, 1–2 PM Central, through December 4, 2026.
- Internal result freeze: Wednesday, 5 PM Central.
- Cross-review: Thursday morning.
- Weekly report submission: Thursday by noon through the
  [CCC | UIUC Capstone Projects Weekly Report form](https://forms.cloud.microsoft/r/H9YZqCEF2i).
- Project communication stays in the original capstone email thread.

## Repository map

```text
.
├── README.md
├── LICENSE
├── pyproject.toml
├── configs/
│   └── smoke.toml
├── docs/
│   ├── architecture.md
│   ├── milestones.md
│   ├── reproducibility.md
│   └── setup.md
├── src/vlm_jspace/
└── tests/
```

See [development setup](docs/setup.md) for the CPU-only install, CLI, and synthetic
smoke check. Heavy run artifacts remain local; only compact aggregate metrics,
final figures, and their immutable run manifests will be versioned.
Authorized CarDD copies are handled through the documented
[local import boundary](docs/data-access.md), never through repository storage.

## Current status

- [x] Project scope and research gates defined.
- [x] Repository and semester plan initialized.
- [x] CarDD authorization confirmed and safe local import route implemented.
- [x] H100 CUDA 12.6 / BF16 environment and real six-image GPU checks validated.
- [x] Preliminary behavioral baseline: all 810 validation images, two prompts.
- [x] Pinned 7B Jacobian lens fitted through all 100 frozen WikiText prompts.
- [ ] Multimodal discovery and causal experiments completed.
- [x] Preliminary private demo stabilized with saved-result fallback.
- [x] October 2 briefing, presentation script, offline viewers, and recordings completed.
- [ ] Semester final report and held-out evaluation completed.

The October 2 preliminary implementation uses real CarDD and the pinned 7B
checkpoint. Six/30-image runs are engineering checks. The primary evaluation
uses all 810 validation images, two prompts, compact closed-set and label-free
captures, ordinary/Jacobian readouts, and visual controls. All 374 test images
stay frozen. Numerical perturbation diagnostics are implemented; semantic
steering and a sparse J-Space dictionary remain gated. See
[setup and protocol](docs/setup.md) and [private demo](docs/research-demo.md).

The completed baseline has micro F1 0.675 / 0.711 and exact-set accuracy
46.5% / 44.3% for `closed_v1` / `closed_v2`, with no parse failures. The
2,780-image train discovery cohort excludes the 36 reserved engineering images.
The completed grounding controls cover all 810 validation images under both
prompts: blank-image damage claims occur on 49 / 810 and 810 / 810 inputs,
respectively. Blank images have no classification-accuracy target. Shuffled
displayed-image accuracy equals the original aggregate by the frozen donor
permutation; paired output changes and exclusive replaced-label retention are
the useful diagnostics. These preliminary measurements still require the
second-contributor review specified above.

Aggregate metrics, figures, immutable run manifests and the briefing are
versioned in [the October 2 preliminary results](results/h100-2026-10-02/README.md).

## References


- Gurnee et al. (2026),
  [*Verbalizable Representations Form a Global Workspace in Language Models*](https://transformer-circuits.pub/2026/workspace/index.html).
- Wang, Li, and Wu (2023),
  [*CarDD: A New Dataset for Vision-Based Car Damage Detection*](https://doi.org/10.1109/TITS.2023.3258480).
- Bai et al. (2025),
  [*Qwen2.5-VL Technical Report*](https://arxiv.org/abs/2502.13923).

## License

Project code and original documentation are licensed under the
[Apache License 2.0](LICENSE). Models, datasets, and third-party dependencies
remain subject to their own licenses.
