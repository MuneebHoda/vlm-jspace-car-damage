# Discovering and Manipulating Reasoning Workspaces in Vision-Language Models using J-Space

CCC | UIUC Capstone Project #1 · Fall 2026

## Overview

This project investigates whether a vision-language model (VLM) uses stable,
verbalizable internal representations while reasoning about vehicle damage. We
applied the Jacobian lens (J-lens) to Qwen2.5-VL activations, located neurons
and directions tied to specific damage concepts, tested whether manipulating
them causally changes the model's conclusions, and exposed the resulting
workflow through a working demo. The [Results](#results) section below has
the short version of what we found; the
[final report](deliverables/final-report/Overleaf/main.tex) has the full
write-up, and [the milestone plan](docs/milestones.md) has the history of how
the project got there.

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

### Results

The semester's research is written up in full in the
[final report](deliverables/final-report/Overleaf/main.tex). Short version:

**Neuron ablation (3B).** Closing one neuron (layer 34, index 9379) raised
crack accuracy from 29/65 to 59/65 (44.6% to 90.8%) and overall accuracy from
267/390 to 288/390 (68.5% to 73.8%), at a cost of 9 correct predictions on
other classes. Keeping only the 72 attribution-selected neurons out of
11,008 reached 64.4% accuracy, below both the full layer (67.8%) and 72
random neurons (71.1%) -- the selected neurons alone don't preserve overall
performance. Code:
[`members/alex_wu/experiments/stage3a_neuron_attribution.py`](members/alex_wu/experiments/stage3a_neuron_attribution.py)
and
[`stage3f_corrected_neuron_attribution.py`](members/alex_wu/experiments/stage3f_corrected_neuron_attribution.py);
demo: [Neuron Explorer](tool/tabs/neuron_explorer/).

**Word swaps and layer readouts (3B).** All 1,003 forced-choice target
swaps across 200 images succeeded; unrelated-word swaps succeeded on
65.7% of 2,400 attempts. Editing one word in a model-written observation
changed the final answer in most attempts, including 92% of attempts to
break an already-correct answer. The layer at which a label first ranks
highest under the Jacobian lens varies by image and by prompt. Code:
[`members/alex_wu/experiments/stage2_lens_swap.py`](members/alex_wu/experiments/stage2_lens_swap.py);
demo: [Word Swap](tool/tabs/word_swap/).

**Restoring omitted damage (7B).** Copying early clean-image activations
into a masked photo's forward pass recovered 35/36 induced lamp omissions
(full prefix) and 34/40 (localized to the lamp's visual tokens). Across a
broader 53-case set, full-prefix copying recovered 41/53, rank-25 SVD
recovered 33/53, and the sparse J-Space edit recovered 14/53. A supervised
probe reading the pre-generation hidden state reached AUROC 0.977 at
detecting naturally omitted lamps, and recovered 47/64 missed labels at a
calibrated threshold (with 11 false additions on 327 lamp-free photos).
Code: [`src/vlm_jspace/restoration.py`](src/vlm_jspace/restoration.py) and
the other `restoration_*.py` modules in the same folder; demo:
[J-Space Studio](tool/tabs/jspace_explorer/).

**Occlusion.** On 18 single-label and 30 multilabel validation photos,
masking the region a fine-tuned 3B model named as evidence lowered its own
answer probability more inside the annotated damage box than outside it
(mean pixel AUROC 0.733 single-label, 0.636 multilabel) -- but on multilabel
photos the model's evidence can concentrate on the damage it named while
missing a second, co-occurring one.

Full per-run data for every experiment referenced above (and the earlier,
exploratory A1-A11 series that led to these results) lives under
[`results/`](results/), one subfolder per run.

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

The shipped demo is the local FastAPI app in [`tool/`](tool/README.md)
(`uv run python -m tool.app`, `CARDD_ROOT` required). Each finding above has
its own tab:

| Tab | Folder | What it shows |
| --- | --- | --- |
| Neuron Flow | [`tool/tabs/neuron_flow/`](tool/tabs/neuron_flow/) | How gradient × activation ranks a neuron like 9379, with a click-through model → layers → neurons walkthrough |
| Neuron Explorer | [`tool/tabs/neuron_explorer/`](tool/tabs/neuron_explorer/) | Live ablation on one photo: baseline vs. post-ablation label and explanation |
| Batch Validation | [`tool/tabs/batch_validation/`](tool/tabs/batch_validation/) | The same ablation run across a batch, e.g. the 72-selected-vs-random-neuron pruning comparison |
| Word Swap | [`tool/tabs/word_swap/`](tool/tabs/word_swap/) | The 3B forced-choice and unrelated-word swaps, and the layer-by-layer Jacobian-lens readout |
| J-Space Studio | [`tool/tabs/jspace_explorer/`](tool/tabs/jspace_explorer/) | Replays the saved 7B restoration cases (Figure 1 in the final report) with no GPU needed |
| Results | [`tool/tabs/results/`](tool/tabs/results/) | Browses every saved result file and the confirmed-findings writeups |

The underlying experiment code each tab calls lives in
[`members/alex_wu/experiments/`](members/alex_wu/experiments/) (3B neuron
attribution and word-swap) and [`src/vlm_jspace/`](src/vlm_jspace/) (7B
restoration and the supervised omission probe).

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

New to this repo? Start here:

- **Live demo:** `tool/` — the six-tab diagnostic/demo web app
  (`uv run python -m tool.app`). See [tool/README.md](tool/README.md).
- **Final report and poster:** `deliverables/final-report/` and
  `deliverables/presentation/`. Earlier drafts are in
  `deliverables/progress-report/` and `deliverables/proposal/`.
- **Research code:** `src/vlm_jspace/` — the versioned experiment library
  the CLI and demo both import.
- **Experiment results:** `results/` — one subfolder per experiment run,
  referenced throughout this README.
- **Per-contributor work:** `members/` — personal experiment scripts,
  plans, and private notes.

```text
.
├── README.md
├── LICENSE
├── pyproject.toml
├── run.bat                  # Windows launcher for tool/ (sets CARDD_ROOT + MODEL_4BIT)
├── configs/                 # experiment and smoke-test config files
├── docs/                    # architecture notes, per-experiment writeups, setup guides
├── deliverables/
│   ├── proposal/            # semester proposal (LaTeX + PDF)
│   ├── progress-report/     # mid-semester progress report (LaTeX + PDF)
│   ├── final-report/        # final report (Overleaf source)
│   └── presentation/        # poster/slide deck + animation source
├── members/
│   └── alex_wu/             # one contributor's experiment scripts, plans, and private notes
├── planning/                # weekly plan, capacity checkpoints
├── results/                 # one subfolder per experiment run -- aggregate metrics, figures, manifests
├── scripts/                 # one-off operational scripts (environment checks, remote worker launchers)
├── src/vlm_jspace/          # the versioned research library (CLI, models, restoration, lens fitting)
├── tests/                   # pytest suite (CPU-only, no model/dataset/credentials required)
└── tool/                    # the live demo web app (FastAPI) -- see tool/README.md
```

See [development setup](docs/setup.md) for the CPU-only install, CLI, and synthetic
smoke check. Heavy run artifacts remain local; only compact aggregate metrics,
final figures, and their immutable run manifests will be versioned.
Authorized CarDD copies are handled through the documented
[local import boundary](docs/data-access.md), never through repository storage.

## Current status

The semester is complete:

- [x] Research questions scoped and the CarDD import boundary implemented.
- [x] 3B neuron attribution, ablation, and word-swap experiments complete.
- [x] 7B restoration and the omitted-lamp probe complete.
- [x] Live demo (`tool/`) covering every finding above.
- [x] Final report, poster, and presentation complete (`deliverables/`).

The exploratory A1-A11 experiment series that led to the final 7B restoration
results is preserved under [`results/`](results/) and
[`docs/`](docs/) for anyone who wants the full trail, but the
[final report](deliverables/final-report/Overleaf/main.tex) is the
authoritative summary.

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
