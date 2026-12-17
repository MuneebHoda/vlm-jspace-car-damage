# Discovering and Manipulating Reasoning Workspaces in Vision-Language Models using J-Space

CCC | UIUC Capstone Project #1 · Fall 2026

## Overview

This project studies how a vision-language model (Qwen2.5-VL) represents vehicle
damage internally, and whether changing those representations changes its answer.
We work with the six damage classes in the CarDD dataset: crack, dent, glass
shatter, lamp broken, scratch, and tire flat.

The repository holds four lines of work and one web application that demonstrates
most of them:

| Line of work | Question it asks | Model | Where it lives |
| --- | --- | --- | --- |
| Neuron ablation | Which individual neurons drive a damage prediction, and what happens when they are switched off? | 3B | [`neuron/`](neuron/) |
| Word swap | Can we make the model say a different word by editing its hidden states? | 3B | [`word_swap/`](word_swap/) |
| Occlusion | Which image regions does the model's answer depend on? | 3B, fine-tuned | [`occlusion/`](occlusion/) |
| Restoration (J-Space) | If damage is hidden and the model stops reporting it, can internal states bring the report back? | 7B | [`web_application/experiment_results/`](web_application/experiment_results/) |

Findings and methods are written up in the
[final report](deliverables/CS598_final_report.pdf). This README explains
how the repository is organized.

## Repository structure

```text
.
├── web_application/         # local web app that demonstrates the experiments
│   ├── tabs/                # one folder per page of the app
│   ├── experiment_results/  # saved results of the 7B restoration experiments
│   ├── confirmed_findings/  # short records linking a finding to its evidence files
│   ├── neuron_sets/         # named groups of neurons the app can load
│   └── docs/                # app architecture and the Jacobian-lens definition
├── neuron/                  # 3B neuron attribution and ablation
├── word_swap/               # 3B hidden-state word swaps
├── occlusion/               # 3B fine-tuning and occlusion maps
├── alex_other_research/     # further 3B experiments and their saved results
├── shared/                  # baseline and lens code reused by the 3B experiments
├── src/vlm_jspace/          # core library: model loading, hooks, dataset reading
├── deliverables/            # proposal, progress report, final report, slides, poster
├── run.bat                  # starts the web app on Windows
├── pyproject.toml           # Python dependencies
└── uv.lock                  # exact dependency versions
```

`src/vlm_jspace/` and `shared/` are the foundation. `neuron/` and
`alex_other_research/` build on them, and the web app imports code from all four.
The notebooks and scripts in `word_swap/` and `occlusion/` are self-contained and
were run in Google Colab.

## What each folder contains

### `web_application/`

A FastAPI app that runs on one computer and opens in a browser. It has six tabs:

| Tab | What it shows |
| --- | --- |
| [Neuron Flow](web_application/tabs/neuron_flow/) | A step-by-step explanation of how neurons are ranked, using one saved example |
| [Neuron Explorer](web_application/tabs/neuron_explorer/) | Pick a photo, switch neurons off, and compare the model's answer before and after |
| [Batch Validation](web_application/tabs/batch_validation/) | The same test over many photos from all six classes |
| [Word Swap](web_application/tabs/word_swap/) | Replace one word with another inside the hidden states and see the new answer, layer by layer |
| [J-Space Studio](web_application/tabs/jspace_explorer/) | The saved 7B restoration experiments; needs no GPU |
| [Results](web_application/tabs/results/) | Browse the saved 3B result files and confirmed findings |

Occlusion is not a tab in this app; its results are in the notebooks.

[`experiment_results/`](web_application/experiment_results/) has one folder per 7B
run. Folders named `experiment-a2` to `experiment-a12` follow the order of the
studies: where copying clean internal states restores a missing damage report
(A2–A5), how compact that copied information can be (A6, A8–A10), and steering or
correcting the model without a clean reference photo (A7, A11, A12). The two
`h100-…` folders hold the earlier validation and follow-up studies. Most folders
have a README with the main result.

### `neuron/`

Finds the neurons that matter for each damage class by ranking them with gradient ×
activation, then switching them off to check the effect.

- `neuron_attribution.py`: the first version of the method, for all six classes.
- `expanded_attribution.py`: the same method on more images.
- `two_word_neuron_attribution.py`: handles class names made of two words, such as
  "lamp broken".
- `corrected_neuron_attribution.py`: the final version, for all six classes.
- `cross_class_ablation.py`, `grouped_ablation.py`: whether one class's neurons
  affect other classes, and whether neurons act separately or together.

### `word_swap/`

Edits the model's hidden states so that it says another word, without changing the
image or the prompt.

- `qwen_vl_3B_swap_demo.ipynb`: the method on one image, step by step.
- `cardd_swap_batch_test_general.py`: swaps among the six damage labels on 200 images.
- `cardd_swap_batch_test_wildcard_matrix.py`: swaps to unrelated words, such as
  "apple", for every class.
- `reasoning_position_swap_experiment.ipynb`: swaps a single word while the model is
  writing its reasoning. `records.json` holds the saved answers for the 150 images it
  draws from.
- `qwen_vl_jlens_exact_demo.ipynb`: reads the hidden states with a Jacobian lens
  computed for the input, compared with the simpler logit lens.
- `demo_app.ipynb`: a small interactive version that runs in Colab.

### `occlusion/`

Covers parts of a photo and measures how much the model's confidence in its own
answer drops, which shows the regions it relies on.

- `finetune_direct_lora.ipynb`: fine-tunes the 3B model on 300 balanced CarDD training
  images with QLoRA. The other notebooks use this model.
- `occlusion_pred_logp.ipynb`: the main experiment, on 18 single-damage and 30
  multi-damage photos.
- `occlusion_pred_logp_large.ipynb`: the same experiment on 145 single-damage photos.
- `occlusion_window_size_finetuned.ipynb`: the effect of covering smaller areas.
- `occlusion_yesno_logp.ipynb`: the same maps for the question "Is there damage?"
- `occlusion_test_gallery.ipynb`: a gallery of every tested image.

### `alex_other_research/`

Further 3B experiments, grouped by topic:

- `word_swap/`: an earlier, separate set of word-swap experiments, including class
  names made of two words.
- `localization/`: whether the selected neurons respond to the damaged area itself.
- `attention_probes/`: whether the model's attention points to the damage.
- `pruning/`: speed and memory measurements after removing neurons.
- `results/`: saved results for the neuron and other 3B experiments, shown in the
  app's Results tab.
- `plans/`, `notebooks/`, `private/`, `notes.md`: experiment plans, a Colab runner,
  exploratory scripts, and working notes.

### `shared/` and `src/vlm_jspace/`

`shared/` contains the 3B baseline check, the first Jacobian-lens pilot, and helpers
for choosing demo photos. `src/vlm_jspace/` is the core library: it loads Qwen2.5-VL,
reads and edits hidden states through hooks, and reads CarDD annotations.

The 7B experiment code is no longer in this version. It remains in the Git history at
commit [`3c7778e`](https://github.com/MuneebHoda/vlm-jspace-car-damage/tree/3c7778e/src/vlm_jspace).

### `deliverables/`

The documents produced during the semester, in order:

- [`CS598_proposal.pdf`](deliverables/CS598_proposal.pdf): the proposal from September,
  with the original goals and plan.
- [`CS598_progress_report.pdf`](deliverables/CS598_progress_report.pdf): the mid-semester
  report on the experiments completed by then.
- [`CS598_final_report.pdf`](deliverables/CS598_final_report.pdf): the full write-up of
  methods, results, and limitations. Start here for the findings.
- [`CS598_final_presentation.pptx`](deliverables/CS598_final_presentation.pptx): the final slides,
  focused on the 3B neuron, word-swap, and occlusion work.
- [`CS598_poster.pdf`](deliverables/CS598_poster.pdf):
  a one-page poster summarizing the same three 3B studies.

## Running the web app

You need [uv](https://docs.astral.sh/uv/) and an authorized copy of CarDD.
`CARDD_ROOT` must point to the folder that **contains** `CarDD_COCO`.

```bash
export CARDD_ROOT=/path/to/CarDD_release
uv sync --locked --group webapp --group qwen --extra cpu
uv run --no-sync python -m web_application.app
```

Then open `http://localhost:8765/`. The model downloads on first use. See the
[web app guide](web_application/README.md) for NVIDIA GPU setup, the Windows launcher
(`run.bat`), and a mode that shows only J-Space Studio without loading the model.

## Dataset

[CarDD](https://cardd-ustc.github.io/) contains 4,000 photos of damaged vehicles with
more than 9,000 annotated damage regions. Its
[license](https://cardd-ustc.github.io/docs/CarDD_license.pdf) requires prior consent
from the authors and does not allow passing the data on to third parties. The dataset
is therefore not included here. Some notebooks show example photos in their saved
output, so this repository should stay private.

## Team

- Contributors: Muneeb Hoda, Chenxin Yan, and Shang-Ming Wu.
- CCC sponsor: Reza Rooholamini.
- CCC mentors: Kasra Darvish and Prateek Burman.
- Project manager: Gelareh Kalantari.
- UIUC mentors: Matt Hebron and Brian P. Bailey.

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
