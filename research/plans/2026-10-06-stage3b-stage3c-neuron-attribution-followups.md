# Stage 3b + 3c: Neuron Attribution Follow-Ups Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two follow-up experiments to Stage 3a's real neuron-attribution results. Stage 3b causally tests whether neurons found "stable" for one damage class also move OTHER classes' probabilities when ablated (a real finding from Stage 3a's own data: several neurons showed up as stable for nearly every class independently). Stage 3c reruns Stage 3a's exact method at a much larger per-class image sample, to check whether that same finding survives a stricter stability bar.

**Architecture:** Two new files, `stage3b_cross_class_ablation.py` and `stage3c_expanded_attribution.py`, both importing Stage 3a's tested primitives unmodified. Stage 3b adds one new pure function (`extract_neuron_sets`, reads Stage 3a's saved JSON) and one new GPU-dependent primitive (`ablate_neurons_logits`, a variant of Stage 3a's `ablate_neurons_logprob` that returns the full logits vector instead of one token's log-probability, so a single ablated forward pass can be read out for all 6 target classes at once instead of repeating the same ablation 6 times). Stage 3c adds no new logic at all beyond a `main()` with larger constants and one regression test, reusing every Stage 3a primitive verbatim.

**Tech Stack:** Python 3.11, PyTorch (bf16 model weights), Hugging Face `transformers` (Qwen2.5-VL-3B-Instruct), pytest, mypy, ruff, uv. Both stages run on **Colab**, not locally.

**Spec:** This document's own "Experimental Design" section below (informal spec, no separate spec doc — same convention as every prior Alex-Wu plan on this branch, including Stage 3a's).

## Experimental Design

### Why these two experiments

Stage 3a (`members/alex_wu/experiments/stage3a_neuron_attribution.py`, already committed and run on Colab) found, per (class, layer), a set of "stable" neurons whose |gradient × activation| consistently ranked in the top 20 across 3 real images of that class, then verified by ablation that those neurons hurt the class's forced-choice log-probability more than random control neurons do.

A local, free reanalysis of the real downloaded results (`~/Desktop/stage3a-neuron-attribution-summary.json`) found something Stage 3a was never designed to check: at layer 34, neurons 5181, 5989, 7338, 9292, and 9504 were independently selected as "stable" for **all 6 classes separately** — each class's own gradient ranking, run on that class's own images, happened to surface the exact same handful of neurons. Neurons 24 and 7725 at layer 28 showed the same pattern for 5 of 6 classes. This is consistent with either (a) a real shared/generic "is this damaged at all" signal, or (b) a coincidence of gradient-magnitude artifacts that have nothing to do with class-specific meaning — Stage 3a's own ablation check cannot distinguish these, because it only ever tested "does ablating class X's neurons hurt class X's own probability," never "does it also move the OTHER 5 classes' probabilities."

**Stage 3b** closes that gap directly: it ablates each (class, layer)'s already-found stable neurons (reusing Stage 3a's saved results, no new gradient computation) and reads out all 6 classes' log-probabilities from the same ablated forward pass, on a fresh batch of images pooled across all 6 classes. If the shared-neuron finding is real and generic, ablating one class's stable neurons should move several OTHER classes' probabilities too, not just that one class's own.

**Stage 3c** addresses a different, independent concern visible in the same real data: some (class, layer) cells had their stability filter pass with the full top-20 list (all 20 gradient-ranked neurons showing up as "stable" across just 3 images and a 2-of-3 threshold) — a sign the 3-image sample may be too small to tell a genuinely class-specific signal apart from neurons whose gradient is just generically large for any input. Stage 3c reruns Stage 3a's exact two-phase method with 12 images per class (4x) and a proportionally stricter 8-of-12 stability threshold (same 2/3 ratio as Stage 3a's 2-of-3, just a stronger absolute bar), to see whether the same stable/shared neurons survive a less permissive filter.

These two experiments are deliberately sequenced for one evening: Stage 3b is cheap (no gradient computation, pure ablation reuse of existing results) and sized to run in roughly 2–2.5 hours; Stage 3c is the expensive one (it reruns Phase 1's gradient ranking, the part that dominated Stage 3a's ~2-hour runtime, at 4x the images) and is meant to be started right before bed and left running overnight, unattended.

### Stage 3b: cross-class ablation

**Reuses from Stage 3a, unmodified, by import:** `NEURON_ATTRIBUTION_LAYERS`, `ablate_neurons_logprob` (imported for reference/consistency but NOT used directly — see below), `summarize_ablation_comparison`.

**Why not `ablate_neurons_logprob` directly:** that function returns one token's log-probability per call. Reading 6 classes' probabilities under the same ablation by calling it 6 times would rerun the identical ablated forward pass 6 times over — wasteful, and directly works against the "cheap, forward-only, reuse Stage 3a's gradient work" design goal. Stage 3b instead adds `ablate_neurons_logits`, identical in every way except it returns the full logits vector at `final_position` so the caller indexes into it once per target class from a single forward pass.

**Input:** Stage 3a's saved JSON, `members/alex_wu/experiments/results/stage3a-neuron-attribution-summary.json`. This file is git-ignored — Alex must upload her already-downloaded copy to that exact path on the Colab instance before running Stage 3b (e.g. via the Colab file-upload UI, or `google.colab.files.upload()` then moving it to that path). `main()` checks for the file's existence and raises a clear `SystemExit` naming the expected path if it's missing, rather than a bare `FileNotFoundError` traceback.

**New test images:** 10 new images per class (60 total, pooled across all 6 classes into one evaluation set), skipping the first 3 eligible images per class (Stage 3a's `IMAGES_PER_CLASS = 3`) so Stage 3b never reuses an image Stage 3a already consumed: `[image for image in split.images if image.eligible and image.labels == (cls,)][3:13]`.

**Procedure, per layer in `NEURON_ATTRIBUTION_LAYERS`, per source class:**
1. Look up that (source class, layer)'s `stable_neurons` and `control_neurons` from the loaded Stage 3a JSON via `extract_neuron_sets`. Skip (print and continue) if `stable_neurons` is empty — Stage 3a already recorded some cells this way, a real and valid outcome, not a bug.
2. For every one of the 60 pooled test images: ablate `stable_neurons` (one `ablate_neurons_logits` call → one logits vector), ablate `control_neurons` (one more call), and read each of the 6 target classes' proxy-word log-probability out of each. A baseline (no ablation) log-probability for all 6 classes is computed ONCE per image, hoisted outside the layer/source-class loops (it does not depend on either), to avoid 36x redundant identical baseline passes per image.
3. For each target class, collect the list of 60 `(baseline − ablated)` drops for the stable set and for the control set, and call `summarize_ablation_comparison` once per (layer, source class, target class) triple.

**Output:** `members/alex_wu/experiments/results/stage3b-cross-class-ablation-summary.json`, shaped `{layer: {source_class: {"stable_neurons": [...], "control_neurons": [...], "targets": {target_class: {"mean_stable_drop": float, "mean_control_drop": float, "stable_minus_control": float, "n_images": int}}}}}` — one `stable_minus_control` per (layer, source, target) triple is this experiment's entire causal claim: a positive value on an OFF-diagonal cell (source ≠ target) is direct evidence the source class's neurons generically affect the target class too, not just their own class.

**Estimated scale:** 6 layers × 6 source classes × 60 images × 2 (stable + control) ablated forward passes ≈ 4,320, plus 60 one-time baseline passes ≈ 4,380 total — all forward-only (no backward pass, unlike Stage 3a's Phase 1), which is what makes this affordable at 60 images despite Stage 3a's Phase 2 only ever running its ablation check against a single image per class.

### Stage 3c: expanded-sample rerun

**Reuses from Stage 3a, unmodified, by import:** `TOP_K`, `NEURON_ATTRIBUTION_LAYERS`, `neuron_gradients`, `top_k_neuron_indices`, `stable_neurons_across_images`, `select_random_control_neurons`, `ablate_neurons_logprob`, `summarize_ablation_comparison`. Also `CLASS_PROXY_WORDS`/`single_token_candidates` from Stage 1 and `FORCED_CHOICE_PROMPT_TEMPLATE` from Stage 2, exactly as Stage 3a does.

**What's different from Stage 3a:** only two constants and the output path.
- `IMAGES_PER_CLASS = 12` (was 3) — the direct fix for the small-sample concern; this is the knob that most directly determines whether "stable across images" means something real.
- `STABILITY_MIN_IMAGES = 8` (was 2) — keeps the same 2/3 proportion as Stage 3a's 2-of-3 bar, scaled to 12 images, rather than loosening the bar by accident.
- `NEURON_ATTRIBUTION_LAYERS` stays the same 6 layers (`[4, 10, 16, 22, 28, 34]`) — deliberately NOT widened this round, to isolate the effect of sample size alone without also changing layer coverage; a denser layer sweep is a reasonable future follow-up but a different question from "is 3 images too few," and combining both changes here would make it impossible to tell which one caused any difference in the results.
- `RANDOM_SEED = 1` (was 0) — an independent draw of control neurons from Stage 3a's, so Stage 3c's control comparison isn't literally replaying Stage 3a's own random choices.

No new logic, no new pure functions — `main()` is structurally the same orchestration as Stage 3a's, just reading these constants and writing to a different output path (`stage3c-expanded-neuron-attribution-summary.json`). The one thing worth a regression test: `_final_position` is copy-pasted (per this project's underscore-import convention) from Stage 3a, and that exact position — `pre_generation`, not `final_user` — has been the source of a real bug twice already in this project (Stage 2e and Stage 3a itself), so a third copy-paste of the same line deserves its own guard, not an assumption that copying it correctly once means it stays correct.

**Estimated scale:** Phase 1 (the expensive, backward-pass-heavy part) scales roughly linearly with images: 4x the images Stage 3a used, on the same 6 layers and 6 classes, against the same baseline of "a bit over 2 hours" for 3 images — expect somewhere in the 7–9 hour range, which is why this one is the overnight run, not the one Alex watches.

### What Stage 3b and Stage 3c are NOT testing (explicitly out of scope)

Neither stage touches: damage-region localization against CarDD's bounding-box annotations, model pruning, fairness/vehicle-color checks, or a denser layer sweep. All remain real future directions, noted here only so a reader doesn't mistake their absence for an oversight.

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- Never modify `stage1_jlens_pilot.py`, `stage2_lens_swap.py`, or `stage3a_neuron_attribution.py` — only import from them.
- Never import underscore-prefixed names across modules (e.g. `_generate`, `_TORCH_DTYPES`, `_final_position`) — redefine them locally in each new stage file, matching every prior stage's established convention.
- `CARDD_ROOT` must be set via the environment variable, never hardcoded into `dev-alex.toml`.
- Full verification loop before every commit: `uv run ruff format`, `uv run ruff check members/alex_wu/`, `uv run mypy src <changed file>`, `uv run pytest members/alex_wu/tests -q` plus the shared `tests/`, `uv run python scripts/check_tracked_files.py`.
- Git commit messages on this branch must NEVER include a "Co-Authored-By: Claude" trailer.
- Results JSONs land in `members/alex_wu/experiments/results/` (already git-excluded).
- GPU-dependent primitives (`ablate_neurons_logits`, both `main()`s) cannot be run or verified in this session — Colab-only. Structural checks (ruff, mypy) plus careful manual code-reading against `Qwen2MLP.forward` (already quoted in Stage 3a's plan) are what those tasks rely on; say so plainly in each task's completion notes rather than claiming a verification that didn't happen.
- Stage 3b depends on a file Alex must manually place on the Colab instance (Stage 3a's results JSON) — this is a real, user-facing precondition, not an implementation detail to hide; `main()` must fail with a clear, actionable message if it's missing.

## Review Focus

- **Stage 3a's JSON has an empty `stable_neurons` list for some (class, layer) cell** (a real, already-observed outcome in Stage 3a's own saved data for cells where no neuron met the 2-of-3 bar) — `extract_neuron_sets` must return `([], [])`, and Stage 3b's `main()` must skip that cell with a printed reason, not crash on an empty-tensor ablation. Covered by Task 1's tests and Task 3's skip logic.
- **Stage 3a's results JSON is missing from the expected Colab path** — `main()` must raise a clear `SystemExit` naming the exact path Alex needs to upload to, not a bare `FileNotFoundError`. Covered by Task 3.
- **Fewer than 10 new (non-Stage-3a) eligible images exist for some class** — `main()` must proceed with however many are available and print a clear count mismatch, matching Stage 3a's own established handling of this exact situation. Covered by Task 3.
- **Fewer than 12 eligible images exist for some class in Stage 3c** — same handling, reusing Stage 3a's own precedent almost verbatim. Covered by Task 4.
- **The `_final_position` copy-paste regresses to `final_user` again** — a real bug pattern that has already hit this project twice (Stage 2e, Stage 3a); Stage 3c's copy of this one-line function gets its own regression test rather than trusting a third manual copy-paste. Covered by Task 4.

---

### Task 1: `extract_neuron_sets` — read Stage 3a's saved results back out

**Files:**
- Create: `members/alex_wu/experiments/stage3b_cross_class_ablation.py`
- Test: `members/alex_wu/tests/test_stage3b_cross_class_ablation.py`

**Interfaces:**
- Produces: `extract_neuron_sets(summary: dict[str, Any], cls: str, layer: int) -> tuple[list[int], list[int]]` (pure, tested here). Consumed by Task 3's `main()`.

- [ ] **Step 1: Write the failing tests**

```python
from members.alex_wu.experiments.stage3b_cross_class_ablation import extract_neuron_sets


def test_extract_neuron_sets_returns_stable_and_control_neurons() -> None:
    summary = {
        "crack": {
            "10": {"stable_neurons": [1, 2, 3], "control_neurons": [4, 5, 6]},
        }
    }
    stable, control = extract_neuron_sets(summary, "crack", 10)
    assert stable == [1, 2, 3]
    assert control == [4, 5, 6]


def test_extract_neuron_sets_returns_empty_lists_for_missing_class() -> None:
    stable, control = extract_neuron_sets({}, "crack", 10)
    assert stable == []
    assert control == []


def test_extract_neuron_sets_returns_empty_lists_when_stable_neurons_was_empty() -> None:
    summary = {"crack": {"10": {"stable_neurons": [], "control_neurons": []}}}
    stable, control = extract_neuron_sets(summary, "crack", 10)
    assert stable == []
    assert control == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage3b_cross_class_ablation.py -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError: cannot import name 'extract_neuron_sets'` — the module doesn't exist yet.

- [ ] **Step 3: Write `stage3b_cross_class_ablation.py` with `extract_neuron_sets`**

```python
"""Stage 3b: cross-class ablation. Tests whether neurons identified as
"stable" for one damage class in Stage 3a also causally affect OTHER
classes' probabilities when ablated -- the follow-up to a real finding
from Stage 3a's own results: several neurons showed up as "stable" for
nearly every one of the 6 classes independently, suggesting a possible
shared/generic damage signal rather than 6 separate class-specific
circuits. Reuses Stage 3a's tested primitives without modifying them.
Runs on Colab.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    NEURON_ATTRIBUTION_LAYERS,
    summarize_ablation_comparison,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    QwenArchitecture,
    gradient_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, so redefined here --
# same convention every prior stage in this project already follows).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

STAGE3A_IMAGES_PER_CLASS = 3  # must match stage3a_neuron_attribution.IMAGES_PER_CLASS,
# so Stage 3b's "new" images never overlap the ones Stage 3a already used.
NEW_IMAGES_PER_CLASS = 10
SUMMARY_INPUT_PATH = Path(__file__).parent / "results" / "stage3a-neuron-attribution-summary.json"
SUMMARY_OUTPUT_PATH = (
    Path(__file__).parent / "results" / "stage3b-cross-class-ablation-summary.json"
)


def extract_neuron_sets(
    summary: dict[str, Any], cls: str, layer: int
) -> tuple[list[int], list[int]]:
    """The (stable_neurons, control_neurons) index lists Stage 3a already
    found for (cls, layer), read back out of its saved summary JSON -- layer
    is looked up by its string form, matching json.dump's own
    key-stringification of the int layer numbers Stage 3a used. Returns
    ([], []) if the class or layer is missing, or if Stage 3a found no
    stable neurons for that cell (both real, valid outcomes, not errors --
    Stage 3a's own saved data already contains some empty cells).
    """
    class_entry = summary.get(cls, {})
    layer_entry = class_entry.get(str(layer), {})
    return (
        list(layer_entry.get("stable_neurons", [])),
        list(layer_entry.get("control_neurons", [])),
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage3b_cross_class_ablation.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage3b_cross_class_ablation.py members/alex_wu/tests/test_stage3b_cross_class_ablation.py
git commit -m "feat(alex-wu): stage 3b - extract_neuron_sets reads stage 3a's saved stable/control neurons"
```

---

### Task 2: `ablate_neurons_logits` — one ablated forward pass, read out for every class

**Files:**
- Modify: `members/alex_wu/experiments/stage3b_cross_class_ablation.py`

**Interfaces:**
- Consumes: nothing new from Task 1.
- Produces: `ablate_neurons_logits(model: nn.Module, prepared: PreparedQwenInput, architecture: QwenArchitecture, *, layer: int, neuron_indices: list[int], final_position: int, device: torch.device) -> Tensor` (GPU-dependent, returns the full `[vocab_size]` logits vector, not locally run — manual code review only). Consumed by Task 3's `main()`.

- [ ] **Step 1: Add the implementation (no new pure test — GPU-dependent, same precedent as Stage 3a's `ablate_neurons_logprob`)**

```python
def ablate_neurons_logits(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    neuron_indices: list[int],
    final_position: int,
    device: torch.device,
) -> Tensor:
    """The full logits vector at `final_position`, after zeroing
    `neuron_indices` in `layer`'s MLP activation across the whole sequence --
    the same ablation stage3a_neuron_attribution.ablate_neurons_logprob
    performs, but returning the whole vocabulary distribution instead of one
    token's log-probability, so a single ablated forward pass can be read
    out for several different target classes at once (this stage's whole
    point: checking whether one class's neurons move OTHER classes'
    probabilities too, not just their own). An empty `neuron_indices` list
    ablates nothing -- indexing a tensor's last dimension with an empty
    index tensor is a documented no-op in PyTorch, so this same function
    also serves as the "no ablation" baseline read when called with `[]`.
    """
    mlp = cast(nn.Module, architecture.decoder_blocks[layer].mlp)
    down_proj = cast(nn.Module, mlp.down_proj)
    index_tensor = torch.tensor(neuron_indices, dtype=torch.long)

    def zero_neurons(_module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        ablated = args[0].clone()
        ablated[..., index_tensor] = 0.0
        return (ablated, *args[1:])

    handle = down_proj.register_forward_pre_hook(zero_neurons)
    try:
        with torch.enable_grad():
            logits = gradient_logits(model, prepared, device=device)
    finally:
        handle.remove()
    return logits[0, final_position].detach().float().cpu()
```

- [ ] **Step 2: Manually verify against `Qwen2MLP.forward` and against Stage 3a's `ablate_neurons_logprob`**

This is a code-reading check, not a run (no GPU in this session for this stage). Confirm `args[0]` in the forward-pre-hook on `down_proj` is the same `[batch, seq, 11008]` neuron-activation tensor Stage 3a's `ablate_neurons_logprob` hooks (the two functions' hook bodies should be near-identical, differing only in what's returned afterward: Stage 3a indexes one `target_token_id`'s log-probability, this one returns the raw logits vector before any indexing). Confirm `torch.enable_grad()` (not `torch.no_grad()`) is used, matching Stage 3a's own established correction for `gradient_logits`'s grad-context requirement. Record this confirmation in the ledger as a one-line note, since it cannot be verified by execution in this session.

- [ ] **Step 3: Run the full local test suite to confirm nothing else broke**

Run: `uv run pytest members/alex_wu/tests/test_stage3b_cross_class_ablation.py -v`
Expected: 3 passed (unchanged from Task 1 — this task added no new pure tests).

- [ ] **Step 4: Commit**

```bash
git add members/alex_wu/experiments/stage3b_cross_class_ablation.py
git commit -m "feat(alex-wu): stage 3b - ablate_neurons_logits reads all classes from one ablated pass"
```

---

### Task 3: Stage 3b `main()` — cross-class ablation over 60 pooled images

**Files:**
- Modify: `members/alex_wu/experiments/stage3b_cross_class_ablation.py`

**Interfaces:**
- Consumes: `extract_neuron_sets` (Task 1), `ablate_neurons_logits` (Task 2), `summarize_ablation_comparison` and `NEURON_ATTRIBUTION_LAYERS` (imported from Stage 3a).
- Produces: nothing further consumes `main()` — it is the entrypoint.

- [ ] **Step 1: Add `main()`**

```python
def _final_position(prepared: PreparedQwenInput) -> int:
    """The position whose logits predict the forced-choice answer's first
    token -- `positions.pre_generation`, NOT `positions.final_user`. Same
    convention, same reasoning, as stage3a_neuron_attribution._final_position
    (redefined locally per this project's underscore-import convention).
    """
    return int(prepared.positions.pre_generation[0].item())


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit(
            "set CARDD_ROOT before running the stage 3b cross-class ablation experiment"
        )
    cardd_root = Path(config.paths.cardd_root)

    if not SUMMARY_INPUT_PATH.exists():
        raise SystemExit(
            f"stage 3b needs stage 3a's results JSON at {SUMMARY_INPUT_PATH} -- "
            "upload your downloaded stage3a-neuron-attribution-summary.json to that "
            "exact path on this Colab instance before running stage 3b"
        )
    with SUMMARY_INPUT_PATH.open() as file:
        stage3a_summary = json.load(file)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words)
    target_token_ids = {
        cls: candidates[word] for cls, word in CLASS_PROXY_WORDS.items() if word in candidates
    }
    for cls, word in CLASS_PROXY_WORDS.items():
        if word not in candidates:
            print(
                f"##### {cls}: proxy word {word!r} is not single-token, dropping as a target class #####"
            )

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    # Pool NEW test images across every class -- the whole point of the
    # cross-class test is to see whether ablating one class's neurons moves
    # OTHER classes' probabilities, so every image is scored against all 6
    # target classes regardless of the image's own true label.
    test_images = []
    for cls in CLASS_PROXY_WORDS:
        class_images = [
            image for image in split.images if image.eligible and image.labels == (cls,)
        ][STAGE3A_IMAGES_PER_CLASS : STAGE3A_IMAGES_PER_CLASS + NEW_IMAGES_PER_CLASS]
        if len(class_images) < NEW_IMAGES_PER_CLASS:
            print(
                f"##### {cls}: only found {len(class_images)} new eligible images "
                f"(wanted {NEW_IMAGES_PER_CLASS}) -- proceeding with what's available #####"
            )
        test_images.extend(class_images)
    print(f"##### pooled {len(test_images)} test images across all classes #####")

    prepared_per_image = []
    for image in test_images:
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
        final_position = _final_position(prepared)
        with torch.enable_grad():
            baseline_logits = gradient_logits(model, prepared, device=device)
        baseline_log_probs = (
            F.log_softmax(baseline_logits[0, final_position].float(), dim=-1).detach().cpu()
        )
        prepared_per_image.append((image, prepared, final_position, baseline_log_probs))

    results: dict[str, object] = {}

    for layer in NEURON_ATTRIBUTION_LAYERS:
        layer_results: dict[str, object] = {}

        for source_cls in CLASS_PROXY_WORDS:
            stable, control = extract_neuron_sets(stage3a_summary, source_cls, layer)
            if not stable:
                print(
                    f"##### layer {layer} source={source_cls!r}: no stable neurons in "
                    "stage 3a's data, skipping #####"
                )
                continue

            stable_drops: dict[str, list[float]] = {cls: [] for cls in target_token_ids}
            control_drops: dict[str, list[float]] = {cls: [] for cls in target_token_ids}

            for image, prepared, final_position, baseline_log_probs in prepared_per_image:
                stable_logits = ablate_neurons_logits(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=stable,
                    final_position=final_position,
                    device=device,
                )
                stable_log_probs = F.log_softmax(stable_logits, dim=-1)

                control_logits = ablate_neurons_logits(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=control,
                    final_position=final_position,
                    device=device,
                )
                control_log_probs = F.log_softmax(control_logits, dim=-1)

                for target_cls, target_token_id in target_token_ids.items():
                    baseline_lp = float(baseline_log_probs[target_token_id].item())
                    stable_drops[target_cls].append(
                        baseline_lp - float(stable_log_probs[target_token_id].item())
                    )
                    control_drops[target_cls].append(
                        baseline_lp - float(control_log_probs[target_token_id].item())
                    )

            target_summaries: dict[str, object] = {}
            for target_cls in target_token_ids:
                comparison = summarize_ablation_comparison(
                    0.0, stable_drops[target_cls], control_drops[target_cls]
                )
                target_summaries[target_cls] = {**comparison, "n_images": len(prepared_per_image)}
                print(
                    f"  layer {layer} source={source_cls!r} target={target_cls!r}: "
                    f"stable-control={comparison['stable_minus_control']:.4f}"
                )

            layer_results[source_cls] = {
                "stable_neurons": stable,
                "control_neurons": control,
                "targets": target_summaries,
            }

        results[str(layer)] = layer_results

    SUMMARY_OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with SUMMARY_OUTPUT_PATH.open("w") as file:
        json.dump(results, file, indent=2, sort_keys=True)
    print(f"wrote summary to {SUMMARY_OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run structural verification (no GPU execution — Colab-only stage)**

Run: `uv run ruff format members/alex_wu/experiments/stage3b_cross_class_ablation.py members/alex_wu/tests/test_stage3b_cross_class_ablation.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage3b_cross_class_ablation.py && uv run pytest members/alex_wu/tests -q && uv run pytest tests -q && uv run python scripts/check_tracked_files.py`
Expected: ruff clean, mypy clean, all pytest suites pass (3 from Task 1, unchanged), tracked-files check passes.

- [ ] **Step 3: Commit**

```bash
git add members/alex_wu/experiments/stage3b_cross_class_ablation.py
git commit -m "feat(alex-wu): stage 3b - main() ablates each class's neurons and reads all 6 classes' probabilities"
```

---

### Task 4: Stage 3c `main()` — Stage 3a's method at 4x the images

**Files:**
- Create: `members/alex_wu/experiments/stage3c_expanded_attribution.py`
- Test: `members/alex_wu/tests/test_stage3c_expanded_attribution.py`

**Interfaces:**
- Consumes: `TOP_K`, `NEURON_ATTRIBUTION_LAYERS`, `neuron_gradients`, `top_k_neuron_indices`, `stable_neurons_across_images`, `select_random_control_neurons`, `ablate_neurons_logprob`, `summarize_ablation_comparison` — all imported unmodified from `stage3a_neuron_attribution`.
- Produces: nothing further consumes `main()` — it is the entrypoint.

- [ ] **Step 1: Write the failing regression test for `_final_position`**

```python
import torch

from members.alex_wu.experiments.stage3c_expanded_attribution import _final_position
from vlm_jspace.models.qwen_vl import PreparedQwenInput, QwenSequencePositions


def _positions_with_distinct_final_user_and_pre_generation() -> QwenSequencePositions:
    # Same fixture as stage3a's own regression test for this exact bug
    # pattern -- seq_len=10, user_text True for 0-4 (final_user=4),
    # assistant_prefix True for 5-7 (pre_generation=7).
    seq_len = 10
    user_text = torch.zeros((1, seq_len), dtype=torch.bool)
    user_text[0, 0:5] = True
    assistant_prefix = torch.zeros((1, seq_len), dtype=torch.bool)
    assistant_prefix[0, 5:8] = True
    other = torch.zeros((1, seq_len), dtype=torch.bool)
    return QwenSequencePositions(
        image=other.clone(),
        user_text=user_text,
        assistant_prefix=assistant_prefix,
        response=other.clone(),
        padding=other.clone(),
        special=other.clone(),
    )


def test_final_position_reads_pre_generation_not_final_user() -> None:
    positions = _positions_with_distinct_final_user_and_pre_generation()
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.zeros((1, 10), dtype=torch.long),
            "attention_mask": torch.ones((1, 10), dtype=torch.long),
        },
        positions=positions,
    )
    assert _final_position(prepared) == 7
    assert _final_position(prepared) != int(positions.final_user[0].item())
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest members/alex_wu/tests/test_stage3c_expanded_attribution.py -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError: cannot import name '_final_position'` — the module doesn't exist yet.

- [ ] **Step 3: Write `stage3c_expanded_attribution.py`**

```python
"""Stage 3c: expanded-sample neuron attribution. The same two-phase method
as Stage 3a (gradient ranking, then ablation verification), rerun with a
much larger per-class image sample and a proportionally stricter stability
threshold -- Stage 3a's own real results showed some (class, layer) cells
with EVERY one of their top-20 gradient-ranked neurons surviving the
"stable" filter, a plausible sign that 3 images and a 2-of-3 threshold were
too permissive to tell a real class-specific signal apart from neurons
whose gradient is just generically large. Reuses Stage 3a's tested
primitives without modifying them. Intended to run overnight on Colab,
unattended.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    NEURON_ATTRIBUTION_LAYERS,
    TOP_K,
    ablate_neurons_logprob,
    neuron_gradients,
    select_random_control_neurons,
    stable_neurons_across_images,
    summarize_ablation_comparison,
    top_k_neuron_indices,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    gradient_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, so redefined here --
# same convention every prior stage in this project already follows).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

IMAGES_PER_CLASS = 12  # 4x stage3a's 3 -- the direct fix for the small-sample concern
STABILITY_MIN_IMAGES = 8  # same 2/3 proportion as stage3a's 2-of-3, scaled to 12 images
RANDOM_SEED = 1  # different from stage3a's 0 -- an independent control draw


def _final_position(prepared: PreparedQwenInput) -> int:
    """The position whose logits predict the forced-choice answer's first
    token -- `positions.pre_generation`, NOT `positions.final_user`. Same
    convention, same reasoning, as stage3a_neuron_attribution._final_position
    (redefined locally per this project's underscore-import convention; this
    exact bug -- reading final_user instead of pre_generation -- has already
    recurred once across two prior stages, hence the dedicated test above).
    """
    return int(prepared.positions.pre_generation[0].item())


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit(
            "set CARDD_ROOT before running the stage 3c expanded attribution experiment"
        )
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words)
    for cls, word in CLASS_PROXY_WORDS.items():
        if word not in candidates:
            print(f"##### {cls}: proxy word {word!r} is not single-token, skipping #####")

    rng = random.Random(RANDOM_SEED)
    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    summary: dict[str, object] = {}

    for cls, word in CLASS_PROXY_WORDS.items():
        if word not in candidates:
            continue
        target_token_id = candidates[word]
        class_images = [
            image for image in split.images if image.eligible and image.labels == (cls,)
        ][:IMAGES_PER_CLASS]
        if len(class_images) < IMAGES_PER_CLASS:
            print(
                f"##### {cls}: only found {len(class_images)} single-label eligible images "
                f"(wanted {IMAGES_PER_CLASS}) -- proceeding with what's available #####"
            )
        if not class_images:
            print(f"##### {cls}: no eligible images found, skipping class entirely #####")
            continue

        print(f"##### class={cls!r}: {len(class_images)} images #####")
        prepared_per_image = []
        for image in class_images:
            pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
            prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
            final_position = _final_position(prepared)
            prepared_per_image.append((image, prepared, final_position))

        class_summary: dict[str, object] = {}
        for layer in NEURON_ATTRIBUTION_LAYERS:
            per_image_top_k: list[list[int]] = []
            for image, prepared, final_position in prepared_per_image:
                with torch.enable_grad():
                    gradients = neuron_gradients(
                        model,
                        prepared,
                        architecture,
                        layer=layer,
                        target_token_id=target_token_id,
                        final_position=final_position,
                        device=device,
                    )
                top_k = top_k_neuron_indices(gradients, TOP_K)
                per_image_top_k.append(top_k)
                print(f"  layer {layer} image={image.identity}: top-{TOP_K} neurons = {top_k}")

            stable = stable_neurons_across_images(per_image_top_k, min_images=STABILITY_MIN_IMAGES)
            print(f"  layer {layer}: {len(stable)} stable neurons = {stable}")

            if not stable:
                class_summary[str(layer)] = {
                    "stable_neurons": [],
                    "summary": summarize_ablation_comparison(0.0, [], []),
                }
                continue

            control = select_random_control_neurons(
                exclude=stable,
                intermediate_size=11008,
                count=len(stable),
                rng=rng,
            )

            image, prepared, final_position = prepared_per_image[0]
            with torch.enable_grad():
                baseline_logits = gradient_logits(model, prepared, device=device)
            baseline_logprob = float(
                F.log_softmax(baseline_logits[0, final_position].float(), dim=-1)[
                    target_token_id
                ].item()
            )

            stable_drops = []
            for neuron in stable:
                ablated = ablate_neurons_logprob(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=[neuron],
                    target_token_id=target_token_id,
                    final_position=final_position,
                    device=device,
                )
                stable_drops.append(baseline_logprob - ablated)

            control_drops = []
            for neuron in control:
                ablated = ablate_neurons_logprob(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=[neuron],
                    target_token_id=target_token_id,
                    final_position=final_position,
                    device=device,
                )
                control_drops.append(baseline_logprob - ablated)

            comparison = summarize_ablation_comparison(
                baseline_logprob, stable_drops, control_drops
            )
            print(
                f"  layer {layer}: mean stable drop={comparison['mean_stable_drop']:.4f} "
                f"mean control drop={comparison['mean_control_drop']:.4f} "
                f"(stable - control = {comparison['stable_minus_control']:.4f})"
            )

            class_summary[str(layer)] = {
                "stable_neurons": stable,
                "control_neurons": control,
                "baseline_logprob": baseline_logprob,
                "stable_drops": stable_drops,
                "control_drops": control_drops,
                "summary": comparison,
            }
        summary[cls] = class_summary

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage3c-expanded-neuron-attribution-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest members/alex_wu/tests/test_stage3c_expanded_attribution.py -v`
Expected: 1 passed.

- [ ] **Step 5: Run structural verification (no GPU execution — Colab-only stage)**

Run: `uv run ruff format members/alex_wu/experiments/stage3c_expanded_attribution.py members/alex_wu/tests/test_stage3c_expanded_attribution.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage3c_expanded_attribution.py && uv run pytest members/alex_wu/tests -q && uv run pytest tests -q && uv run python scripts/check_tracked_files.py`
Expected: ruff clean, mypy clean, all pytest suites pass (1 new + existing counts), tracked-files check passes.

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage3c_expanded_attribution.py members/alex_wu/tests/test_stage3c_expanded_attribution.py
git commit -m "feat(alex-wu): stage 3c - main() reruns stage 3a's method at 4x the images per class"
```

- [ ] **Step 7: Push and hand off to Alex for the real Colab runs**

```bash
git push origin alex-wu
```

Tell Alex, in order:
1. On Colab: `!git pull origin alex-wu`.
2. Upload her already-downloaded `stage3a-neuron-attribution-summary.json` to `members/alex_wu/experiments/results/stage3a-neuron-attribution-summary.json` on the Colab instance (e.g. via the Colab file browser, or `google.colab.files.upload()` followed by moving the file to that exact path) — Stage 3b will refuse to run without it, with a message naming the path.
3. Run Stage 3b first: `!uv run python -m members.alex_wu.experiments.stage3b_cross_class_ablation`. Estimated ~2–2.5 hours (forward-only, no backward pass — cheap per step despite the larger image count).
4. Once Stage 3b finishes and its results download, start Stage 3c before bed: `!uv run python -m members.alex_wu.experiments.stage3c_expanded_attribution`. Estimated ~7–9 hours (reruns Phase 1's gradient ranking — the expensive part — at 4x the images), meant to run unattended overnight.
5. Bring back the real console output and both result JSONs (`stage3b-cross-class-ablation-summary.json`, `stage3c-expanded-neuron-attribution-summary.json`) — do NOT fabricate what the cross-class drops or the larger-sample stable sets turn out to be; this plan's Outcome section (added after the real runs) must come from those actual runs.

---

## Self-Review

**1. Spec coverage.** Stage 3b: JSON loading + missing-file error → Task 3. `extract_neuron_sets` → Task 1. `ablate_neurons_logits` → Task 2. Pooled cross-class ablation loop + output shape → Task 3. Stage 3c: larger constants, stricter stability bar, independent seed → Task 4. `_final_position` regression test → Task 4. Colab execution order (3b before 3c, upload step) → Task 4 Step 7. All covered.

**2. Placeholder scan.** No "TBD"/"implement later" language; every step has complete, literal code including both full `main()` bodies. Checked.

**3. Type consistency.** `extract_neuron_sets(summary: dict[str, Any], cls: str, layer: int) -> tuple[list[int], list[int]]` (Task 1) matches its call site in Task 3's `main()` (`extract_neuron_sets(stage3a_summary, source_cls, layer)`, unpacked into `stable, control`). `ablate_neurons_logits(..., neuron_indices: list[int], final_position: int, device: torch.device) -> Tensor` (Task 2) matches its two call sites in Task 3 (`neuron_indices=stable` and `neuron_indices=control`, both already `list[int]` from `extract_neuron_sets`). `summarize_ablation_comparison`, `NEURON_ATTRIBUTION_LAYERS`, `TOP_K`, `neuron_gradients`, `top_k_neuron_indices`, `stable_neurons_across_images`, `select_random_control_neurons`, `ablate_neurons_logprob` are all imported from Stage 3a verbatim with no signature changes, and Task 4's `main()` calls each exactly as Stage 3a's own `main()` already does (confirmed against Stage 3a's committed source). `_final_position(prepared: PreparedQwenInput) -> int` (Task 4) matches the regression test's fixture and assertion. Checked, consistent.

**4. Review Focus.** All five listed failure modes (empty stable-neuron cell, missing input JSON, too-few new images for Stage 3b, too-few images for Stage 3c, `_final_position` regression) have an owning task and either a direct test or documented skip/error behavior. None left uncovered.

---

## Outcome

*(Left for after the real Colab runs. Do not fill in with fabricated numbers — record Stage 3b's real per-(layer, source, target) `stable_minus_control` values, especially the off-diagonal cells (source ≠ target), and Stage 3c's real stable-neuron sets at 12 images/8-of-12 compared against Stage 3a's original 3-image/2-of-3 sets for the same (class, layer) cells. State plainly whether the "shared/generic neuron" pattern from Stage 3a's local reanalysis held up under both follow-ups, or whether either experiment complicated or reversed that reading.)*
