# Stage 4a: Damage-Region Localization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For each of CarDD's 6 damage classes, test whether the MLP neurons already found causally important in stage3f actually respond to the real spatial location of the damage, by comparing how much masking the real annotated damage region moves each neuron's activation against masking a random same-size region elsewhere in the photo.

**Architecture:** A new, self-contained experiment stage (`stage4a_damage_localization.py`), following this project's one-file-per-stage convention. Reuses stage3f's already-computed neuron lists (no new neuron discovery), CarDD's existing bounding-box data (`src/vlm_jspace/data/cardd.py`), and the project's existing forward-hook pattern on `down_proj` — but this hook only *reads* a neuron's activation, it never zeroes or backprops through it, which is new machinery this stage adds. Four pure, GPU-free functions (masking, random control-region placement, per-neuron delta computation, class-level aggregation) carry all the logic that can be TDD'd without a model; one GPU-touching function reads neuron activations from a real forward pass (no automated test, same as every prior stage's GPU-touching primitives — see Review Focus); `main()` orchestrates per class per image.

**Tech Stack:** Python, PyTorch, PIL (for region masking), the project's existing `vlm_jspace` model/data adapters, `uv`/`pytest`/`ruff` (same as every prior stage).

**Spec:** This document's own "Experimental Design" section below — per this project's established, repeatedly-confirmed convention, no separate spec file is written.

## Experimental Design

**Question:** are stage3f's per-class, layer-34 "stable" neurons spatially grounded — do they respond to the real damage location specifically, or would masking any region of the photo move them just as much?

**Method, per class:**
1. Take up to 5 single-label, eligible CarDD validation images of that class that have at least one annotated region whose category matches the class (mirrors every prior stage's `image.labels == (cls,)` filter).
2. For each image, using that class's stage3f stable neurons at layer 34:
   - Read each neuron's raw activation at the model's answer position (the position right after the forced-choice prompt ends, before any answer token — see Task 4's note on why this position is independent of which class/tokens are being tested) on the **original** image. This is the baseline.
   - Build a **real-masked** image: fill the real annotated bounding box with flat mid-gray `(128, 128, 128)` (a deliberate choice — flat gray avoids a masked region that could itself look like a specific kind of damage, e.g. pure white resembling glass or pure black resembling a tire; this is this plan's own convention, not a claim from the literature). Read each neuron's activation again.
   - Build a **control-masked** image: fill a same-size region at a random, non-overlapping position elsewhere in the same image with the same gray. Read each neuron's activation again.
   - Per neuron: `real_region_delta = |activation_real_masked − activation_baseline|`, `control_region_delta = |activation_control_masked − activation_baseline|`.
3. Aggregate across all (image, neuron) pairs for the class: mean `real_region_delta` vs mean `control_region_delta` (mirrors `stage3a_neuron_attribution.summarize_ablation_comparison`'s existing shape — a mean-difference comparison, not a new statistic). A positive `real_minus_control` is the causal signal this experiment exists to find.

**Scale (deliberately a lightweight first pass, matching this project's established principle from the original stage3 brainstorming):** 6 classes × 5 images × 3 forward passes (baseline, real-masked, control-masked) per image = 90 forward passes total. All neurons for an image share those 3 forward passes (one hook read captures every requested neuron at once, same principle as `joint_neuron_gradients` reading the full 11,008-dim tensor in one pass).

**Layer scope:** layer 34 only. Extending to the other 5 verified layers (4, 10, 16, 22, 28) is a natural, cheap follow-up once this pilot's method is confirmed to produce interpretable signal — out of scope here.

**Output:** `members/alex_wu/experiments/results/stage4a-damage-localization-summary.json`, one entry per class, each holding: the images used (`image.identity`, the real bbox, the control bbox — per-image identity is recorded explicitly this time; stage3f's own output did not record which images it used, a gap documented in `members/alex_wu/private/2026-10-19-neuron-attribution-method-handoff.md`, and this stage should not repeat it), per-neuron per-image deltas, and the class-level aggregate comparison.

## Global Constraints

- Never modify `src/vlm_jspace/**`, `pyproject.toml`, `docs/**` (other than this plan file), `tests/**`, or any earlier `members/alex_wu/experiments/stageN*.py` file — only add new files.
- Never import underscore-prefixed names across modules — redefine locally in the new stage file (e.g. `_TORCH_DTYPES`). `extend_prepared_input` in `stage2e_multi_token_target.py` is NOT underscore-prefixed and is not needed by this stage anyway (see Task 4).
- One random control-region draw per image (not multiple draws averaged) — matches how stage3a/3f's own Phase 2 draws one random neuron-control set per (class, layer) rather than multiple. Naming this plainly as a known limitation, not silently picking the more rigorous option without saying so, matches this project's own established norm (see the handoff doc referenced above).
- No separate spec doc.

## Review Focus

- **No eligible images for a class** (e.g. a class with zero single-label images that also have a matching region): `main()` must skip the class with a clear log line, not crash — mirrors stage3f's own `if not class_images: ... continue` handling.
- **A region too large for its image to place a non-overlapping control** (the real bbox covers most of the frame): `select_random_control_region` must raise a clear, typed error after `max_attempts`, not hang or silently return an overlapping region.
- **A class's neuron list is empty or missing from the loaded `load_merged_neuron_lists()` data** (e.g. stage3f found zero stable neurons for a (class, layer) cell): skip with a log line, same shape as the "no eligible images" case, not a `KeyError`.
- **Control region partially off-canvas**: the random placement must keep the control region's `x + w <= image_width` and `y + h <= image_height`, not just `x >= 0`/`y >= 0` — an off-by-one here silently masks the wrong area instead of erroring.
- **Zero-valued baseline activation** (a neuron that happens to read exactly 0.0 at the baseline): `compute_region_deltas` uses absolute difference, not a relative/percentage change, specifically so this never divides by zero — worth a test pinning this, since a future reader might "simplify" it into a relative measure.

---

## Task 1: Region masking

**Files:**
- Create: `members/alex_wu/experiments/stage4a_damage_localization.py`
- Test: `members/alex_wu/tests/test_stage4a_damage_localization.py`

**Interfaces:**
- Produces: `mask_region(image: Image.Image, bbox_xywh: tuple[float, float, float, float], fill: tuple[int, int, int] = (128, 128, 128)) -> Image.Image` — returns a **new** image (does not mutate `image`); fills the rectangle `[x, y, x+w, y+h)` with `fill`.

- [ ] **Step 1: Write the failing tests**

```python
from PIL import Image
from members.alex_wu.experiments.stage4a_damage_localization import mask_region


def test_mask_region_fills_only_the_given_rectangle():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    masked = mask_region(image, (2.0, 3.0, 4.0, 2.0), fill=(128, 128, 128))
    assert masked.getpixel((3, 4)) == (128, 128, 128)  # inside the box
    assert masked.getpixel((0, 0)) == (255, 0, 0)  # outside the box, unchanged


def test_mask_region_does_not_mutate_the_input_image():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    mask_region(image, (0.0, 0.0, 5.0, 5.0))
    assert image.getpixel((1, 1)) == (255, 0, 0)


def test_mask_region_rounds_float_bbox_coordinates():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    masked = mask_region(image, (2.4, 2.6, 3.4, 3.6), fill=(0, 0, 0))
    assert masked.getpixel((3, 4)) == (0, 0, 0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage4a_damage_localization.py -v`
Expected: FAIL with "No module named ... stage4a_damage_localization" or "cannot import name 'mask_region'"

- [ ] **Step 3: Implement `mask_region` in `stage4a_damage_localization.py`**

`image.copy()`, then `PIL.ImageDraw.Draw(copy).rectangle([x, y, x+w, y+h], fill=fill)` using `round()` on each float coordinate. Module needs `from PIL import Image, ImageDraw` and `from __future__ import annotations`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage4a_damage_localization.py -v`
Expected: PASS (3/3)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage4a_damage_localization.py members/alex_wu/tests/test_stage4a_damage_localization.py
git commit -m "feat(alex-wu): stage 4a - region masking primitive"
```

---

## Task 2: Random non-overlapping control-region placement

**Files:**
- Modify: `members/alex_wu/experiments/stage4a_damage_localization.py`
- Test: `members/alex_wu/tests/test_stage4a_damage_localization.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: `select_random_control_region(*, image_width: int, image_height: int, region_size: tuple[float, float], exclude_bbox: tuple[float, float, float, float], rng: random.Random, max_attempts: int = 100) -> tuple[float, float, float, float]` — returns an `(x, y, w, h)` bbox of exactly `region_size`, fully inside `[0, image_width) x [0, image_height)`, not overlapping `exclude_bbox`. Raises `ValueError` if no valid placement is found within `max_attempts` tries.

- [ ] **Step 1: Write the failing tests**

```python
import random
import pytest
from members.alex_wu.experiments.stage4a_damage_localization import select_random_control_region


def _overlaps(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def test_select_random_control_region_matches_requested_size():
    rng = random.Random(0)
    region = select_random_control_region(
        image_width=100,
        image_height=100,
        region_size=(10.0, 20.0),
        exclude_bbox=(0.0, 0.0, 1.0, 1.0),
        rng=rng,
    )
    assert region[2:] == (10.0, 20.0)


def test_select_random_control_region_stays_inside_the_image():
    rng = random.Random(1)
    region = select_random_control_region(
        image_width=50,
        image_height=50,
        region_size=(15.0, 15.0),
        exclude_bbox=(0.0, 0.0, 1.0, 1.0),
        rng=rng,
    )
    x, y, w, h = region
    assert x >= 0 and y >= 0 and x + w <= 50 and y + h <= 50


def test_select_random_control_region_never_overlaps_the_excluded_bbox():
    rng = random.Random(2)
    exclude = (10.0, 10.0, 10.0, 10.0)
    for _ in range(50):
        region = select_random_control_region(
            image_width=40,
            image_height=40,
            region_size=(5.0, 5.0),
            exclude_bbox=exclude,
            rng=rng,
        )
        assert not _overlaps(region, exclude)


def test_select_random_control_region_is_deterministic_for_a_given_rng_seed():
    region_a = select_random_control_region(
        image_width=100,
        image_height=100,
        region_size=(10.0, 10.0),
        exclude_bbox=(0.0, 0.0, 1.0, 1.0),
        rng=random.Random(42),
    )
    region_b = select_random_control_region(
        image_width=100,
        image_height=100,
        region_size=(10.0, 10.0),
        exclude_bbox=(0.0, 0.0, 1.0, 1.0),
        rng=random.Random(42),
    )
    assert region_a == region_b


def test_select_random_control_region_raises_when_no_placement_fits():
    rng = random.Random(3)
    with pytest.raises(ValueError):
        select_random_control_region(
            image_width=20,
            image_height=20,
            region_size=(15.0, 15.0),
            exclude_bbox=(0.0, 0.0, 20.0, 20.0),
            rng=rng,
            max_attempts=10,
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage4a_damage_localization.py -v -k control_region`
Expected: FAIL with "cannot import name 'select_random_control_region'"

- [ ] **Step 3: Implement `select_random_control_region` in `stage4a_damage_localization.py`**

Loop up to `max_attempts` times: draw `x = rng.uniform(0, image_width - w)`, `y = rng.uniform(0, image_height - h)` (if `w > image_width` or `h > image_height`, raise `ValueError` immediately — the region can't fit at all, same failure mode as the overlap case); build the candidate bbox; if it does not overlap `exclude_bbox` (same `not (ax+aw<=bx or ...)` test as the tests above), return it. After `max_attempts` failed draws, raise `ValueError` naming `max_attempts`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage4a_damage_localization.py -v -k control_region`
Expected: PASS (5/5)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage4a_damage_localization.py members/alex_wu/tests/test_stage4a_damage_localization.py
git commit -m "feat(alex-wu): stage 4a - random non-overlapping control-region placement"
```

---

## Task 3: Per-neuron deltas and class-level aggregation

**Files:**
- Modify: `members/alex_wu/experiments/stage4a_damage_localization.py`
- Test: `members/alex_wu/tests/test_stage4a_damage_localization.py`

**Interfaces:**
- Consumes: nothing from Tasks 1-2.
- Produces:
  - `compute_region_deltas(baseline: dict[int, float], masked_real: dict[int, float], masked_control: dict[int, float]) -> dict[int, dict[str, float]]` — for each neuron key present in `baseline`, returns `{"real_region_delta": abs(masked_real[n] - baseline[n]), "control_region_delta": abs(masked_control[n] - baseline[n])}`.
  - `summarize_localization_comparison(real_deltas: list[float], control_deltas: list[float]) -> dict[str, float]` — `{"mean_real_region_delta": ..., "mean_control_region_delta": ..., "real_minus_control": ...}`, each mean `0.0` on an empty list (mirrors `stage3a_neuron_attribution.summarize_ablation_comparison`'s empty-list handling).

- [ ] **Step 1: Write the failing tests**

```python
from members.alex_wu.experiments.stage4a_damage_localization import (
    compute_region_deltas,
    summarize_localization_comparison,
)


def test_compute_region_deltas_uses_absolute_difference():
    deltas = compute_region_deltas(
        baseline={7: 0.5, 9: -0.2},
        masked_real={7: 0.8, 9: -0.9},
        masked_control={7: 0.5, 9: -0.3},
    )
    assert deltas[7] == {
        "real_region_delta": pytest.approx(0.3),
        "control_region_delta": pytest.approx(0.0),
    }
    assert deltas[9] == {
        "real_region_delta": pytest.approx(0.7),
        "control_region_delta": pytest.approx(0.1),
    }


def test_compute_region_deltas_handles_a_zero_baseline_without_dividing():
    deltas = compute_region_deltas(baseline={3: 0.0}, masked_real={3: 0.4}, masked_control={3: 0.0})
    assert deltas[3]["real_region_delta"] == pytest.approx(0.4)


def test_summarize_localization_comparison_computes_mean_and_gap():
    summary = summarize_localization_comparison(real_deltas=[0.4, 0.6], control_deltas=[0.1, 0.1])
    assert summary["mean_real_region_delta"] == pytest.approx(0.5)
    assert summary["mean_control_region_delta"] == pytest.approx(0.1)
    assert summary["real_minus_control"] == pytest.approx(0.4)


def test_summarize_localization_comparison_handles_empty_lists():
    summary = summarize_localization_comparison(real_deltas=[], control_deltas=[])
    assert summary == {
        "mean_real_region_delta": 0.0,
        "mean_control_region_delta": 0.0,
        "real_minus_control": 0.0,
    }
```

(add `import pytest` at the top of the test file if not already present from Task 2's `pytest.raises`)

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage4a_damage_localization.py -v -k "deltas or summarize"`
Expected: FAIL with "cannot import name 'compute_region_deltas'"

- [ ] **Step 3: Implement both functions in `stage4a_damage_localization.py`**

Direct dict/list comprehensions per the Produces block above; no edge case beyond what the tests pin.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage4a_damage_localization.py -v -k "deltas or summarize"`
Expected: PASS (4/4)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage4a_damage_localization.py members/alex_wu/tests/test_stage4a_damage_localization.py
git commit -m "feat(alex-wu): stage 4a - per-neuron deltas and class-level aggregation"
```

---

## Task 4: Reading a neuron's activation from a real forward pass

**Files:**
- Modify: `members/alex_wu/experiments/stage4a_damage_localization.py`

**Interfaces:**
- Consumes: `QwenArchitecture`, `PreparedQwenInput` from `vlm_jspace.models.qwen_vl` (same as every prior stage).
- Produces: `read_neuron_activations(model: nn.Module, prepared: PreparedQwenInput, architecture: QwenArchitecture, *, layer: int, neuron_indices: Sequence[int], device: torch.device) -> dict[int, float]`.

**Design note (no `target_token_ids` parameter — a deliberate difference from `joint_neuron_gradients`/`joint_ablate_neurons_logprob`):** this function reads an activation at the single position right after the forced-choice prompt ends (`prepared.model_inputs["input_ids"].shape[1] - 1`), *before* any answer token exists. Because the model is causal (a position's activations depend only on positions at or before it, never after), nothing teacher-forced onto later positions can change this one — so there is no need to extend the input with `target_token_ids` or iterate over a multi-token answer span the way the gradient/ablation functions do. The forced-choice prompt itself (not the specific class being tested) is what's held constant, matching how these neurons were originally characterized.

No automated test for this task — it needs a real model and real CarDD image, same as every GPU-touching primitive in stage3a/3e/3f (none of which have pytest coverage either; see Review Focus and `members/alex_wu/tests/test_stage3a_neuron_attribution.py` for the precedent of testing only the pure helpers). Verify it manually instead:

- [ ] **Step 1: Implement `read_neuron_activations` in `stage4a_damage_localization.py`**

```python
def read_neuron_activations(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    neuron_indices: Sequence[int],
    device: torch.device,
) -> dict[int, float]:
```

Register a `forward_pre_hook` on `architecture.decoder_blocks[layer].mlp.down_proj` that reads (does not modify) `args[0]` at `answer_position = prepared.model_inputs["input_ids"].shape[1] - 1`, for each index in `neuron_indices`, into a captured dict; run `model(**prepared.on(device))` under `torch.no_grad()`; remove the hook in a `finally`; return `{n: float(value) for n, value in captured.items()}`.

- [ ] **Step 2: Manually verify against a real image**

Run (adjust the image identity to any real validation-split crack image):
```bash
CARDD_ROOT=<your path> uv run python -c "
from pathlib import Path
import torch
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import PINNED_QWEN_3B, inspect_qwen_architecture, load_qwen_model, load_qwen_processor, prepare_qwen_input
from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage4a_damage_localization import read_neuron_activations
from PIL import Image

config = load_config(Path('members/alex_wu/experiments/dev-alex.toml'))
device = resolve_device(config.model.device)
processor = load_qwen_processor(PINNED_QWEN_3B)
model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=torch.bfloat16)
architecture = inspect_qwen_architecture(model)
split = load_cardd_split(config.paths.cardd_root, 'validation')
image_info = next(img for img in split.images if img.eligible and img.labels == ('crack',))
pil_image = Image.open(config.paths.cardd_root / image_info.relative_path).convert('RGB')
labels = ', '.join(f'\"{c}\"' for c in CLASS_PROXY_WORDS)
prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
result = read_neuron_activations(model, prepared, architecture, layer=34, neuron_indices=[0, 1, 2], device=device)
print(result)
"
```
Expected: a dict with exactly keys `{0, 1, 2}`, each a finite float (not NaN, not identical to each other by coincidence).

- [ ] **Step 3: Commit**

```bash
git add members/alex_wu/experiments/stage4a_damage_localization.py
git commit -m "feat(alex-wu): stage 4a - read a neuron's activation from a real forward pass"
```

---

## Task 5: Orchestration (`main`) and JSON output

**Files:**
- Modify: `members/alex_wu/experiments/stage4a_damage_localization.py`

**Interfaces:**
- Consumes: `mask_region` (Task 1), `select_random_control_region` (Task 2), `compute_region_deltas`/`summarize_localization_comparison` (Task 3), `read_neuron_activations` (Task 4); `load_merged_neuron_lists` from `members.alex_wu.private.scratch_neuron_heatmap_demo`; `FORCED_CHOICE_PROMPT_TEMPLATE` from `stage2_lens_swap`; `CLASS_PROXY_WORDS` from `stage1_jlens_pilot`; `resolve_device` from `stage0_cardd_baseline`; `load_config`, `load_cardd_split`, `PINNED_QWEN_3B`, `inspect_qwen_architecture`, `load_qwen_model`, `load_qwen_processor`, `prepare_qwen_input` from `vlm_jspace`.
- Produces: `main() -> int`, a `RESULTS_PATH` constant, module-level constants `LOCALIZATION_LAYER = 34`, `IMAGES_PER_CLASS = 5`.

No automated test (orchestration against a real model/dataset, same as every prior stage's `main()`).

- [ ] **Step 1: Implement module-level constants and `resolve_results_dir`/`RESULTS_PATH`**

```python
LOCALIZATION_LAYER = 34
IMAGES_PER_CLASS = 5
RANDOM_SEED = 0
```

`resolve_results_dir` mirrors `stage3f_corrected_neuron_attribution.resolve_results_dir` exactly (redefined locally per the underscore/self-containment convention — it is not underscore-prefixed there, but every stage so far keeps small infra helpers like this self-contained rather than importing them), reading a `STAGE4_RESULTS_DIR` environment variable instead of `STAGE3_RESULTS_DIR`. `RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / "stage4a-damage-localization-summary.json"`.

- [ ] **Step 2: Implement `main()`**

For each class in `CLASS_PROXY_WORDS` (or `TARGET_TOKEN_SEQUENCES.keys()` from `stage3f_corrected_neuron_attribution`, whichever the implementer finds already imported for the class list — both enumerate the same 6 classes):

1. Look up `neuron_data[cls][str(LOCALIZATION_LAYER)]["stable_neurons"]` from `load_merged_neuron_lists()`; if missing or empty, log `f"##### {cls}: no stable neurons at layer {LOCALIZATION_LAYER}, skipping #####"` and `continue` (Review Focus item 3).
2. Collect up to `IMAGES_PER_CLASS` images where `image.eligible and image.labels == (cls,) and any(r.category == cls for r in image.regions)`; if none, log and `continue` (Review Focus item 1).
3. For each image: open it, run the baseline/real-masked/control-masked forward passes as the Experimental Design section describes, using `select_random_control_region(image_width=image.width, image_height=image.height, region_size=region.bbox_xywh[2:], exclude_bbox=region.bbox_xywh, rng=rng)` for the control placement (`region` = the first element of `image.regions` whose `category == cls`).
4. Record per image: `{"identity": image.identity, "real_bbox": region.bbox_xywh, "control_bbox": control_bbox, "deltas": compute_region_deltas(...)}`.
5. After all images for the class: flatten every neuron's `real_region_delta`/`control_region_delta` across all images into two lists, call `summarize_localization_comparison`, and write `class_summary = {"neurons": stable_neurons, "images": [...], "summary": comparison}` into `summary[cls]`.
6. Write `summary` to `RESULTS_PATH` (creating its parent dir) after every completed class, same crash-resilience convention as `stage3f_corrected_neuron_attribution.main()`.

Print one progress line per class with the comparison's `real_minus_control`, matching every prior stage's console-visibility convention.

- [ ] **Step 3: Manually verify against a real run**

Run: `CARDD_ROOT=<your path> uv run python -m members.alex_wu.experiments.stage4a_damage_localization`
Expected: completes without a traceback; `members/alex_wu/experiments/results/stage4a-damage-localization-summary.json` exists afterward with all 6 classes as top-level keys (or fewer, with a skip line explaining each missing one), each holding `neurons`, `images` (each with a real `identity` string and both bboxes), and `summary`.

- [ ] **Step 4: Commit**

```bash
git add members/alex_wu/experiments/stage4a_damage_localization.py
git commit -m "feat(alex-wu): stage 4a - orchestrate the damage-localization pilot and save results"
```
