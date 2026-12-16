# Stage 4b: Damage-Region Localization (Expanded) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A more solid rerun of stage4a's damage-region localization pilot — same method, 5 random control-region draws averaged per image instead of 1, and 10 images per class instead of 5 — following this project's own precedent of stage3a → stage3c (same method, larger sample, a new file rather than editing the pilot in place).

**Architecture:** A new, self-contained stage file that imports every pure, GPU-touching, and infra primitive directly from `stage4a_damage_localization.py` (none of it changes) and adds exactly one new pure function — averaging a neuron's masked-activation delta across several random control draws instead of one. `main()` is rewritten here (orchestration isn't imported across stages in this project, matching how stage3c rewrote its own `main()` around stage3a's imported primitives).

**Tech Stack:** Python, PyTorch, PIL, the project's existing `vlm_jspace` model/data adapters, `uv`/`pytest`/`ruff`.

**Spec:** This document's own "Experimental Design" section — per this project's established convention, no separate spec file.

## Experimental Design

**What changed vs. stage4a, and why:**

1. **5 control-region draws averaged per image, not 1.** stage4a's single draw was named as an accepted limitation in its own plan and confirmed by this session's final code review. Each draw is an independent call to `select_random_control_region` (the `rng` passed in advances across calls, so the 5 draws differ); each draw's masked image gets its own `read_neuron_activations` reading; the 5 resulting per-neuron `|delta|` values are averaged into one `control_region_delta` per neuron before comparing to the (single) real-region delta.
2. **`IMAGES_PER_CLASS = 10`**, up from stage4a's 5 — the method's correctness is now validated, so a larger sample is worth the cost. Reuses stage4a's "scan the full candidate pool, don't pre-slice, keep going until the target is reached or candidates run out" loop, rewritten here around the new 5-draws-per-image inner loop.
3. **`glass shatter` gets no special-casing.** stage4a's real run already scanned its full 110-image candidate pool and found only 1 image where a non-overlapping control placement exists at all — a structural property of that class's annotations (damage regions that cover most of the frame), not a sampling-depth problem. stage4b reruns the identical method on it and reports whatever sample size results (even 1 image) honestly, as a finding about the method's limits on that class.
4. **Layer scope stays at 34 only.** Expanding to the other 5 verified layers is explicitly separate, future work.
5. **Everything else is identical to stage4a**: flat gray `(128, 128, 128)` masking fill; the "real" condition masks every region of the target class in the image (not just the first — this was a real bug stage4a's own fix pass corrected, reused as-is here); single-position (not multi-position) activation reads; partial-JSON-per-completed-class crash resilience; the forced-choice prompt built from `CLASS_PROXY_WORDS` (not `TARGET_TOKEN_SEQUENCES`'s key order, which swaps "lamp broken"/"tire flat" relative to stage3f's own prompt — another real bug stage4a's fix pass corrected).

**Per-image cost:** 1 baseline + 1 real-masked + 5 control-masked = 7 forward passes. At `IMAGES_PER_CLASS = 10`, a well-supplied class costs up to 10 × 7 = 70 forward passes before counting skipped candidates (stage4a's tire flat considered 18 candidates to find 5 successes; stage4b's classes with a low success rate will scan further still, proportionally, to reach 10).

**Output:** `members/alex_wu/experiments/results/stage4b-damage-localization-expanded-summary.json`. Per class: `neurons` (stage3f's stable list used), `images` (per successful image: `identity`, `real_bboxes`, `control_bboxes` — all 5 draws, for reproducibility — and per-neuron `real_region_delta`/averaged `control_region_delta`), `skipped_images` (`identity`, `real_bboxes`, `reason`), `candidates_considered`, `summary` (mean real vs. mean averaged-control delta and their gap, from `summarize_localization_comparison`).

## Global Constraints

- Never modify `src/vlm_jspace/**`, `pyproject.toml`, `docs/**` (other than this plan file), `tests/**`, or any earlier `members/alex_wu/experiments/stageN*.py` file (stage4a included — its pilot result stays as the historical record) — only add new files.
- Never import underscore-prefixed names across modules.
- TDD only for the one new pure function; GPU-touching code and `main()` get no automated test, matching stage4a's and every prior stage's own precedent (verified manually against a real run instead).
- No separate spec doc.

## Review Focus

- **A later control draw (2nd–5th) fails after earlier draws for the same image already succeeded**: the whole image must be skipped cleanly (recorded once in `skipped_images`, nothing partial left in `images`), not crash or silently drop just that one draw.
- **`average_control_region_deltas` called with an empty `control_draws` list**: must return `0.0` for every neuron, never raise or divide by zero (mirrors `summarize_localization_comparison`'s existing empty-list handling) — defensive only, since `main()` never actually calls it this way (a draw failure skips the whole image before reaching the average), but the function must still be safe on its own.
- **`candidates_considered` must count images, not draws**: with up to 5 placement attempts per image, an implementer could accidentally increment a per-image counter once per draw instead of once per image — pin this with a test or an explicit one-increment-per-image code read.
- **glass shatter (or any class) reaching zero successful images**: `main()` must still write a stub entry (`images: []`, populated `skipped_images`, `candidates_considered`, a zeroed `summary`) rather than omitting the class from the JSON — same fix stage4a already made, must not regress here.
- **Mixing up which `rng` state produces which draw**: all 5 draws for one image, and every image across the whole run, must come from the SAME advancing `random.Random(RANDOM_SEED)` instance (not a fresh `random.Random` per image or per draw), or the run stops being reproducible from a fixed seed — a real, easy-to-introduce mistake when copying stage4a's per-image loop into a per-draw inner loop.

---

## Task 1: Averaging a neuron's delta across several control draws

**Files:**
- Create: `members/alex_wu/experiments/stage4b_damage_localization_expanded.py`
- Test: `members/alex_wu/tests/test_stage4b_damage_localization_expanded.py`

**Interfaces:**
- Produces: `average_control_region_deltas(baseline: dict[int, float], control_draws: list[dict[int, float]]) -> dict[int, float]` — for each neuron key in `baseline`, the mean of `abs(draw[neuron] - baseline[neuron])` across every dict in `control_draws`; `0.0` for every neuron if `control_draws` is empty.

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from members.alex_wu.experiments.stage4b_damage_localization_expanded import (
    average_control_region_deltas,
)


def test_average_control_region_deltas_averages_across_draws():
    result = average_control_region_deltas(
        baseline={7: 0.5, 9: -0.2},
        control_draws=[
            {7: 0.7, 9: -0.1},  # |delta|: 0.2, 0.1
            {7: 0.3, 9: -0.4},  # |delta|: 0.2, 0.2
            {7: 0.5, 9: -0.3},  # |delta|: 0.0, 0.1
        ],
    )
    assert result[7] == pytest.approx((0.2 + 0.2 + 0.0) / 3)
    assert result[9] == pytest.approx((0.1 + 0.2 + 0.1) / 3)


def test_average_control_region_deltas_single_draw_matches_plain_abs_difference():
    result = average_control_region_deltas(baseline={3: 1.0}, control_draws=[{3: 1.5}])
    assert result[3] == pytest.approx(0.5)


def test_average_control_region_deltas_handles_empty_draws_list():
    result = average_control_region_deltas(baseline={3: 1.0, 4: -2.0}, control_draws=[])
    assert result == {3: 0.0, 4: 0.0}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage4b_damage_localization_expanded.py -v`
Expected: FAIL with "No module named ... stage4b_damage_localization_expanded" or "cannot import name 'average_control_region_deltas'"

- [ ] **Step 3: Implement `average_control_region_deltas` in `stage4b_damage_localization_expanded.py`**

The new module's header imports `mask_region`, `select_random_control_region`, `compute_region_deltas`, `summarize_localization_comparison`, `read_neuron_activations` from `members.alex_wu.experiments.stage4a_damage_localization` (none of them are redefined here — this is the one case in this project where importing a sibling stage's non-underscore functions is correct, since stage4b is explicitly "stage4a's method, rerun bigger," not an independent method). For each neuron in `baseline`: `sum(abs(draw[neuron] - baseline[neuron]) for draw in control_draws) / len(control_draws)` if `control_draws` else `0.0`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage4b_damage_localization_expanded.py -v`
Expected: PASS (3/3)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage4b_damage_localization_expanded.py members/alex_wu/tests/test_stage4b_damage_localization_expanded.py
git commit -m "feat(alex-wu): stage 4b - average a neuron's delta across several control draws"
```

---

## Task 2: Orchestration (`main`) — 5 draws per image, 10 images per class

**Files:**
- Modify: `members/alex_wu/experiments/stage4b_damage_localization_expanded.py`

**Interfaces:**
- Consumes: `average_control_region_deltas` (Task 1); `mask_region`, `select_random_control_region`, `compute_region_deltas`, `summarize_localization_comparison`, `read_neuron_activations` (imported from `stage4a_damage_localization`, per Task 1's import note); `load_merged_neuron_lists` from `members.alex_wu.private.scratch_neuron_heatmap_demo`; `TARGET_TOKEN_SEQUENCES` from `stage3f_corrected_neuron_attribution`; `CLASS_PROXY_WORDS` from `stage1_jlens_pilot`; `FORCED_CHOICE_PROMPT_TEMPLATE` from `stage2_lens_swap`; `resolve_device` from `stage0_cardd_baseline`; `load_config`, `load_cardd_split`, `PINNED_QWEN_3B`, `inspect_qwen_architecture`, `load_qwen_model`, `load_qwen_processor`, `prepare_qwen_input` from `vlm_jspace`.
- Produces: `main() -> int`; module constants `LOCALIZATION_LAYER = 34`, `IMAGES_PER_CLASS = 10`, `CONTROL_DRAWS_PER_IMAGE = 5`, `RANDOM_SEED = 0`; `RESULTS_PATH`.

No automated test (orchestration against a real model/dataset, same as stage4a's own `main()` and every prior stage's).

- [ ] **Step 1: Implement constants, local `_TORCH_DTYPES`, and `resolve_results_dir`/`RESULTS_PATH`**

Identical in shape to stage4a's own (redefined locally, per this project's self-contained-stage convention), reading a `STAGE4B_RESULTS_DIR` environment variable override. `RESULTS_PATH` ends in `"stage4b-damage-localization-expanded-summary.json"`.

- [ ] **Step 2: Implement `main()`**

Same overall shape as stage4a's `main()` (load config/model/processor/architecture/`neuron_data`/`split`; build `prompt` from `CLASS_PROXY_WORDS`; one `rng = random.Random(RANDOM_SEED)` shared across the entire run), with the per-class loop changed as follows:

1. Look up `stable_neurons` for `(cls, LOCALIZATION_LAYER)`; skip with a log line if empty (Review Focus item 4's stub-entry handling applies at the end of the class, not here).
2. Collect `candidate_images` (same `image.eligible and image.labels == (cls,) and any(r.category == cls for r in image.regions)` filter as stage4a) — the full pool, not pre-sliced.
3. For each candidate image, until `len(image_records) == IMAGES_PER_CLASS` or candidates are exhausted (`candidates_considered` incremented once per image attempted, per Review Focus item 3):
   - `real_bboxes = [r.bbox_xywh for r in image_info.regions if r.category == cls]`.
   - Draw `CONTROL_DRAWS_PER_IMAGE` control bboxes in a loop, each via `select_random_control_region(..., region_size=real_bboxes[0][2:], exclude_bboxes=real_bboxes, rng=rng)`; if ANY draw raises `ValueError`, record one `skipped_images` entry for this image (identity, `real_bboxes`, the exception's message) and move to the next candidate image — don't keep partial draws (Review Focus item 1).
   - Open the image; compute `baseline` via `read_neuron_activations`.
   - Build the real-masked image by folding `mask_region` over every bbox in `real_bboxes` (same pattern as stage4a); compute `masked_real`.
   - For each of the `CONTROL_DRAWS_PER_IMAGE` control bboxes: build its masked image, compute its `read_neuron_activations` reading; collect these into `control_draws: list[dict[int, float]]`.
   - `real_deltas_this_image = compute_region_deltas(baseline, masked_real, masked_control=control_draws[0])` — **only to get `real_region_delta`** per neuron (its `control_region_delta` half is discarded; the real control value comes from `average_control_region_deltas` below). State this discard explicitly in a one-line comment so a future reader doesn't mistake `control_draws[0]`'s delta for the real control figure.
   - `averaged_control = average_control_region_deltas(baseline, control_draws)`.
   - Flatten both into the class's running `real_deltas`/`control_deltas` lists (feeding `summarize_localization_comparison` at the end of the class, same as stage4a).
   - Append an `images` record: `identity`, `real_bboxes`, `control_bboxes` (all `CONTROL_DRAWS_PER_IMAGE` of them), and per-neuron `real_region_delta` (from the step above) plus `control_region_delta` (from `averaged_control`).
4. After the candidate loop: build `comparison = summarize_localization_comparison(real_deltas, control_deltas)` regardless of whether `image_records` is empty (Review Focus item 4); write `summary[cls] = {"neurons": stable_neurons, "images": image_records, "skipped_images": skipped_images, "candidates_considered": candidates_considered, "summary": comparison}`; write partial JSON to `RESULTS_PATH` after every class, same crash-resilience convention as stage4a/stage3f.

Print one progress line per class (images used / candidates considered / skipped, and `real_minus_control`), matching stage4a's own console-visibility convention.

- [ ] **Step 3: Manually verify against a real run**

Run: `CARDD_ROOT=<your path> uv run python -m members.alex_wu.experiments.stage4b_damage_localization_expanded`
Expected: completes without a traceback; `members/alex_wu/experiments/results/stage4b-damage-localization-expanded-summary.json` exists afterward with all 6 classes as top-level keys, each with `images` (each holding 5 `control_bboxes`), `skipped_images`, `candidates_considered`, and `summary`. Spot-check that `candidates_considered` for at least one class is less than `IMAGES_PER_CLASS` plus its `skipped_images` count would suggest if draws were being double-counted (Review Focus item 3) — it should equal `len(images) + len(skipped_images)` exactly.

- [ ] **Step 4: Commit**

```bash
git add members/alex_wu/experiments/stage4b_damage_localization_expanded.py
git commit -m "feat(alex-wu): stage 4b - orchestrate the expanded damage-localization run and save results"
```
