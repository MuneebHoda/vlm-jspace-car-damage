# Stage 4c: Damage-Region Localization (Area-Matched) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the one real methodological gap a fresh review found in stage4b: on images with 2+ regions of the target damage class, the "real" condition masked every region but each control draw was only ever sized to match the first region — so the real condition covered more pixels than the control did, confounding "location matters" with "more area was covered." Stage4c places one area-matched control box per real region instead of one box sized to the first region alone.

**Architecture:** A new, self-contained stage file continuing the 4a → 4b lineage (4a pilot, 4b bigger sample, 4c area-matched). Imports every function from stage4a and stage4b unmodified; adds exactly one new pure function that calls stage4a's existing `select_random_control_region` once per real region instead of once per image, growing the exclude list as it goes so none of the region-matched control boxes overlap each other or any real region.

**Tech Stack:** Python, PyTorch, PIL, the project's existing `vlm_jspace` adapters, `uv`/`pytest`/`ruff`.

**Spec:** This document's own "Experimental Design" section — per this project's established convention, no separate spec file.

## Experimental Design

**The gap this fixes:** stage4b's control placement always called `select_random_control_region` with `region_size=real_bboxes[0][2:]` — sized to the FIRST real region only, even when an image had several. The "real" condition, meanwhile, masked every region (`for bbox in real_bboxes: real_masked_image = mask_region(...)`). On a multi-region image this meant the real condition covered strictly more area than any single control draw, so part of the measured "real moves the neurons more than control" gap could simply reflect "we covered more pixels," not "we covered the right pixels." A fresh review of stage4b confirmed this affected 13 of 45 used images and specifically undermined `glass shatter`'s one surviving data point (a 2.08x area mismatch on its only image).

**The fix:** for each of the `CONTROL_DRAWS_PER_IMAGE = 5` draws per image, place ONE control box per entry in `real_bboxes`, each sized to match that specific region's own `(w, h)` — not a single box sized to the combined total area. Each successive placement within a draw excludes every real region AND every control box already placed earlier in that same draw, so an image with 3 real regions gets 3 non-overlapping, individually size-matched control boxes per draw: same total masked area, same number of separate masked patches, as the real condition. Location is now the only variable that differs between the two conditions.

**Everything else is identical to stage4b:** `IMAGES_PER_CLASS = 10`, `CONTROL_DRAWS_PER_IMAGE = 5`, `LOCALIZATION_LAYER = 34`, flat gray `(128, 128, 128)` masking fill, the real condition masks every region of the target class (unchanged), the full-candidate-pool scanning loop with `skipped_images`/`candidates_considered` bookkeeping (unchanged), `glass shatter` gets no special-casing, one `random.Random(RANDOM_SEED)` shared across the whole run, partial-JSON-per-completed-class crash resilience.

**Output:** `members/alex_wu/experiments/results/stage4c-damage-localization-area-matched-summary.json`. Same shape as stage4b's, except each image's `control_bboxes` is now `list[list[list[float]]]` — `CONTROL_DRAWS_PER_IMAGE` draws, each itself a list of one box per real region (not the flat `list[list[float]]` stage4b used, which only ever held one box per draw). The nesting change is noted in a code comment at the write site.

## Global Constraints

- Never modify `src/vlm_jspace/**`, `pyproject.toml`, `docs/**` (other than this plan file), `tests/**`, or any earlier `members/alex_wu/experiments/stageN*.py` file (stage4a and stage4b both stay frozen, same as stage3a/stage3c after being superseded) — only add new files.
- Never import underscore-prefixed names across modules.
- TDD only for the one new pure function; GPU-touching code and `main()` get no automated test, matching every prior stage.
- No separate spec doc.

## Review Focus

- **An image where even individually-size-matched regions can't ALL find a non-overlapping placement** (e.g. 3 real regions where the first 2 placed control boxes claim most of the remaining free space, leaving no room for the 3rd): `select_area_matched_control_regions` must let `select_random_control_region`'s `ValueError` propagate rather than silently returning fewer boxes than real regions; `main()` must skip the whole image (one `skipped_images` entry), not write a partial record.
- **A later draw (2nd–5th) failing after earlier draws for the same image already fully succeeded**: still skips the WHOLE image, discarding any already-completed draws for it too — same requirement as stage4b's own Review Focus item 1, still applies here.
- **The single-real-region case (the common one)** must behave identically to stage4b's old single-box logic: one call to `select_random_control_region`, one box returned — not accidentally require 2+ regions to function.
- **`control_bboxes`'s new nested shape**: `main()` must write `list[list[list[float]]]`, not flatten it back to stage4b's old shape — verify by inspecting the real output JSON's nesting depth for at least one multi-region image, not just that the file parses as JSON.
- **`candidates_considered` must still count images**, not draws or regions, even with up to 5 draws × however-many-regions placement calls per image now — verify programmatically against the real run (`candidates_considered == len(images) + len(skipped_images)` exactly for every class), same invariant stage4b's own verification used.

---

## Task 1: Area-matched control region placement

**Files:**
- Create: `members/alex_wu/experiments/stage4c_damage_localization_area_matched.py`
- Test: `members/alex_wu/tests/test_stage4c_damage_localization_area_matched.py`

**Interfaces:**
- Produces: `select_area_matched_control_regions(*, image_width: int, image_height: int, real_bboxes: Sequence[tuple[float, float, float, float]], rng: random.Random, max_attempts: int = 100) -> list[tuple[float, float, float, float]]` — for each bbox in `real_bboxes` (in order), places one control box sized to match that bbox's own `(w, h)`, excluding every real bbox plus every control box already placed earlier in this call; returns one box per entry in `real_bboxes`, in the same order. Lets `select_random_control_region`'s `ValueError` propagate uncaught if any one placement fails.

- [ ] **Step 1: Write the failing tests**

```python
import random

import pytest

from members.alex_wu.experiments.stage4c_damage_localization_area_matched import (
    select_area_matched_control_regions,
)


def _overlaps(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def test_select_area_matched_control_regions_single_region_returns_one_matching_box():
    rng = random.Random(0)
    result = select_area_matched_control_regions(
        image_width=100,
        image_height=100,
        real_bboxes=[(0.0, 0.0, 10.0, 20.0)],
        rng=rng,
    )
    assert len(result) == 1
    assert result[0][2:] == (10.0, 20.0)


def test_select_area_matched_control_regions_multiple_regions_each_matches_its_own_size():
    rng = random.Random(1)
    real_bboxes = [(0.0, 0.0, 10.0, 10.0), (60.0, 60.0, 20.0, 15.0)]
    result = select_area_matched_control_regions(
        image_width=100,
        image_height=100,
        real_bboxes=real_bboxes,
        rng=rng,
    )
    assert len(result) == 2
    assert result[0][2:] == (10.0, 10.0)
    assert result[1][2:] == (20.0, 15.0)


def test_select_area_matched_control_regions_results_never_overlap_each_other_or_the_reals():
    rng = random.Random(2)
    real_bboxes = [(5.0, 5.0, 10.0, 10.0), (70.0, 5.0, 10.0, 10.0)]
    for _ in range(20):
        result = select_area_matched_control_regions(
            image_width=100,
            image_height=100,
            real_bboxes=real_bboxes,
            rng=rng,
        )
        all_boxes = list(real_bboxes) + result
        for i, box_a in enumerate(all_boxes):
            for box_b in all_boxes[i + 1 :]:
                assert not _overlaps(box_a, box_b)


def test_select_area_matched_control_regions_propagates_value_error_when_no_room():
    rng = random.Random(3)
    with pytest.raises(ValueError):
        select_area_matched_control_regions(
            image_width=20,
            image_height=20,
            real_bboxes=[(0.0, 0.0, 15.0, 15.0)],
            rng=rng,
            max_attempts=10,
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage4c_damage_localization_area_matched.py -v`
Expected: FAIL with "No module named ... stage4c_damage_localization_area_matched" or "cannot import name 'select_area_matched_control_regions'"

- [ ] **Step 3: Implement `select_area_matched_control_regions` in `stage4c_damage_localization_area_matched.py`**

Module header imports `select_random_control_region` from `members.alex_wu.experiments.stage4a_damage_localization` (reused unmodified, same cross-stage-import exception this project's stage4b already established). Loop over `real_bboxes`; for each, call `select_random_control_region(image_width=..., image_height=..., region_size=bbox[2:], exclude_bboxes=list(real_bboxes) + placed_so_far, rng=rng, max_attempts=max_attempts)`, append the result to `placed_so_far`. Return `placed_so_far` once every real bbox has a matching control box. Let any `ValueError` raised partway through propagate as-is (no try/except here).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage4c_damage_localization_area_matched.py -v`
Expected: PASS (4/4)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage4c_damage_localization_area_matched.py members/alex_wu/tests/test_stage4c_damage_localization_area_matched.py
git commit -m "feat(alex-wu): stage 4c - area-matched control region placement"
```

---

## Task 2: Orchestration (`main`) — area-matched control masking

**Files:**
- Modify: `members/alex_wu/experiments/stage4c_damage_localization_area_matched.py`

**Interfaces:**
- Consumes: `select_area_matched_control_regions` (Task 1); `mask_region`, `compute_region_deltas`, `summarize_localization_comparison`, `read_neuron_activations` (imported from `stage4a_damage_localization`); `average_control_region_deltas` (imported from `stage4b_damage_localization_expanded`); `load_merged_neuron_lists`, `TARGET_TOKEN_SEQUENCES`, `CLASS_PROXY_WORDS`, `FORCED_CHOICE_PROMPT_TEMPLATE`, `resolve_device`, `load_config`, `load_cardd_split`, `PINNED_QWEN_3B`, `inspect_qwen_architecture`, `load_qwen_model`, `load_qwen_processor`, `prepare_qwen_input` — same sources as stage4b.
- Produces: `main() -> int`; module constants `LOCALIZATION_LAYER = 34`, `IMAGES_PER_CLASS = 10`, `CONTROL_DRAWS_PER_IMAGE = 5`, `RANDOM_SEED = 0`; `RESULTS_PATH`.

No automated test (orchestration against a real model/dataset, same as stage4a's and stage4b's own `main()`).

- [ ] **Step 1: Implement constants, local `_TORCH_DTYPES`, and `resolve_results_dir`/`RESULTS_PATH`**

Same shape as stage4b's (redefined locally), reading a `STAGE4C_RESULTS_DIR` environment variable override. `RESULTS_PATH` ends in `"stage4c-damage-localization-area-matched-summary.json"`.

- [ ] **Step 2: Implement `main()`**

Same overall shape as stage4b's `main()` (load config/model/processor/architecture/`neuron_data`/`split`; build `prompt` from `CLASS_PROXY_WORDS`; one `rng = random.Random(RANDOM_SEED)` shared across the entire run; same per-class skip handling for empty `stable_neurons` or no candidate images), with the control-placement step changed:

1. For each candidate image (full pool, not pre-sliced, same as stage4b): `real_bboxes = [r.bbox_xywh for r in image_info.regions if r.category == cls]`.
2. Draw `CONTROL_DRAWS_PER_IMAGE` times: each draw calls `select_area_matched_control_regions(image_width=..., image_height=..., real_bboxes=real_bboxes, rng=rng)`, appending its returned `list[tuple[...]]` to a per-image `draws: list[list[tuple[float,float,float,float]]]`. If ANY draw raises `ValueError`, record one `skipped_images` entry (identity, `real_bboxes`, the exception's message) and move to the next candidate image — discard any draws already completed for this image, same as stage4b's own per-image-not-per-draw skip handling.
3. Open the image; compute `baseline` via `read_neuron_activations`. Build the real-masked image by folding `mask_region` over every bbox in `real_bboxes` (same as stage4a/4b); compute `masked_real`.
4. For each draw in `draws`: build that draw's masked image by folding `mask_region` over every box the draw placed; compute its `read_neuron_activations` reading; collect into `control_draws: list[dict[int, float]]` (same shape stage4b's `average_control_region_deltas` already expects — no change needed to that function).
5. `real_only_deltas = compute_region_deltas(baseline, masked_real, control_draws[0])`, keeping only `"real_region_delta"` per neuron (same discard-the-rest pattern stage4b used — comment it the same way). `averaged_control = average_control_region_deltas(baseline, control_draws)`.
6. Flatten both into the class's running `real_deltas`/`control_deltas` lists. Append an `images` record: `identity`, `real_bboxes`, `control_bboxes` = `[[list(box) for box in draw] for draw in draws]` (the new nested shape — comment that this differs from stage4b's flat `list[list[float]]`), and per-neuron `real_region_delta`/`control_region_delta`.
7. After the candidate loop: `comparison = summarize_localization_comparison(real_deltas, control_deltas)` regardless of whether any images succeeded; write `summary[cls] = {"neurons": ..., "images": ..., "skipped_images": ..., "candidates_considered": ..., "summary": comparison}`; write partial JSON after every class, same crash-resilience convention as stage4a/4b.

Print one progress line per class (images used / candidates considered / skipped, `real_minus_control`), matching stage4a's and stage4b's own console-visibility convention.

- [ ] **Step 3: Manually verify against a real run**

Run: `CARDD_ROOT=<your path> uv run python -m members.alex_wu.experiments.stage4c_damage_localization_area_matched`
Expected: completes without a traceback; `members/alex_wu/experiments/results/stage4c-damage-localization-area-matched-summary.json` exists afterward with all 6 classes present. For at least one image whose `real_bboxes` has 2+ entries, confirm `control_bboxes` for that image is a list of `CONTROL_DRAWS_PER_IMAGE` entries, each itself a list of the same length as `real_bboxes` (the new nesting, Review Focus item 4). Confirm `candidates_considered == len(images) + len(skipped_images)` programmatically for every class (Review Focus item 5), same check stage4b's own verification used.

- [ ] **Step 4: Commit**

```bash
git add members/alex_wu/experiments/stage4c_damage_localization_area_matched.py
git commit -m "feat(alex-wu): stage 4c - orchestrate the area-matched damage-localization run and save results"
```
