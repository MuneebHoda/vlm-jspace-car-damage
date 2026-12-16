# Stage 6: Attention-Map Comparison and Patch-Masking Accuracy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answer two industry-partner suggestions with real measurements on the project's existing Test 1/Test 2 heatmap images: (B1) does the model's own attention weights localize to real damage the same way the neuron-activation heatmap does, and (B2) does masking a patch actually change the model's forced-choice prediction, not just its continuous neuron activation.

**Architecture:** Two new stage files sharing one lineage (6a → 6b), continuing this project's `stageN*.py` convention. `stage6a_attention_map_comparison.py` owns the shared pixel-grid geometry (promoted from the private scratch heatmap scripts into a tested, importable function), the overlap-fraction classification helper, the vision-token-to-pixel-grid coordinate mapping, and the attention-extraction + rendering + comparison orchestration (B1). `stage6b_patch_masking_accuracy.py` imports the grid/overlap helpers from `stage6a` and `mask_region` from `stage4a`, and owns the patch-masking-accuracy orchestration (B2). `stage6b` depends only on `stage6a`'s two PURE helpers (Task 1), never on `stage6a`'s GPU-bound attention extraction (Task 3) — so B2 can run and be validated even if B1's attention extraction hits trouble on Colab.

**Tech Stack:** Python, PyTorch, PIL, the project's existing `vlm_jspace` adapters, `uv`/`pytest`/`ruff`.

**Spec:** This document's own "Experimental Design" section — per this project's established convention, no separate spec file.

## Experimental Design

**Why this exists:** an industry partner suggested two things in one note: comparing the project's neuron-activation heatmap method against a standard attention-map visualization, and testing localization behaviorally (mask a patch, see if the prediction itself changes) rather than only by continuous activation magnitude (what `stage4a`/`4b`/`4c` and the deck's existing Test 1/Test 2 slides measure).

**Shared setup for both sub-experiments:** the SAME two images the deck's existing heatmaps already use, for direct comparison — `validation:423` (dent; `REAL_BBOX = (471.1, 357.1, 426.52, 221.76)`) and `validation:16` (dent + scratch; `DENT_BBOX = (63.87, 184.11, 202.48, 203.05)`, `SCRATCH_BBOXES = [(253.87, 192.66, 69.64, 98.94), (298.98, 561.16, 34.63, 95.63), (234.71, 266.06, 192.28, 153.99)]` — literal values from `members/alex_wu/private/scratch_shared_scale_heatmap_test2.py`). The same 70-cell probe grid (10 cols × 7 rows, 100×100px cells, margin 10) the private heatmap scripts already use, promoted here into one tested function so it is defined exactly once across stage6a/6b instead of copy-pasted a third time. Layer 34 throughout, matching the neuron work, for a fair comparison.

**B1 — attention map vs. neuron-activation heatmap:**

Qwen2.5-VL-3B's text decoder layers use `Qwen2_5_VLAttention` (`self_attn`), whose `forward` returns `(attn_output, attn_weights)`. Confirmed from `transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py`: `attn_weights` is only materialized by the `eager` attention path (`ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)`) — `sdpa`/flash paths return `None`. The model must therefore be loaded locally in this stage with `Qwen2_5_VLForConditionalGeneration.from_pretrained(..., attn_implementation="eager")` (a parameter `vlm_jspace.models.qwen_vl.load_qwen_model` does not expose, so this stage loads the checkpoint directly rather than through that helper — the only project convention this plan deviates from, and only for this reason). A `register_forward_hook` on `architecture.decoder_blocks[34].self_attn` captures `attn_weights` from the hook's `output` argument (not `args` — it is a return value); if it is `None`, raise a clear `RuntimeError` naming `attn_implementation="eager"` as the fix, rather than silently producing an empty or wrong map.

Vision tokens are merged (`spatial_merge_size=2`, confirmed from the pinned checkpoint's `config.json`: `vision_config.patch_size=14`, `spatial_merge_size=2`, `out_hidden_size=2048`) before reaching the decoder, and the vision tower's own window-attention permutation is explicitly reversed before merging (`reverse_indices = torch.argsort(window_index)` in `Qwen2_5_VisionTransformerPretrainedModel.forward`) — confirmed from source, so merged image tokens reach the LLM in plain row-major raster order over the merged `(H/2, W/2)` grid. `prepared.positions.image` (a boolean mask already computed by `prepare_qwen_input`) gives exactly which sequence positions are image tokens, in that same order. Mapping a merged token's row/col to PIXEL coordinates needs one more step the plan calls out explicitly because it is easy to get silently wrong: `image_grid_thw` (`(T, H, W)`, pre-merge patch counts) describes the PROCESSOR-RESIZED image, whose pixel dimensions are `H * patch_size` × `W * patch_size` — not necessarily the ORIGINAL image's `width`/`height` that the probe grid and bounding boxes are defined in. A merged token's pixel-space box in ORIGINAL-image coordinates must be rescaled by `(original_width / (W * patch_size), original_height / (H * patch_size))`.

Average attention FROM the answer position (same sequence position `read_neuron_activations` reads from) TO each image-token position, across all heads. Map each image token's pixel-space center to its nearest of the 70 probe cells (ties broken by lowest cell index); a probe cell with zero image tokens mapped to it is recorded as `null` (not defaulted to 0, which would bias a background-mean comparison downward). Render the 70-cell attention map with the SAME visual style as the existing shared-scale heatmap scripts (bordered boxes, real-bbox outline(s)), but normalized on its OWN min/max — deliberately different from the Test 1/Test 2 shared-scale fix, since attention weight and neuron-activation delta are different physical units being compared by PATTERN, not by raw magnitude, so there is no second group of the same unit to share a scale with.

Compute the SAME overlap-fraction-with-real-bbox comparison already used informally during the Test 1/Test 2 analysis (classify each cell by overlap fraction with the real bbox(es); compare in-box mean vs. background mean), on BOTH the new attention map AND the EXISTING neuron-activation heatmap — re-deriving the neuron-heatmap's numbers from the `CELL_VALUES` already transcribed in `scratch_shared_scale_heatmap_test1.py`/`test2.py` (imported, not re-typed), so both numbers in the final comparison come from the same code path and are genuinely apples-to-apples.

**B2 — patch-masking accuracy:**

For each of 3 (image, class) pairs — dent@validation:423, dent@validation:16, scratch@validation:16, matching the deck's existing Test 1 (1 class) and Test 2 (2 classes) — compute the unmasked baseline forced-choice prediction, then for each of the 70 probe cells: mask it (`mask_region`, imported from `stage4a_damage_localization`), re-run the forced-choice prompt, and record the resulting prediction. A bare "did the prediction change" boolean is ambiguous when the baseline prediction is already wrong for that image/class, so this plan classifies each cell's shift into one of four categories (`unchanged`, `changed_to_correct`, `changed_to_incorrect`, `changed_other`) via a small pure function, rather than leaving that ambiguity unresolved. Also record the continuous `log_prob_delta` (masked minus baseline log-probability of the image's own true class) per cell, free since all 6 classes' logprobs are already computed for the prediction itself. Compare both signals (categorical shift counts, and the continuous `log_prob_delta`'s in-box vs. background mean via `cell_overlap_fraction`, imported from `stage6a`) against the existing neuron-activation heatmap for the same image/class.

**Output:**
- `members/alex_wu/experiments/results/stage6a-attention-map-comparison-summary.json` — per (image, class): the 70 attention values, the overlap-fraction comparison for both the new attention map and the re-derived neuron-heatmap numbers.
- Rendered images to `members/alex_wu/private/demo-output/`: `attention_map_dent_on_validation423.png`, `attention_map_dent_on_validation16.png`, `attention_map_scratch_on_validation16.png`.
- `members/alex_wu/experiments/results/stage6b-patch-masking-accuracy-summary.json` — per (image, class): baseline prediction, per-cell `predicted`/`shift`/`log_prob_delta`, and the overlap-fraction comparison.
- Two new Colab runner cell-pairs in `members/alex_wu/notebooks/colab_runner.ipynb`, one per script, following its established pattern.

## Global Constraints

- Never modify `src/vlm_jspace/**`, `pyproject.toml`, `docs/**` (other than this plan file), `tests/**`, or any existing `members/alex_wu/experiments/stageN*.py` file — only add new files.
- Never import underscore-prefixed names across modules.
- GPU-bound work never runs on Alex's local machine — only on Colab, via `members/alex_wu/notebooks/colab_runner.ipynb`.
- TDD applies only to the pure helpers (Tasks 1 and 2); GPU-touching code and both `main()`s get no automated test, matching every prior stage's convention.
- No separate spec doc.

## Review Focus

- **The vision-token-to-pixel-grid mapping being silently wrong in a plausible-looking way** (a transposed row/col, or forgetting the resized-vs-original rescale) — Task 2's tests use a synthetic case where the resized and original image dimensions deliberately differ (not a 1:1 scale, which would hide a missing rescale), asserting a known token lands in a known cell.
- **`attn_weights` being `None` because the model was not loaded with `attn_implementation="eager"`** — the extraction hook must raise a clear `RuntimeError` naming the fix, not silently produce an all-zero or garbage map; this is verified manually in Task 3's real run, not by a unit test (requires a real model).
- **B2's "prediction flipped" being ambiguous when the baseline prediction is already wrong for that image/class** — resolved explicitly by `classify_prediction_shift`'s four-way categorization (Task 4), with its own tests pinning the already-wrong-baseline case specifically.
- **B1 and B2 needing to be independently runnable** (Colab time running out partway) — enforced by `stage6b` depending only on `stage6a`'s Task 1/2 pure helpers, never on Task 3's attention extraction; this plan's own task boundaries keep the two scripts separately committable and separately runnable.
- **A probe cell with zero vision tokens mapped to it being silently treated as a 0-activation background cell** — `map_vision_tokens_to_pixel_grid`'s output is per-TOKEN (one cell index per token), and Task 3's aggregation step must explicitly record `null` for any of the 70 cells no token mapped to, excluding it from the in-box/background mean rather than defaulting it to 0.

---

## Task 1: Shared probe grid and overlap-fraction helpers (pure, no GPU)

**Files:**
- Create: `members/alex_wu/experiments/stage6a_attention_map_comparison.py`
- Test: `members/alex_wu/tests/test_stage6a_attention_map_comparison.py`

**Interfaces:**
- Produces: `build_probe_grid(width: int, height: int) -> list[tuple[float, float, float, float]]` — the established 70-cell grid (`margin=10`, `GRID_COLS=10`, `GRID_ROWS=7`, `PROBE_W=PROBE_H=100`, row-major), identical formula to the one already duplicated in the private heatmap scripts.
- Produces: `cell_overlap_fraction(cell: tuple[float, float, float, float], bbox: tuple[float, float, float, float]) -> float` — the rectangular-intersection area between `cell` and `bbox`, as a fraction of `cell`'s own area, in `[0.0, 1.0]`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from members.alex_wu.experiments.stage6a_attention_map_comparison import (
    build_probe_grid,
    cell_overlap_fraction,
)


def test_build_probe_grid_has_70_cells_of_the_established_size():
    cells = build_probe_grid(1000, 667)
    assert len(cells) == 70
    assert all(w == 100 and h == 100 for _, _, w, h in cells)


def test_build_probe_grid_first_cell_sits_at_the_margin():
    cells = build_probe_grid(1000, 667)
    x, y, w, h = cells[0]
    assert (x, y) == (10.0, 10.0)


def test_cell_overlap_fraction_full_containment_is_one():
    assert cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(
        1.0
    )


def test_cell_overlap_fraction_no_overlap_is_zero():
    assert cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 10.0, 10.0)) == 0.0


def test_cell_overlap_fraction_partial_overlap_is_the_right_fraction():
    # cell is 10x10 at the origin; bbox covers exactly its right half
    result = cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 10.0, 10.0))
    assert result == pytest.approx(0.5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage6a_attention_map_comparison.py -v`
Expected: FAIL with "No module named ... stage6a_attention_map_comparison"

- [ ] **Step 3: Implement `build_probe_grid` and `cell_overlap_fraction` in `stage6a_attention_map_comparison.py`**

`build_probe_grid` mirrors the exact formula already used (and duplicated) in `scratch_shared_scale_heatmap_test1.py`'s/`test2.py`'s own `build_grid` functions. `cell_overlap_fraction` computes the intersection rectangle's width/height via `max(0, min(ax+aw, bx+bw) - max(ax, bx))` (and the same for the y axis), divides by the cell's own `w * h`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage6a_attention_map_comparison.py -v`
Expected: PASS (5/5)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage6a_attention_map_comparison.py members/alex_wu/tests/test_stage6a_attention_map_comparison.py
git commit -m "feat(alex-wu): stage 6a - shared probe grid and overlap-fraction helpers"
```

---

## Task 2: Vision-token-to-pixel-grid mapping (pure, no GPU)

**Files:**
- Modify: `members/alex_wu/experiments/stage6a_attention_map_comparison.py`
- Modify: `members/alex_wu/tests/test_stage6a_attention_map_comparison.py`

**Interfaces:**
- Consumes: nothing from Task 1 directly (takes `probe_cells` as a plain argument so it stays testable without `build_probe_grid`).
- Produces: `map_vision_tokens_to_pixel_grid(*, image_grid_thw: tuple[int, int, int], spatial_merge_size: int, patch_size: int, image_width: int, image_height: int, probe_cells: Sequence[tuple[float, float, float, float]]) -> list[int]` — for each merged vision token, in the row-major raster order they reach the LLM (`T=1` only; raises `ValueError` for `T != 1`, since this project's `prepare_qwen_input` already rejects video/multi-frame input), returns the index into `probe_cells` whose center is nearest the token's pixel-space center (ties broken by lowest index). Rescales token pixel positions from the processor-resized image (`H * patch_size` × `W * patch_size`) into the ORIGINAL `image_width`×`image_height` coordinate system `probe_cells` is defined in.

- [ ] **Step 1: Write the failing tests**

```python
def test_map_vision_tokens_to_pixel_grid_assigns_each_token_to_its_nearest_cell():
    # resized image: 4x4 pre-merge patches of size 10 -> 40x40px resized image.
    # merge_size=2 -> a 2x2 grid of merged tokens, each covering a 20x20
    # resized-pixel block. Original image is 80x80 -- a deliberate 2x
    # rescale in BOTH axes, so a bug that forgets to rescale would fail
    # this test (a 1:1 original/resized size would not catch it).
    probe_cells = [
        (0.0, 0.0, 40.0, 40.0),
        (40.0, 0.0, 40.0, 40.0),
        (0.0, 40.0, 40.0, 40.0),
        (40.0, 40.0, 40.0, 40.0),
    ]
    result = map_vision_tokens_to_pixel_grid(
        image_grid_thw=(1, 4, 4),
        spatial_merge_size=2,
        patch_size=10,
        image_width=80,
        image_height=80,
        probe_cells=probe_cells,
    )
    assert result == [0, 1, 2, 3]


def test_map_vision_tokens_to_pixel_grid_rejects_multi_frame_grids():
    with pytest.raises(ValueError):
        map_vision_tokens_to_pixel_grid(
            image_grid_thw=(2, 4, 4),
            spatial_merge_size=2,
            patch_size=10,
            image_width=80,
            image_height=80,
            probe_cells=[(0.0, 0.0, 10.0, 10.0)],
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage6a_attention_map_comparison.py -v`
Expected: FAIL with "cannot import name 'map_vision_tokens_to_pixel_grid'"

- [ ] **Step 3: Implement `map_vision_tokens_to_pixel_grid` in `stage6a_attention_map_comparison.py`**

`T, H, W = image_grid_thw`; raise `ValueError` if `T != 1`. `merged_h, merged_w = H // spatial_merge_size, W // spatial_merge_size`. `scale_x = image_width / (W * patch_size)`, `scale_y = image_height / (H * patch_size)`. Loop `mr in range(merged_h)`, inner `mc in range(merged_w)` (row-major, matching the order merged tokens reach the LLM): token pixel-space box in ORIGINAL coordinates is `(mc * spatial_merge_size * patch_size * scale_x, mr * spatial_merge_size * patch_size * scale_y, spatial_merge_size * patch_size * scale_x, spatial_merge_size * patch_size * scale_y)`; its center is top-left plus half that box's width/height. For each token, find the `probe_cells` index whose own center is closest (Euclidean distance; lowest index wins ties) and append it to the result list.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage6a_attention_map_comparison.py -v`
Expected: PASS (7/7)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage6a_attention_map_comparison.py members/alex_wu/tests/test_stage6a_attention_map_comparison.py
git commit -m "feat(alex-wu): stage 6a - vision-token-to-pixel-grid coordinate mapping"
```

---

## Task 3: Attention extraction, rendering, and B1 orchestration

**Files:**
- Modify: `members/alex_wu/experiments/stage6a_attention_map_comparison.py`

**Interfaces:**
- Consumes: `build_probe_grid`, `cell_overlap_fraction`, `map_vision_tokens_to_pixel_grid` (Tasks 1-2); `CLASS_PROXY_WORDS` (`stage1_jlens_pilot`); `FORCED_CHOICE_PROMPT_TEMPLATE` (`stage2_lens_swap`); `inspect_qwen_architecture`, `load_qwen_processor`, `prepare_qwen_input`, `PINNED_QWEN_3B` (`vlm_jspace.models.qwen_vl`); `load_config`, `load_cardd_split` (`vlm_jspace`); `resolve_device` (`stage0_cardd_baseline`); `CELL_VALUES` and `DENT_BBOX`/`REAL_BBOX`/`SCRATCH_BBOXES` (imported directly from `members.alex_wu.private.scratch_shared_scale_heatmap_test1`/`test2`, reused not re-typed).
- Produces: `main() -> int`; `RESULTS_PATH` ending in `"stage6a-attention-map-comparison-summary.json"`.

No automated test (requires a real model with `attn_implementation="eager"`; verified manually, same convention as `read_neuron_activations`).

- [ ] **Step 1: Implement `load_eager_attention_model(device, dtype)` and `extract_layer_attention_to_image_tokens`**

`load_eager_attention_model` loads `Qwen2_5_VLForConditionalGeneration.from_pretrained(PINNED_QWEN_3B.model_id, revision=PINNED_QWEN_3B.model_revision, dtype=dtype, device_map=device, attn_implementation="eager")` directly (the one place this stage does not go through `vlm_jspace.models.qwen_vl.load_qwen_model`, since that helper does not expose `attn_implementation`), then `.eval().requires_grad_(False)`, matching `load_qwen_model`'s own post-load steps exactly.

`extract_layer_attention_to_image_tokens(model, prepared, architecture, *, layer, device) -> list[float]`: registers a `register_forward_hook` (not a pre-hook — attention weights are a RETURN value) on `architecture.decoder_blocks[layer].self_attn`, capturing `output[1]` (the `attn_weights` element of the `(attn_output, attn_weights)` return tuple); raises `RuntimeError("attn_weights is None -- model must be loaded with attn_implementation='eager'")` if it is `None`. Runs one `torch.no_grad()` forward pass. The answer position is `prepared.model_inputs["input_ids"].shape[1] - 1` (same position `read_neuron_activations` reads). `image_positions = prepared.positions.image[0].nonzero(as_tuple=True)[0]` gives the sequence indices of image tokens, in order. Returns `attn_weights[0, :, answer_position, image_positions].mean(dim=0).tolist()` (mean over the head dimension).

- [ ] **Step 2: Implement `render_attention_heatmap` and `main()`**

`render_attention_heatmap(pil_image, probe_cells, values, real_bboxes, out_path)`: same overlay-box visual style as the existing shared-scale heatmap renderers (blue-to-red via independent min/max on `values` alone — a deliberate difference from the Test 1/2 shared-scale fix, since there is no second group of the SAME unit to compare against here), draws `real_bboxes` outlines, saves to `out_path`. Cells with no mapped value render as fully transparent (no color patch), not forced to the coldest color.

`main()`: for each of the 3 (identity, class, real_bboxes) tuples listed in this plan's Experimental Design section — load the image, `probe_cells = build_probe_grid(image_info.width, image_info.height)`, `prepare_qwen_input` with the forced-choice prompt, `extract_layer_attention_to_image_tokens`, `map_vision_tokens_to_pixel_grid` (passing `probe_cells`, the prepared input's `image_grid_thw` tensor, and the real `inspect_qwen_architecture`-derived `spatial_merge_size`/vision `patch_size=14`), aggregate token attentions into 70 per-cell values (mean of every token mapped to that cell; `None` for cells with none), render the image, then compute the overlap-fraction in-box/background comparison for BOTH this attention map and the corresponding `CELL_VALUES`-derived neuron heatmap (imported from `scratch_shared_scale_heatmap_test1`/`test2`, using the SAME `cell_overlap_fraction` call for both so the two numbers are produced by identical code). Write `RESULTS_PATH` with both comparisons per (identity, class).

- [ ] **Step 3: Add the Colab runner cell-pair**

Same established 4-cell pattern as every prior addition to `members/alex_wu/notebooks/colab_runner.ipynb`, running `uv run python -m members.alex_wu.experiments.stage6a_attention_map_comparison` and downloading both the results JSON and the 3 new PNGs from `members/alex_wu/private/demo-output/`.

- [ ] **Step 4: Manually verify against a real run**

Run: `CARDD_ROOT=<your path> uv run python -m members.alex_wu.experiments.stage6a_attention_map_comparison`
Expected: completes without a traceback; the 3 PNGs and the results JSON exist. If `attn_weights` ever comes back `None`, confirm the run fails LOUD with the `RuntimeError` from Step 1, not a silently-wrong all-equal map (Review Focus item 2). Spot-check the vision-token mapping empirically: print which probe cell the FIRST and LAST image tokens map to for one image, and visually confirm (by eye, comparing to the saved PNG) that this matches top-left/bottom-right — extra insurance beyond Task 2's unit tests, since this model family's window-attention reordering is a known source of subtle real-world bugs even when the source reading says it is reversed correctly.

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage6a_attention_map_comparison.py members/alex_wu/notebooks/colab_runner.ipynb
git commit -m "feat(alex-wu): stage 6a - attention extraction, rendering, and B1 comparison"
```

---

## Task 4: Prediction-shift classification (pure, no GPU)

**Files:**
- Create: `members/alex_wu/experiments/stage6b_patch_masking_accuracy.py`
- Test: `members/alex_wu/tests/test_stage6b_patch_masking_accuracy.py`

**Interfaces:**
- Produces: `classify_prediction_shift(*, baseline_predicted: str, masked_predicted: str, true_class: str) -> str` — `"unchanged"` if `masked_predicted == baseline_predicted`; else `"changed_to_correct"` if `masked_predicted == true_class` and `baseline_predicted != true_class`; else `"changed_to_incorrect"` if `baseline_predicted == true_class` and `masked_predicted != true_class`; else `"changed_other"` (a change between two different incorrect predictions).

- [ ] **Step 1: Write the failing tests**

```python
from members.alex_wu.experiments.stage6b_patch_masking_accuracy import (
    classify_prediction_shift,
)


def test_classify_prediction_shift_unchanged():
    assert (
        classify_prediction_shift(
            baseline_predicted="dent", masked_predicted="dent", true_class="dent"
        )
        == "unchanged"
    )


def test_classify_prediction_shift_changed_to_correct():
    assert (
        classify_prediction_shift(
            baseline_predicted="scratch", masked_predicted="dent", true_class="dent"
        )
        == "changed_to_correct"
    )


def test_classify_prediction_shift_changed_to_incorrect():
    assert (
        classify_prediction_shift(
            baseline_predicted="dent", masked_predicted="scratch", true_class="dent"
        )
        == "changed_to_incorrect"
    )


def test_classify_prediction_shift_changed_other_between_two_wrong_classes():
    assert (
        classify_prediction_shift(
            baseline_predicted="scratch", masked_predicted="crack", true_class="dent"
        )
        == "changed_other"
    )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage6b_patch_masking_accuracy.py -v`
Expected: FAIL with "No module named ... stage6b_patch_masking_accuracy"

- [ ] **Step 3: Implement `classify_prediction_shift` in `stage6b_patch_masking_accuracy.py`**

Straightforward `if`/`elif` chain matching the Interfaces block's exact rules, in that order.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage6b_patch_masking_accuracy.py -v`
Expected: PASS (4/4)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage6b_patch_masking_accuracy.py members/alex_wu/tests/test_stage6b_patch_masking_accuracy.py
git commit -m "feat(alex-wu): stage 6b - prediction-shift classification"
```

---

## Task 5: B2 orchestration (`main`) — patch-masking accuracy run

**Files:**
- Modify: `members/alex_wu/experiments/stage6b_patch_masking_accuracy.py`

**Interfaces:**
- Consumes: `classify_prediction_shift` (Task 4); `build_probe_grid`, `cell_overlap_fraction` (`stage6a_attention_map_comparison`, Task 1 — NOT Task 3's GPU-bound attention code); `mask_region` (`stage4a_damage_localization`); `CLASS_PROXY_WORDS` (`stage1_jlens_pilot`); `FORCED_CHOICE_PROMPT_TEMPLATE` (`stage2_lens_swap`); `extend_prepared_input` (`stage2e_multi_token_target`); `TARGET_TOKEN_SEQUENCES` (`stage3f_corrected_neuron_attribution`); `resolve_device` (`stage0_cardd_baseline`); `load_config`, `load_cardd_split` (`vlm_jspace`); `PINNED_QWEN_3B`, `load_qwen_model`, `load_qwen_processor`, `prepare_qwen_input`, `inference_logits` (`vlm_jspace.models.qwen_vl`).
- Produces: `main() -> int`; `RESULTS_PATH` ending in `"stage6b-patch-masking-accuracy-summary.json"`.

No automated test (orchestration against a real model/dataset).

- [ ] **Step 1: Implement local `_TORCH_DTYPES` and `score_all_classes`**

`_TORCH_DTYPES` mirrors every other stage's local copy. `score_all_classes(model, prepared, device) -> dict[str, float]`: for each `cls, tok_ids in TARGET_TOKEN_SEQUENCES.items()`, computes that class's joint log-probability the same way `stage5_real_pruning_benchmark.score_target_logprob` does (`extend_prepared_input` + `inference_logits` + summed `log_softmax`), redefined locally here per this project's self-contained-stage convention (not imported across the 5/6 lineage boundary).

- [ ] **Step 2: Implement `main()`**

For each of the 3 `(identity, true_class, real_bboxes)` tuples from this plan's Experimental Design section (same 3 as stage6a's Task 3): load the image, `prepare_qwen_input`, `baseline_scores = score_all_classes(...)`, `baseline_predicted = argmax`. For each of the 70 `build_probe_grid` cells: `masked_image = mask_region(pil_image, cell)`, `prepare_qwen_input` on the masked image, `masked_scores = score_all_classes(...)`, `masked_predicted = argmax`, `shift = classify_prediction_shift(baseline_predicted=baseline_predicted, masked_predicted=masked_predicted, true_class=true_class)`, `log_prob_delta = masked_scores[true_class] - baseline_scores[true_class]`. Collect all 70 per-cell records; compute `cell_overlap_fraction` against `real_bboxes` for each cell, classify in-box (≥50% overlap with any real bbox) vs. background, report mean `log_prob_delta` for each group and the count of `shift != "unchanged"` cells in each group. Write partial results after each (identity, class) tuple completes (3 total, so this is coarse-grained but matches the scale — 70 cells × 6 classes × 2 (baseline+masked) forward passes per image is the real cost, not the 3-tuple outer loop).

- [ ] **Step 3: Add the Colab runner cell-pair**

Same established 4-cell pattern, running `uv run python -m members.alex_wu.experiments.stage6b_patch_masking_accuracy` and downloading the results JSON from `members/alex_wu/experiments/results/`.

- [ ] **Step 4: Manually verify against a real run**

Run: `CARDD_ROOT=<your path> uv run python -m members.alex_wu.experiments.stage6b_patch_masking_accuracy`
Expected: completes without a traceback; the results JSON exists with all 3 (identity, class) entries, each with 70 per-cell records and an in-box/background comparison. Confirm at least one cell for at least one image has `shift != "unchanged"` (if every single cell is `"unchanged"` across all 3 images, treat that as a signal to re-check the masking/scoring wiring before accepting it as a real negative finding, not evidence the method "works as expected").

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage6b_patch_masking_accuracy.py members/alex_wu/notebooks/colab_runner.ipynb
git commit -m "feat(alex-wu): stage 6b - orchestrate the patch-masking accuracy run and save results"
```
