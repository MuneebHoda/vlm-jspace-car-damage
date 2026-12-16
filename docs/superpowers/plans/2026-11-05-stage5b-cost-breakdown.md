# Stage 5b Rigorous Cost Breakdown Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace stage5's noisy, unpaired end-to-end timing with a rigorous paired measurement, split GPU memory into weight vs activation components, and derive a GPU-rental cost estimate — all at the same layer-34/72-neuron pruning scope as stage5, with no change to what gets pruned.

**Architecture:** A new file reuses stage5's model loading, held-out image set, and selected-neuron union unmodified, then runs three GPU passes against the same 90 held-out images: (1) a clean "full" memory-baseline pass before any pruned module exists, (2) an interleaved paired-timing pass with both the original and pruned MLP module alive simultaneously (CUDA-event timed, synchronized), and (3) a clean "pruned" memory-baseline pass after the original MLP is explicitly freed. Four pure, GPU-free helper functions (weight-memory arithmetic, memory-split arithmetic, paired-delta statistics, cost arithmetic) carry the actual TDD coverage; the three-pass orchestration is `main()`, verified manually on Colab like every prior stage.

**Tech Stack:** Same as stage5 — `torch`, `transformers` via `vlm_jspace`, `PIL`. No new dependencies.

**Spec:** None separate — this plan is self-referential, matching stage5's and stage6's own convention.

## Global Constraints

- Never modify `src/vlm_jspace/**`, `pyproject.toml`, `docs/**` (other than this plan file), `tests/**`, or any existing `members/alex_wu/experiments/stageN*.py` file (`stage5_real_pruning_benchmark.py` stays frozen, same as stage4a/4b's precedent) — only add new files.
- Never import underscore-prefixed names across modules (`_TORCH_DTYPES` must be redefined locally here, same pattern stage5 itself used rather than importing from an even earlier stage).
- GPU-touching code never runs locally — this entire script is Colab-only. Add a new runner cell pair to `members/alex_wu/notebooks/colab_runner.ipynb` (section 20), following the exact 5-cell pattern (markdown header / code-run / markdown-expected / markdown-download / code-download) sections 17-19 already use, with a local-machine `files.download()` of the whole `results/` directory (not Drive), matching Alex's standing instruction from this session.
- TDD only for pure, GPU-free helper functions. `main()` and any CUDA-touching code get no automated test — verified manually by Alex on Colab, same precedent as every prior stage.
- No separate spec doc.
- Runtime budget: this script reuses the full 90-image held-out set for all three passes (full-memory, paired-timing, pruned-memory), at roughly 34s per image per 6-class scoring block (stage5's own measured mean). Estimated total: ~90×34s (full memory) + 90×2×34s (paired timing, one interleaved pair per image) + 90×34s (pruned memory) ≈ 3.4 hours. This is stated here, not silently assumed — Alex should confirm her Colab budget covers this before running section 20, and can lower `REPEATED_TRIALS` or swap in a smaller image subset if not (both are named constants, not hardcoded inline).

## Review Focus

- **Memory-baseline ordering** — `weight_baseline_bytes` for the "full" condition must be read before `pruned_mlp` is ever constructed, and for "pruned" must be read only after `original_mlp` is explicitly `del`eted and `gc.collect()` + `torch.cuda.empty_cache()` have run. A reviewer must trace `main()`'s actual statement order and confirm no stray reference to the other condition's module is alive when either baseline is read — this is the exact class of bug a fresh review caught in stage5 itself (a kept `original_mlp` variable silently inflated the "pruned" memory reading).
- **CUDA's asynchronous execution** — every timed region in the paired-timing pass must be bracketed by `torch.cuda.synchronize()` immediately before `start.record()` and immediately after `end.record()`, before `elapsed_time()` is read. A timing read without synchronization mostly measures Python/kernel-launch dispatch overhead, not real GPU compute time, and would silently produce meaningless deltas.
- **`split_weight_and_activation_memory` on a broken measurement** — if `peak_bytes < weight_baseline_bytes` (e.g., baseline read at the wrong point in the sequence above), the function must raise `ValueError`, not silently return a negative `activation_bytes`, since a negative value here is not a real result, it is evidence the measurement ordering broke.
- **`paired_timing_deltas` on misaligned input** — the function must raise `ValueError` if the two input sequences have different lengths or are empty, since a single image dropped from one condition's list but not the other would otherwise silently misalign every later pair and corrupt the whole statistic.
- **The GPU cost figure must never be presented as a fact this script verified** — `GPU_HOURLY_RATE_USD` is read from the `STAGE5B_GPU_HOURLY_RATE_USD` environment variable, defaulting to `0`. When it is `0`, `main()` must print a clear note that the cost section was skipped and omit `cost_estimate` from the output JSON entirely (not write a `$0.00` figure that could be misread as "pruning saves money"), since this script has no way to verify whatever rate Alex supplies is accurate for her actual Colab tier.

---

## File Structure

- Create: `members/alex_wu/experiments/stage5b_cost_breakdown.py` — the four pure helpers plus `main()`.
- Create: `members/alex_wu/tests/test_stage5b_cost_breakdown.py` — tests for the four pure helpers.
- Modify: `members/alex_wu/notebooks/colab_runner.ipynb` — add section 20 (run + download cells for this stage), appended after section 19.
- Output (written by `main()` on Colab, not created by this plan): `members/alex_wu/experiments/results/stage5b-cost-breakdown-summary.json`.

### Task 1: Weight-memory and cost arithmetic helpers

**Files:**
- Create: `members/alex_wu/experiments/stage5b_cost_breakdown.py`
- Test: `members/alex_wu/tests/test_stage5b_cost_breakdown.py`

**Interfaces:**
- Consumes: nothing (first task).
- Produces: `compute_weight_memory_bytes(num_params_removed: int, dtype: torch.dtype) -> int`, `estimate_cost_usd(latency_seconds: float, gpu_hourly_rate_usd: float) -> float` — both used by `main()` in Task 3.

- [ ] **Step 1: Write the failing tests**

```python
import torch

from members.alex_wu.experiments.stage5b_cost_breakdown import (
    compute_weight_memory_bytes,
    estimate_cost_usd,
)


def test_compute_weight_memory_bytes_bfloat16():
    assert compute_weight_memory_bytes(67_190_784, torch.bfloat16) == 67_190_784 * 2


def test_compute_weight_memory_bytes_float32():
    assert compute_weight_memory_bytes(100, torch.float32) == 400


def test_estimate_cost_usd_basic():
    assert estimate_cost_usd(3600.0, 1.5) == 1.5


def test_estimate_cost_usd_zero_latency():
    assert estimate_cost_usd(0.0, 1.5) == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage5b_cost_breakdown.py -v`
Expected: FAIL (or collection error) — `compute_weight_memory_bytes`/`estimate_cost_usd` not defined.

- [ ] **Step 3: Implement `compute_weight_memory_bytes(num_params_removed: int, dtype: torch.dtype) -> int` and `estimate_cost_usd(latency_seconds: float, gpu_hourly_rate_usd: float) -> float` in `members/alex_wu/experiments/stage5b_cost_breakdown.py`**

`compute_weight_memory_bytes` multiplies `num_params_removed` by `torch.empty(0, dtype=dtype).element_size()`. `estimate_cost_usd` multiplies `latency_seconds / 3600.0` by `gpu_hourly_rate_usd`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage5b_cost_breakdown.py -v`
Expected: PASS (4/4)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage5b_cost_breakdown.py members/alex_wu/tests/test_stage5b_cost_breakdown.py
git commit -m "feat(alex-wu): stage 5b - weight memory and cost arithmetic helpers"
```

### Task 2: Memory-split and paired-timing-delta helpers

**Files:**
- Modify: `members/alex_wu/experiments/stage5b_cost_breakdown.py`
- Test: `members/alex_wu/tests/test_stage5b_cost_breakdown.py`

**Interfaces:**
- Consumes: nothing from Task 1 directly (independent pure helpers in the same file).
- Produces: `split_weight_and_activation_memory(weight_baseline_bytes: int, peak_bytes: int) -> dict[str, int]` (keys `"weight_bytes"`, `"activation_bytes"`), `paired_timing_deltas(full_times_ms: Sequence[float], pruned_times_ms: Sequence[float]) -> dict[str, float]` (keys `"mean_delta_ms"`, `"std_delta_ms"`, `"se_delta_ms"`, `"delta_over_se"`, `"n"`) — both used by `main()` in Task 3.

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from members.alex_wu.experiments.stage5b_cost_breakdown import (
    paired_timing_deltas,
    split_weight_and_activation_memory,
)


def test_split_weight_and_activation_memory_basic():
    result = split_weight_and_activation_memory(1000, 1500)
    assert result == {"weight_bytes": 1000, "activation_bytes": 500}


def test_split_weight_and_activation_memory_raises_when_peak_below_baseline():
    with pytest.raises(ValueError):
        split_weight_and_activation_memory(1500, 1000)


def test_paired_timing_deltas_basic():
    result = paired_timing_deltas([0.0, 0.0], [2.0, 4.0])
    assert result["n"] == 2
    assert result["mean_delta_ms"] == pytest.approx(3.0)
    assert result["std_delta_ms"] == pytest.approx(1.0)
    assert result["se_delta_ms"] == pytest.approx(1.0 / (2**0.5))
    assert result["delta_over_se"] == pytest.approx(3.0 / (1.0 / (2**0.5)))


def test_paired_timing_deltas_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        paired_timing_deltas([1.0, 2.0], [1.0])


def test_paired_timing_deltas_raises_on_empty():
    with pytest.raises(ValueError):
        paired_timing_deltas([], [])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage5b_cost_breakdown.py -v`
Expected: FAIL — the two new functions are not defined (existing Task 1 tests still pass).

- [ ] **Step 3: Implement `split_weight_and_activation_memory` and `paired_timing_deltas` in `members/alex_wu/experiments/stage5b_cost_breakdown.py`**

`split_weight_and_activation_memory` raises `ValueError` when `peak_bytes < weight_baseline_bytes`, otherwise returns `{"weight_bytes": weight_baseline_bytes, "activation_bytes": peak_bytes - weight_baseline_bytes}`. `paired_timing_deltas` raises `ValueError` when the two sequences have different lengths or are empty; otherwise computes per-index deltas (`pruned[i] - full[i]`), their population mean and population standard deviation (`ddof=0`, matching stage5's own `std_time` computation), standard error (`std / sqrt(n)`), and `delta_over_se` (`mean_delta_ms / se_delta_ms`; this ratio is undefined when `se_delta_ms == 0`, which only happens when every delta is identical — let `ZeroDivisionError` propagate in that case rather than masking it, since a real run will never produce exactly-equal deltas).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage5b_cost_breakdown.py -v`
Expected: PASS (9/9 — all of Task 1's and Task 2's tests)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage5b_cost_breakdown.py members/alex_wu/tests/test_stage5b_cost_breakdown.py
git commit -m "feat(alex-wu): stage 5b - memory split and paired timing delta helpers"
```

### Task 3: Three-pass GPU orchestration (`main()`)

**Files:**
- Modify: `members/alex_wu/experiments/stage5b_cost_breakdown.py`
- Modify: `members/alex_wu/notebooks/colab_runner.ipynb` (append section 20)

**Interfaces:**
- Consumes: `compute_weight_memory_bytes`, `estimate_cost_usd` (Task 1), `split_weight_and_activation_memory`, `paired_timing_deltas` (Task 2) — all from this same file, called directly, no import needed. From `stage5_real_pruning_benchmark`: `LAYER`, `HELD_OUT_PATH`, `build_pruned_mlp`, `score_target_logprob`, `resolve_results_dir` (re-implement locally instead, per this project's established per-stage self-containment convention that `stage5_real_pruning_benchmark.resolve_results_dir` itself follows — do not import it). From `stage3f_corrected_neuron_attribution`: `TARGET_TOKEN_SEQUENCES`. From `stage1_jlens_pilot`: `CLASS_PROXY_WORDS`. From `stage2_lens_swap`: `FORCED_CHOICE_PROMPT_TEMPLATE`. From `stage0_cardd_baseline`: `resolve_device`. From `members.alex_wu.private.scratch_neuron_heatmap_demo`: `load_merged_neuron_lists`. Standard `vlm_jspace` infra: `load_config`, `load_cardd_split`, `PINNED_QWEN_3B`, `inspect_qwen_architecture`, `load_qwen_model`, `load_qwen_processor`, `prepare_qwen_input`.
- Produces: `main() -> int`, and the output file `members/alex_wu/experiments/results/stage5b-cost-breakdown-summary.json`. Nothing later consumes this programmatically — final deliverable.

- [ ] **Step 1: Add module-level constants and imports to `members/alex_wu/experiments/stage5b_cost_breakdown.py`**

```python
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

REPEATED_TRIALS = (
    1  # per image, per condition, in the paired-timing pass; raise if Colab budget allows
)
WARMUP_TRIALS = 1  # throwaway full+pruned pair run before the paired-timing pass is recorded

GPU_HOURLY_RATE_USD = float(os.environ.get("STAGE5B_GPU_HOURLY_RATE_USD", "0") or 0)
```

Add the same `resolve_results_dir(default: Path) -> Path` function stage5 defines, reading a `STAGE5B_RESULTS_DIR` environment variable, and a module-level `RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / "stage5b-cost-breakdown-summary.json"`. Add the imports listed in this task's Interfaces block.

- [ ] **Step 2: Implement `main() -> int`**

Algorithm, in order (the ordering is load-bearing — see this plan's Review Focus):

1. Load config, device, dtype, processor, model, `architecture = inspect_qwen_architecture(model)`, `neuron_data = load_merged_neuron_lists()`, and `selected_union` (the sorted union of `stable_neurons` across all classes at `LAYER`, exactly as `stage5_real_pruning_benchmark.main()` computes it — do not import that computation, re-derive it inline since it is a handful of lines, not a reusable function stage5 exports).
2. Load the 90 held-out `(true_class, identity)` pairs from `HELD_OUT_PATH`, same as stage5.
3. **Full-memory pass:** `gc.collect()`; `torch.cuda.empty_cache()`; `weight_baseline_full = torch.cuda.memory_allocated()`. For each of the 90 images: `torch.cuda.reset_peak_memory_stats()`, run `score_target_logprob` once per class in `TARGET_TOKEN_SEQUENCES` (reusing the exact same forced-choice prompt construction as stage5, built from `CLASS_PROXY_WORDS` via `FORCED_CHOICE_PROMPT_TEMPLATE`), read `peak = torch.cuda.max_memory_allocated()`, call `split_weight_and_activation_memory(weight_baseline_full, peak)`, and collect the `activation_bytes` values into a list.
4. `original_mlp = architecture.decoder_blocks[LAYER].mlp` (grab the reference now — it is still the only MLP module for this layer in memory). `pruned_mlp = build_pruned_mlp(original_mlp, selected_union)`.
5. **Paired-timing pass:** for `WARMUP_TRIALS` throwaway iterations on the first held-out image (discard the readings), then for each of the 90 images and each of `REPEATED_TRIALS` trials: set `architecture.decoder_blocks[LAYER].mlp = original_mlp`, `torch.cuda.synchronize()`, `start.record()`, run the 6-class scoring block, `end.record()`, `torch.cuda.synchronize()`, append `start.elapsed_time(end)` to `full_times_ms`; then do the same with `architecture.decoder_blocks[LAYER].mlp = pruned_mlp`, appending to `pruned_times_ms`. Use one `torch.cuda.Event(enable_timing=True)` pair per timed block (create fresh `start`/`end` events each iteration — do not reuse across iterations). Call `paired_timing_deltas(full_times_ms, pruned_times_ms)` once the loop completes.
6. `architecture.decoder_blocks[LAYER].mlp = pruned_mlp` (ensure the live model no longer references `original_mlp` at all); `del original_mlp`; `gc.collect()`; `torch.cuda.empty_cache()`.
7. **Pruned-memory pass:** `weight_baseline_pruned = torch.cuda.memory_allocated()`. Repeat step 3's per-image loop (90 images, 6-class scoring, `reset_peak_memory_stats`/`max_memory_allocated`, `split_weight_and_activation_memory(weight_baseline_pruned, peak)`), collecting `activation_bytes` for the pruned condition.
8. `measured_weight_bytes_saved = weight_baseline_full - weight_baseline_pruned`. Separately, `theoretical_weight_bytes_saved = compute_weight_memory_bytes(full_param_count - pruned_param_count, dtype)` where `full_param_count`/`pruned_param_count` are `sum(p.numel() for p in model.parameters())` read right after step 1's load and right after step 6's swap, respectively (the same pattern stage5 itself uses). Both numbers go in the output, labeled as measured vs theoretical, so a reader can see whether they agree.
9. If `GPU_HOURLY_RATE_USD > 0`: compute `estimate_cost_usd` for the mean "full" per-image latency (converted from the paired pass's `full_times_ms` mean, divided by 1000 for seconds) and for the mean "pruned" per-image latency, and include both plus their difference under a `cost_estimate` key, also recording `GPU_HOURLY_RATE_USD` itself in the output so the number's provenance is visible. If `GPU_HOURLY_RATE_USD == 0`: print `"cost estimate skipped: set STAGE5B_GPU_HOURLY_RATE_USD to an actual GPU rental rate (USD/hour) before citing a cost figure"` and omit the `cost_estimate` key entirely from the output JSON.
10. Write the summary JSON to `RESULTS_PATH`: `{"memory": {"full": {"weight_bytes": ..., "activation_bytes": {"mean": ..., "max": ..., "n": 90}}, "pruned": {...}}, "weight_bytes_saved": {"measured": measured_weight_bytes_saved, "theoretical": theoretical_weight_bytes_saved}, "paired_timing_ms": <paired_timing_deltas(...) output>, "cost_estimate": {...} | omitted, "_meta": {"n_images": 90, "repeated_trials": REPEATED_TRIALS, "random_seed": stage5's RANDOM_SEED (re-declared locally, same value 0), "cuda_available": ...}}`.

- [ ] **Step 3: Manual verification on Colab (no automated test — GPU-bound)**

Run the script on Colab (added as section 20's run cell below). Confirm by reading printed output and the written JSON:
- `weight_baseline_full` is read and printed before `pruned_mlp` is constructed (visible in the print order).
- `weight_baseline_pruned` is read and printed only after a printed confirmation that `original_mlp` was deleted and `empty_cache()` ran.
- `measured_weight_bytes_saved` and `theoretical_weight_bytes_saved` are both present in the output and are reasonably close (within the same order of magnitude — exact equality is not expected, since `torch.cuda.memory_allocated()` reflects the allocator's actual bookkeeping, not a pure parameter-count calculation).
- `paired_timing_ms.n == 90 * REPEATED_TRIALS`.
- If `STAGE5B_GPU_HOURLY_RATE_USD` was left unset, confirm the printed skip message appeared and `cost_estimate` is absent from the JSON (not present as `0`).

- [ ] **Step 4: Add section 20 to `members/alex_wu/notebooks/colab_runner.ipynb`**

Five cells, following the exact pattern sections 17-19 already use: markdown header (`## 20. Stage 5b — rigorous cost breakdown`), a code cell running `python -m members.alex_wu.experiments.stage5b_cost_breakdown` (optionally prefixed with `STAGE5B_GPU_HOURLY_RATE_USD=<rate> ` if Alex wants a cost figure — note this in the markdown as an optional env var, not a required one), a markdown cell stating the expected output file and the ~3.4 hour runtime estimate from this plan's Global Constraints, a markdown cell matching sections 17-19's existing local-download wording, and a code cell doing `shutil.make_archive` + `files.download()` of the whole `results/` directory, identical in structure to section 17's download cell.

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage5b_cost_breakdown.py members/alex_wu/notebooks/colab_runner.ipynb
git commit -m "feat(alex-wu): stage 5b - paired timing, memory split, and cost orchestration"
```

---

## Self-Review

**1. Spec coverage:** No separate spec; this plan's own Goal lists three deliverables (paired timing, memory split, cost estimate) plus the weight-memory cross-check Alex's rigor request implied. Task 1 covers weight-memory arithmetic and cost arithmetic. Task 2 covers memory-split and paired-delta statistics. Task 3 covers the orchestration producing all of it as real Colab output. All covered.

**2. Step scan:** Each test step has concrete assertions with exact values. Each code step names the exact signature; bodies are described only where the signature/tests leave real choices (the three-pass ordering in Task 3 Step 2 is exactly such a choice, and the single place in this plan dense enough to need prose instead of a one-liner).

**3. Type consistency:** `split_weight_and_activation_memory` and `paired_timing_deltas`'s return key names (`weight_bytes`, `activation_bytes`, `mean_delta_ms`, `std_delta_ms`, `se_delta_ms`, `delta_over_se`, `n`) are used identically in Task 3 Step 2's output JSON description.

**4. Review Focus:** All five items have an owning task and a concrete test or manual-verification step: ordering (Task 3 Steps 2 and 3), CUDA synchronization (Task 3 Step 2's algorithm description), the `split_weight_and_activation_memory` raise (Task 2's test), the `paired_timing_deltas` raise (Task 2's tests), and the cost-figure omission-when-unset behavior (Task 3 Steps 2 and 3).

**5. Proportion:** Two of three tasks are plain pure-function TDD, matching stage5/stage6's own proportions. Task 3's prose is longer than a typical task because the three-pass ordering is a real, non-obvious dependency the implementer cannot safely improvise — shortening it would just move the risk this plan exists to prevent back onto the implementer.
