# Stage 5: Real Pruning Benchmark (Parameters, Time, GPU Memory) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace this project's theoretical ~1.9% parameter-savings estimate with real, measured numbers: actually shrink layer 34's MLP down to the 72 stage3f-selected neurons (not zero the rest, as `pruning_validation_v2` does), then measure real parameter count, real inference wall-clock time, and real peak GPU memory for the full model versus this actually-pruned model, on the same 90-image held-out set `pruning_validation_v2` already uses.

**Architecture:** One new stage file. A pure pair of `nn.Linear`-resizing helpers (`resize_linear_rows`, `resize_linear_cols`) plus a small composing function (`build_pruned_mlp`) that swaps `architecture.decoder_blocks[34].mlp` for a real, smaller module — these are unit-tested on tiny synthetic linears/MLPs, no GPU or real model needed. An orchestrating `main()` loads the real checkpoint once, benchmarks the full model on all 90 held-out images, swaps in the pruned MLP, benchmarks again on the same 90 images, and writes one summary JSON with both conditions' real parameter counts, timing, GPU memory, and accuracy/agreement.

**Tech Stack:** Python, PyTorch, the project's existing `vlm_jspace` adapters, `uv`/`pytest`/`ruff`.

**Spec:** This document's own "Experimental Design" section — per this project's established convention, no separate spec file.

## Experimental Design

**Why this exists:** an industry partner reviewing this project asked for "parameter, time save, GPU usage" — real deployment-relevant numbers. The project's existing closing-slide claim (~1.9% best-case parameter savings) is a theoretical estimate from `Qwen2.5-VL-3B-Instruct`'s `config.json` math (`hidden_size=2048`, `intermediate_size=11008`, `num_hidden_layers=36`). `pruning_validation_v2` (`members/alex_wu/private/scratch_pruning_validation_v2.py`) already validates accuracy/agreement for a "selected-only" condition, but it does so by zeroing non-selected neurons' activations via a forward hook on `down_proj` (`joint_ablate_neurons_logprob`, reused from stage3e) — the weight tensors keep their original full shape, so matmul cost and parameter count are unchanged. No real time or memory savings exist anywhere in this project yet.

**The fix:** build an actually-resized copy of layer 34's MLP. `gate_proj` and `up_proj` (each `nn.Linear(2048, 11008, bias=False)`, confirmed from `transformers.models.qwen2_5_vl.modeling_qwen2_5_vl.Qwen2MLP`) are resized to `nn.Linear(2048, 72, bias=False)`, keeping only the 72 selected neurons' output rows. `down_proj` (`nn.Linear(11008, 2048, bias=False)`) is resized to `nn.Linear(72, 2048, bias=False)`, keeping only the matching 72 input columns. The kept rows/columns are copied from the original weights, never re-initialized. The replacement module is assigned directly onto the live loaded model (`architecture.decoder_blocks[34].mlp = pruned_mlp`) — a standard PyTorch submodule swap — so every later forward pass through the model genuinely does less compute at that layer.

**What gets measured, full model vs. this one-layer-pruned model, on the same 90 held-out images `pruning_validation_v2` uses (`members/alex_wu/private/scratch_pruning_held_out_images.json`):**
1. Real parameter count (`sum(p.numel() for p in model.parameters())`), computed once before the swap and once after.
2. Average per-image inference wall-clock time (`time.perf_counter()` around the 6 per-class forward passes a forced-choice scoring of one image takes — matching `pruning_validation_v2`'s own one-forward-pass-per-class-per-image loop shape), with one discarded warm-up image per condition, mean and standard deviation reported, not just a single aggregate.
3. Peak GPU memory (`torch.cuda.max_memory_allocated()`, `torch.cuda.reset_peak_memory_stats()` before each image), mean and max across images, for each condition. Skipped (recorded as `null` with a note) when `torch.cuda.is_available()` is false, since local CPU runs are a normal syntax check before Alex runs the real benchmark on Colab.
4. Accuracy vs. ground truth and agreement with the full (unpruned) model's own prediction, scored the same way `pruning_validation_v2` scores its conditions (joint log-probability of each class's full multi-token target sequence, `argmax` over classes), but via a genuine forward pass through the resized model, not a hook — a sanity check that really shrinking the layer gives results consistent with `pruning_validation_v2`'s zeroed-neuron proxy (`selected_only`: accuracy 0.644, agreement 0.878). A large discrepancy between the real-resize numbers here and that proxy is itself a finding to report, not something to silently reconcile.

**Sequencing (my call, not re-opened by Review Focus):** both conditions run in the SAME process, sequentially (full model first, then the in-place swap, then pruned), reusing the one set of loaded weights rather than reloading the ~3B-parameter checkpoint twice. `torch.cuda.empty_cache()` and `torch.cuda.reset_peak_memory_stats()` are called at the swap boundary to limit cross-condition contamination of the GPU memory reading. This is an accepted limitation (not fully isolated processes) given Colab's practical constraints; it is recorded in the output's `_meta` block so a reader knows the two conditions were not measured in separate processes.

**Output:** `members/alex_wu/experiments/results/stage5-real-pruning-benchmark-summary.json`:
```json
{
  "parameter_counts": {"full": 0, "pruned": 0, "reduction_fraction": 0.0},
  "timing_seconds": {"full": {"mean": 0.0, "std": 0.0, "n": 90}, "pruned": {"mean": 0.0, "std": 0.0, "n": 90}},
  "gpu_memory_peak_bytes": {"full": {"mean": 0.0, "max": 0.0, "n": 90}, "pruned": {"mean": 0.0, "max": 0.0, "n": 90}},
  "accuracy": {"full": {"overall": 0.0, "per_class": {}}, "pruned": {"overall": 0.0, "per_class": {}}},
  "agreement_pruned_with_full": 0.0,
  "_meta": {"selected_union_size": 72, "random_seed": 0, "same_process_sequential": true, "n_images": 90, "cuda_available": true}
}
```

**New Colab runner cell-pair** added to `members/alex_wu/notebooks/colab_runner.ipynb`, following its established pattern (markdown header + "Expected" cell, code cell running the script, markdown "Download" cell, code cell zipping+downloading `members/alex_wu/experiments/results/`).

## Global Constraints

- Never modify `src/vlm_jspace/**`, `pyproject.toml`, `docs/**` (other than this plan file), `tests/**`, or any existing `members/alex_wu/experiments/stageN*.py` file — only add new files.
- Never import underscore-prefixed names across modules.
- GPU-bound work never runs on Alex's local machine — only on Colab, via `members/alex_wu/notebooks/colab_runner.ipynb`.
- TDD applies only to the pure resize/build helpers (Task 1); `main()` and anything touching a real model get no automated test, matching every prior stage's convention in this project.
- No separate spec doc.

## Review Focus

- **`gate_proj`/`up_proj`/`down_proj` not existing under those exact names on the live model's layer-34 MLP** — `build_pruned_mlp` must assert all three attributes exist (clear `AttributeError`/custom error, not a silent `None`) before touching them; this is checked in Task 2's manual-verification step against the real loaded model, since Task 1's tests use a synthetic MLP that trivially has the right names.
- **An off-by-one or transposed axis in the row/column resize silently producing a smaller but WRONG model** — Task 1's tests assert the kept rows/columns are byte-identical to the original's corresponding rows/columns, and separately assert the resized MLP's forward output is numerically identical (not just same-shaped) to the full MLP's output restricted to the kept neurons, on a real tiny forward pass.
- **GPU memory readings contaminated by running full and pruned conditions in the same process** — addressed by `reset_peak_memory_stats`/`empty_cache` at the swap boundary and by explicitly recording `same_process_sequential: true` in `_meta` rather than presenting the two numbers as if measured in isolation.
- **Running with no CUDA device available** (e.g. a local sanity check before the real Colab run) silently producing a crash on `torch.cuda.max_memory_allocated()` — `main()` must guard every `torch.cuda.*` call behind `torch.cuda.is_available()` and record `null` GPU-memory numbers with `cuda_available: false` in `_meta` instead of crashing.
- **A Colab session dying partway through 90 images losing all progress** — partial results are written to `RESULTS_PATH` every 10 images per condition, same crash-resilience convention as stage4a/4b/4c.

---

## Task 1: Real MLP resize (pure, no GPU)

**Files:**
- Create: `members/alex_wu/experiments/stage5_real_pruning_benchmark.py`
- Test: `members/alex_wu/tests/test_stage5_real_pruning_benchmark.py`

**Interfaces:**
- Produces: `resize_linear_rows(linear: nn.Linear, keep_indices: Sequence[int]) -> nn.Linear` — a NEW `nn.Linear` with `out_features = len(keep_indices)`, `in_features` unchanged; weight/bias rows at `keep_indices` (in the given order), cloned, same dtype/device as `linear`.
- Produces: `resize_linear_cols(linear: nn.Linear, keep_indices: Sequence[int]) -> nn.Linear` — a NEW `nn.Linear` with `in_features = len(keep_indices)`, `out_features` unchanged; weight columns at `keep_indices` (in the given order), cloned; bias copied unchanged if present (bias is per-output-row, unaffected by which input columns are kept).
- Produces: `class PrunedQwenMLP(nn.Module)` — `__init__(self, gate_proj, up_proj, down_proj, act_fn)`; `forward(self, x)` returns `self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))`, matching `Qwen2MLP.forward`'s exact computation.
- Produces: `build_pruned_mlp(mlp: nn.Module, keep_indices: Sequence[int]) -> nn.Module` — asserts `mlp` has `gate_proj`, `up_proj`, `down_proj`, `act_fn` attributes (raises `AttributeError` with a clear message otherwise); returns a `PrunedQwenMLP` built from `resize_linear_rows(mlp.gate_proj, keep_indices)`, `resize_linear_rows(mlp.up_proj, keep_indices)`, `resize_linear_cols(mlp.down_proj, keep_indices)`, and `mlp.act_fn`.

- [ ] **Step 1: Write the failing tests**

```python
import torch
from torch import nn

from members.alex_wu.experiments.stage5_real_pruning_benchmark import (
    build_pruned_mlp,
    resize_linear_cols,
    resize_linear_rows,
)


def test_resize_linear_rows_keeps_only_the_given_output_rows_exactly():
    linear = nn.Linear(4, 6, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.arange(24, dtype=torch.float32).reshape(6, 4))
    resized = resize_linear_rows(linear, [1, 3, 4])
    assert resized.weight.shape == (3, 4)
    assert torch.equal(resized.weight, linear.weight[[1, 3, 4], :])


def test_resize_linear_rows_preserves_bias_on_kept_rows():
    linear = nn.Linear(4, 6, bias=True)
    resized = resize_linear_rows(linear, [0, 2, 5])
    assert torch.equal(resized.bias, linear.bias[[0, 2, 5]])


def test_resize_linear_rows_output_matches_full_linear_restricted_to_kept_rows():
    linear = nn.Linear(4, 6, bias=True)
    x = torch.randn(1, 4)
    resized = resize_linear_rows(linear, [0, 2, 5])
    with torch.no_grad():
        full_out = linear(x)
        resized_out = resized(x)
    assert torch.allclose(resized_out[0], full_out[0, [0, 2, 5]], atol=1e-6)


def test_resize_linear_cols_keeps_only_the_given_input_columns_exactly():
    linear = nn.Linear(6, 3, bias=False)
    resized = resize_linear_cols(linear, [1, 3, 4])
    assert resized.weight.shape == (3, 3)
    assert torch.equal(resized.weight, linear.weight[:, [1, 3, 4]])


def test_resize_linear_cols_output_matches_full_linear_when_dropped_inputs_are_zero():
    linear = nn.Linear(6, 3, bias=True)
    keep = [1, 3, 4]
    x_full = torch.zeros(1, 6)
    x_full[0, keep] = torch.randn(3)
    resized = resize_linear_cols(linear, keep)
    with torch.no_grad():
        full_out = linear(x_full)
        resized_out = resized(x_full[:, keep])
    assert torch.allclose(resized_out, full_out, atol=1e-6)


def test_build_pruned_mlp_output_matches_full_mlp_restricted_to_kept_neurons():
    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 6, bias=False)
            self.up_proj = nn.Linear(4, 6, bias=False)
            self.down_proj = nn.Linear(6, 4, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    mlp = TinyMLP()
    keep = [0, 2, 5]
    pruned = build_pruned_mlp(mlp, keep)
    x = torch.randn(1, 4)
    with torch.no_grad():
        full_intermediate = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
        expected = full_intermediate[0, keep] @ mlp.down_proj.weight[:, keep].T
        actual = pruned(x)[0]
    assert torch.allclose(actual, expected, atol=1e-5)


def test_build_pruned_mlp_raises_clearly_when_mlp_is_missing_a_required_attribute():
    class NotAnMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 6, bias=False)
            self.up_proj = nn.Linear(4, 6, bias=False)
            # no down_proj

    import pytest

    with pytest.raises(AttributeError):
        build_pruned_mlp(NotAnMLP(), [0, 1])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage5_real_pruning_benchmark.py -v`
Expected: FAIL with "No module named ... stage5_real_pruning_benchmark" or "cannot import name 'resize_linear_rows'"

- [ ] **Step 3: Implement `resize_linear_rows`, `resize_linear_cols`, `PrunedQwenMLP`, `build_pruned_mlp` in `stage5_real_pruning_benchmark.py`**

`resize_linear_rows`/`resize_linear_cols` construct a new `nn.Linear(..., bias=linear.bias is not None)` at the resized shape, then `.copy_()` the sliced, `.clone()`d weight (and bias, for `resize_linear_rows`) into it under `torch.no_grad()`, preserving `linear.weight.dtype`/`.device` (construct the new `nn.Linear` then `.to(linear.weight.device, linear.weight.dtype)` before copying in values, so the copy never silently upcasts/downcasts). `build_pruned_mlp` checks `hasattr` for each of the four required attributes first, raising `AttributeError(f"mlp is missing required attribute {name!r}")` for the first missing one.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage5_real_pruning_benchmark.py -v`
Expected: PASS (7/7)

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage5_real_pruning_benchmark.py members/alex_wu/tests/test_stage5_real_pruning_benchmark.py
git commit -m "feat(alex-wu): stage 5 - real MLP resize helpers for the pruning benchmark"
```

---

## Task 2: Orchestration (`main`) — real benchmark run

**Files:**
- Modify: `members/alex_wu/experiments/stage5_real_pruning_benchmark.py`

**Interfaces:**
- Consumes: `build_pruned_mlp` (Task 1); `resolve_device` (`stage0_cardd_baseline`); `CLASS_PROXY_WORDS` (`stage1_jlens_pilot`); `FORCED_CHOICE_PROMPT_TEMPLATE` (`stage2_lens_swap`); `extend_prepared_input` (`stage2e_multi_token_target`); `TARGET_TOKEN_SEQUENCES` (`stage3f_corrected_neuron_attribution`); `load_merged_neuron_lists` (`members.alex_wu.private.scratch_neuron_heatmap_demo`); `load_config`, `load_cardd_split` (`vlm_jspace`); `PINNED_QWEN_3B`, `inspect_qwen_architecture`, `load_qwen_model`, `load_qwen_processor`, `prepare_qwen_input`, `inference_logits` (`vlm_jspace.models.qwen_vl`).
- Produces: `main() -> int`; module constants `LAYER = 34`, `RANDOM_SEED = 0`, `WARMUP_IMAGES = 1`; `RESULTS_PATH`; `HELD_OUT_PATH = Path(__file__).parent.parent / "private" / "scratch_pruning_held_out_images.json"`.

No automated test (orchestration against a real model/dataset, same as every prior stage's `main()`).

- [ ] **Step 1: Implement local `_TORCH_DTYPES`, `score_target_logprob`, and `resolve_results_dir`/`RESULTS_PATH`**

`_TORCH_DTYPES` mirrors every other stage's local copy. `score_target_logprob(model, prepared, target_token_ids, device) -> float` mirrors the scoring tail of `stage3e_two_word_neuron_attribution.joint_ablate_neurons_logprob` (the part after it has logits) but with NO hook: `extended = extend_prepared_input(prepared, target_token_ids)`; `logits = inference_logits(model, extended, device=device)`; sum `F.log_softmax(logits[0, teacher_forcing_start + offset].float(), dim=-1)[token_id]` over `offset, token_id` in `enumerate(target_token_ids)`, where `teacher_forcing_start = prepared.model_inputs["input_ids"].shape[1] - 1` (computed from the UN-extended `prepared`, same as stage3e). `resolve_results_dir`/`RESULTS_PATH` mirror stage4a's own pattern, reading a `STAGE5_RESULTS_DIR` override, ending in `"stage5-real-pruning-benchmark-summary.json"`.

- [ ] **Step 2: Implement `main()`**

1. Load config, `held_out = json.load(HELD_OUT_PATH.open())` (same shape `pruning_validation_v2` reads: `dict[class_name, list[identity]]`), `by_identity = {img.identity: img for img in split.images}`, device, dtype, processor, model, `architecture = inspect_qwen_architecture(model)`, `neuron_data = load_merged_neuron_lists()`.
2. `selected_union = sorted({n for cls in TARGET_TOKEN_SEQUENCES for n in neuron_data.get(cls, {}).get(str(LAYER), {}).get("stable_neurons", [])})` (same union computation `pruning_validation_v2` does, recomputed locally per this project's self-contained-stage convention).
3. Build `prompt` from `CLASS_PROXY_WORDS` via `FORCED_CHOICE_PROMPT_TEMPLATE`, same as every prior stage.
4. `full_param_count = sum(p.numel() for p in model.parameters())`.
5. Define `run_condition(condition_name: str) -> dict`: loops over every `(true_cls, identity)` pair flattened from `held_out` (90 total); for the FIRST one, run one discarded warm-up pass (prepare the image, call `score_target_logprob` once per class, discard the result, do NOT record timing/memory/accuracy for it); for every pair INCLUDING the warm-up one afterward (the warm-up image still gets a real, counted measurement on its second pass — simplest way to both warm up the kernel and not waste an image from the 90), `reset_peak_memory_stats()` if CUDA, `t0 = time.perf_counter()`, run `score_target_logprob` for all 6 classes, `elapsed = time.perf_counter() - t0`, read `torch.cuda.max_memory_allocated()` if CUDA else `None`, `predicted = argmax over classes by logprob`; accumulate per-image `elapsed`, memory, correctness (`predicted == true_cls`), and (for the full condition) store `full_predictions[identity] = predicted` for the later agreement computation; write partial progress to `RESULTS_PATH` every 10 images. Returns a dict with per-image lists plus aggregate `mean`/`std` timing, `mean`/`max` memory, `accuracy` overall and per-class.
6. Run `full_results = run_condition("full")`.
7. Swap: `original_mlp = architecture.decoder_blocks[LAYER].mlp`; `architecture.decoder_blocks[LAYER].mlp = build_pruned_mlp(original_mlp, selected_union)`; if CUDA, `torch.cuda.empty_cache()`.
8. `pruned_param_count = sum(p.numel() for p in model.parameters())`.
9. Run `pruned_results = run_condition("pruned")`, computing agreement against `full_predictions` collected in step 5's full-condition run.
10. Assemble and write the final summary JSON matching the shape in this plan's Experimental Design section, with `_meta.same_process_sequential = true` and `_meta.cuda_available = torch.cuda.is_available()`.

Print one progress line per condition per 10 images (elapsed/ETA), matching every prior stage's console-visibility convention.

- [ ] **Step 3: Add the Colab runner cell-pair**

Append to `members/alex_wu/notebooks/colab_runner.ipynb`, following its established 4-cell pattern (markdown header + "Expected" text, code cell `!git pull origin alex-wu` + `!uv run python -m members.alex_wu.experiments.stage5_real_pruning_benchmark`, markdown "Download" cell, code cell zipping `members/alex_wu/experiments/results/` and downloading it) — read the notebook's existing last section first and match its exact cell-type/ordering pattern, don't invent a new one.

- [ ] **Step 4: Manually verify against a real run**

Run: `CARDD_ROOT=<your path> uv run python -m members.alex_wu.experiments.stage5_real_pruning_benchmark`
Expected: completes without a traceback; `members/alex_wu/experiments/results/stage5-real-pruning-benchmark-summary.json` exists afterward with both `"full"` and `"pruned"` populated. Confirm `parameter_counts.pruned < parameter_counts.full` (Review Focus item 1's attribute-name risk would otherwise crash here, not silently pass). On a CPU-only local run, confirm `gpu_memory_peak_bytes` is `null`/`cuda_available: false` rather than a crash (Review Focus item 4). Confirm `accuracy.pruned.overall` is in the same ballpark as `pruning_validation_v2`'s `selected_only` accuracy (0.644) — note any large discrepancy explicitly rather than treating it as expected.

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage5_real_pruning_benchmark.py members/alex_wu/notebooks/colab_runner.ipynb
git commit -m "feat(alex-wu): stage 5 - orchestrate the real pruning benchmark and save results"
```
