# Stage 3a: Neuron Attribution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For each of CarDD's 6 damage classes, find which individual MLP neurons (not full 2048-dim hidden-state directions) most causally drive that class's forced-choice prediction, at 6 layers spanning the model's full depth, and verify the finding by actually zeroing those neurons and checking the probability really drops more than it does for random neurons.

**Architecture:** A new file, `members/alex_wu/experiments/stage3a_neuron_attribution.py`, imports `CLASS_PROXY_WORDS` and `single_token_candidates` from `stage1_jlens_pilot.py` and `FORCED_CHOICE_PROMPT_TEMPLATE` from `stage2_lens_swap.py`, without modifying either. Two new GPU-dependent primitives mirror `jacobian_vjp_sensitivity`'s shape but target the MLP's `intermediate_size`-dimensional (11008) activation instead of the 2048-dim residual stream: `neuron_gradients` (one backward pass, gradient of a class's log-probability w.r.t. every neuron at once) and `ablate_neurons_logprob` (forward-only, zeroes specific neurons and re-reads the log-probability). Both hook `architecture.decoder_blocks[layer].mlp.down_proj` directly -- the shared `src/vlm_jspace/models/hooks.py` residual-stream hook abstraction only supports whole-decoder-block `[batch, seq, hidden]` outputs (2048-dim), not an internal MLP submodule's 11008-dim activation, so this stage writes its own small, local hook helpers rather than stretching or modifying the shared one. Four pure functions (`top_k_neuron_indices`, `stable_neurons_across_images`, `select_random_control_neurons`, `summarize_ablation_comparison`) carry the real test coverage; `main()` orchestrates both phases over 6 classes x 6 layers and writes one results JSON.

**Tech Stack:** Python 3.11, PyTorch (bf16 model weights; this stage does no `torch.linalg` calls, but any that get added later must solve in float32, matching this project's established bf16-kernel-gap precedent), Hugging Face `transformers` (Qwen2.5-VL-3B-Instruct), pytest, mypy, ruff, uv. Runs on **Colab**, not locally -- Alex's explicit choice for this stage.

**Spec:** This document's own "Experimental Design" section below (informal spec, no separate spec doc -- same convention as every prior Alex-Wu plan on this branch).

## Experimental Design

This is Deliverable 3 of the CCC capstone (neuron attribution), a new research track distinct from the multi-token source/target work in Stage 2d-2g. Confirmed via `transformers.AutoConfig.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")` this session: `num_hidden_layers=36`, `hidden_size=2048`, `intermediate_size=11008`. "Neuron" in this stage means one of the 11008 entries of a decoder layer's MLP intermediate activation. Confirmed this session by reading the real source of both classes involved: `Qwen2_5_VLDecoderLayer.__init__` sets `self.mlp = Qwen2MLP(config)` (the text-decoder layer reuses the base Qwen2 MLP class, not a VL-specific one), and `transformers.models.qwen2.modeling_qwen2.Qwen2MLP.forward` is:

```python
def forward(self, x):
    down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    return down_proj
```

`self.act_fn(self.gate_proj(x)) * self.up_proj(x)` is the `[batch, seq, 11008]` tensor this stage hooks -- it is exactly the input `down_proj` receives, so every primitive in this plan hooks `decoder_blocks[layer].mlp.down_proj` (the attribute path is correct regardless of which MLP class backs it).

**Classes and proxy words** (reuse `CLASS_PROXY_WORDS` from `stage1_jlens_pilot.py` unmodified -- this stage uses the single proxy word per class exactly as Stage 1 established, no multi-token machinery): dent, scratch, crack, glass shatter (" shattered"), lamp broken (" broken"), tire flat (" flat").

**Layers:** `[4, 10, 16, 22, 28, 34]` -- six layers spanning the model's full depth (not just the 28-34 range Stage 2g found best for direction-level steering, because this stage asks a different question: where does a concept first get assembled, not where is it easiest to intervene on).

**Images per class:** 3 real CarDD validation images per class, selected by filtering `load_cardd_split(...).images` for `image.eligible and image.labels == (target_class,)` (a single-label match, to avoid images where two damage types are both present and the attribution would be ambiguous about which one is driving the signal) -- the first 3 such images per class in dataset order. This is a lightweight, exploratory first pass (Alex's own call: light enough to get information quickly, not an exhaustive study), so 3 images is enough to see whether the top neurons are stable or not, not a statistical sample.

**Phase 1 -- gradient ranking (cheap, one backward pass per image/layer):** For each (class, layer, image), compute the gradient of that class's proxy-word log-probability with respect to all 11008 neurons at that layer, in one backward pass (gradient w.r.t. an 11008-dim tensor costs the same single backward call as the existing 2048-dim case elsewhere in this project -- autograd returns the full gradient tensor regardless of its width). Take the top 20 neurons by `|gradient|`. A neuron is "stable" for that (class, layer) if it appears in the top-20 list for at least 2 of the 3 images.

**Phase 2 -- ablation verification (forward-only, no backward pass):** For each (class, layer)'s stable neurons from Phase 1, and an equal-sized set of randomly chosen neurons from the same layer (excluding the stable set, for a clean control), zero that neuron's value in the `down_proj` input (across the whole sequence, not just one position -- a neuron is a persistent, position-independent lookup table entry, so ablating it for only one position would not be testing "this neuron never fires," it would be testing a different, less meaningful question), re-read the class's forced-choice log-probability, and record the drop from the un-ablated baseline. Compare mean drop for stable neurons vs. mean drop for the random control set, per (class, layer).

**Output:** one JSON at `members/alex_wu/experiments/results/stage3a-neuron-attribution-summary.json`, structured as `{class: {layer: {"stable_neurons": [...], "stable_neuron_drops": [...], "control_neuron_drops": [...], "baseline_logprob": float}}}` -- simple enough that later work (damage-region localization, explainability write-ups, pruning follow-ups, fairness checks -- none of which are in scope for this plan) can reuse it without re-running the experiment.

**Execution:** Colab, same pattern as every prior Colab-run stage in this project -- `!git pull origin alex-wu` then `!uv run python -m members.alex_wu.experiments.stage3a_neuron_attribution`. No notebook-specific scaffolding; `main()` is a plain entrypoint like every earlier stage's.

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- Never modify or build on top of `qwen_vl_cardd_demo.ipynb` -- read-only reference, untracked, untouched.
- Never modify `stage1_jlens_pilot.py` or `stage2_lens_swap.py` -- only import from them.
- Never import underscore-prefixed names across modules (e.g. `_generate`, `_TORCH_DTYPES`) -- redefine them locally in the new stage file, matching every prior stage's established convention.
- `src/vlm_jspace/models/hooks.py`'s `scoped_decoder_residual_hooks`/`ResidualHookSpec` is NOT used by this stage -- it validates `hidden.ndim == 3` against whole-decoder-block outputs and has no notion of an internal MLP submodule's activation. This stage writes its own small local hook helpers (Task 1, Task 3) instead of stretching or modifying that shared abstraction.
- `CARDD_ROOT` must be set via the environment variable, never hardcoded into `dev-alex.toml`.
- Full verification loop before every commit: `uv run ruff format`, `uv run ruff check members/alex_wu/`, `uv run mypy src <changed file>`, `uv run pytest members/alex_wu/tests -q` plus the shared `tests/`, `uv run python scripts/check_tracked_files.py`.
- Git commit messages on this branch must NEVER include a "Co-Authored-By: Claude" trailer.
- Results JSON lands in `members/alex_wu/experiments/results/` (already git-excluded).
- GPU-dependent primitives (`neuron_gradients`, `ablate_neurons_logprob`, `main()`) cannot be run or verified in this session (no local GPU execution planned for this stage -- it runs on Colab). Structural checks (ruff, mypy) plus careful manual code-reading against the real `Qwen2MLP.forward` source quoted above are what Task 1 and Task 3 rely on before Alex runs the real thing on Colab; say so plainly in each task's completion notes rather than claiming a verification that didn't happen.

## Review Focus

- **A class whose proxy word is not a single token** -- `single_token_candidates` must be used to validate every `CLASS_PROXY_WORDS` entry before use; a failing class must be skipped with a printed reason, not silently produce a wrong gradient. (In practice all 6 current proxy words are already known single-token from every prior stage, but `main()` must still check, not assume.) Covered by Task 5.
- **Fewer than 3 eligible single-label images exist for a class** -- `main()` must handle this by using however many are found (even zero) and printing a clear skip message, not crashing with an index error. Covered by Task 5.
- **A neuron that is "stable" for one layer happening to also be randomly selected as a control neuron for a different layer** -- the random control selection must exclude only the stable set for the SAME (class, layer), not globally across all layers; Task 2's `select_random_control_neurons` takes the stable set as an explicit exclusion argument per call, so this is structurally impossible to get wrong across calls. Covered by Task 2's own tests.
- **All-tie or degenerate gradients (e.g. a neuron with exactly zero gradient for every image)** -- `top_k_neuron_indices` must still return exactly `k` indices via a stable, deterministic tie-break (PyTorch's `torch.topk` already breaks ties by index order), not crash or return a nondeterministic-length result. Covered by Task 1's tests.
- **Ablating a neuron whose index is out of the random-sample's exclusion set by coincidence equal to a stable neuron from a DIFFERENT class at the same layer** -- not a real failure mode (stable sets are computed and ablated independently per class; a neuron overlapping across classes is a potentially interesting finding, not a bug), explicitly noting this is out of scope so a reader doesn't mistake it for an oversight.

---

### Task 1: `neuron_gradients` and `top_k_neuron_indices` -- per-neuron gradient ranking

**Files:**
- Create: `members/alex_wu/experiments/stage3a_neuron_attribution.py`
- Test: `members/alex_wu/tests/test_stage3a_neuron_attribution.py`

**Interfaces:**
- Produces: `top_k_neuron_indices(gradients: Tensor, k: int) -> list[int]` (pure, tested here). `neuron_gradients(model: nn.Module, prepared: PreparedQwenInput, architecture: QwenArchitecture, *, layer: int, target_token_id: int, final_position: int, device: torch.device) -> Tensor` (GPU-dependent, returns a `[11008]` tensor, not locally run -- manual code review only). Both consumed by Task 5's `main()`.

- [ ] **Step 1: Write the failing test for `top_k_neuron_indices`**

```python
import torch

from members.alex_wu.experiments.stage3a_neuron_attribution import top_k_neuron_indices


def test_top_k_neuron_indices_returns_the_k_largest_by_absolute_value() -> None:
    gradients = torch.tensor([0.1, -5.0, 0.3, 2.0, -0.05, 4.5])
    result = top_k_neuron_indices(gradients, k=3)
    assert result == [1, 5, 3]


def test_top_k_neuron_indices_handles_k_equal_to_length() -> None:
    gradients = torch.tensor([1.0, -2.0, 3.0])
    result = top_k_neuron_indices(gradients, k=3)
    assert sorted(result) == [0, 1, 2]


def test_top_k_neuron_indices_breaks_ties_by_lowest_index_first() -> None:
    gradients = torch.tensor([2.0, 2.0, 2.0, 1.0])
    result = top_k_neuron_indices(gradients, k=2)
    assert result == [0, 1]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage3a_neuron_attribution.py -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError: cannot import name 'top_k_neuron_indices'` -- the module doesn't exist yet.

- [ ] **Step 3: Write `stage3a_neuron_attribution.py` with `top_k_neuron_indices` and `neuron_gradients`**

```python
"""Stage 3a: neuron-level attribution. For each of CarDD's 6 damage
classes, find which individual MLP neurons (not full hidden-state
directions) most causally drive that class's forced-choice prediction, at
several layers spanning the model's full depth. Reuses Stage 1 and Stage
2's tested primitives without modifying them. Runs on Colab.
"""

from __future__ import annotations

import json
import random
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

NEURON_ATTRIBUTION_LAYERS = [4, 10, 16, 22, 28, 34]
IMAGES_PER_CLASS = 3
TOP_K = 20
STABILITY_MIN_IMAGES = 2
RANDOM_SEED = 0


def top_k_neuron_indices(gradients: Tensor, k: int) -> list[int]:
    """The indices of the k neurons with the largest |gradient|, ties broken
    by lowest index first (torch.topk's own tie-break behavior).
    """
    _, indices = torch.topk(gradients.abs(), k)
    return [int(i) for i in indices.tolist()]


def neuron_gradients(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    target_token_id: int,
    final_position: int,
    device: torch.device,
) -> Tensor:
    """The gradient of `target_token_id`'s log-probability at `final_position`
    with respect to every one of the 11008 MLP neurons at `layer`, in one
    real backward pass -- the neuron-level sibling of
    stage1_jlens_pilot.jacobian_vjp_sensitivity, which does the same thing
    for the 2048-dim residual stream direction instead. Hooks
    `architecture.decoder_blocks[layer].mlp.down_proj` directly (see this
    plan's "Experimental Design" section for why: the shared residual-stream
    hook helper in src/vlm_jspace/models/hooks.py only supports whole-
    decoder-block [batch, seq, hidden] outputs, not an internal MLP
    submodule's activation).
    """
    down_proj = architecture.decoder_blocks[layer].mlp.down_proj
    captured: dict[str, Tensor] = {}

    def capture_and_require_grad(
        _module: nn.Module, args: tuple[Tensor, ...]
    ) -> tuple[Tensor, ...]:
        neuron_activation = args[0].detach().requires_grad_(True)
        captured["neurons"] = neuron_activation
        return (neuron_activation, *args[1:])

    handle = down_proj.register_forward_pre_hook(capture_and_require_grad)
    try:
        logits = gradient_logits(model, prepared, device=device)
        log_probability = F.log_softmax(logits[0, final_position].float(), dim=-1)[
            target_token_id
        ]
        (gradient,) = torch.autograd.grad(log_probability, captured["neurons"])
    finally:
        handle.remove()
    return gradient[0, final_position].detach().float().cpu()
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage3a_neuron_attribution.py -v`
Expected: 3 passed (the `top_k_neuron_indices` tests -- `neuron_gradients` has no local test, it is GPU-dependent and reviewed manually; this matches `jacobian_vjp_sensitivity`'s own established precedent of no local unit test for the same structural reason).

- [ ] **Step 5: Manually verify `neuron_gradients` reads correctly against the real `Qwen2MLP.forward` source**

This step is a careful code-reading check, not a run (no GPU in this session for this stage). Re-read `Qwen2MLP.forward` (quoted in this plan's "Experimental Design" section) side by side with `capture_and_require_grad`: confirm `args[0]` in a forward-pre-hook on `down_proj` is exactly `self.act_fn(self.gate_proj(x)) * self.up_proj(x)` -- i.e. the full 11008-dim neuron activation, not `hidden_state` itself (which would be the 2048-dim MLP input, a different and wrong tensor to hook). Confirm this in the ledger with a one-line note that the check was done and what was confirmed, since this cannot be run and verified by execution in this session.

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage3a_neuron_attribution.py members/alex_wu/tests/test_stage3a_neuron_attribution.py
git commit -m "feat(alex-wu): stage 3a - neuron_gradients computes per-neuron gradients via one backward pass"
```

---

### Task 2: `stable_neurons_across_images` and `select_random_control_neurons` -- pure aggregation

**Files:**
- Modify: `members/alex_wu/experiments/stage3a_neuron_attribution.py`
- Test: `members/alex_wu/tests/test_stage3a_neuron_attribution.py`

**Interfaces:**
- Consumes: nothing from Task 1 directly (takes plain `list[list[int]]` / `list[int]` inputs, not `Tensor`s -- keeps this task's logic fully pure and independent of any GPU-dependent type).
- Produces: `stable_neurons_across_images(per_image_top_k: list[list[int]], *, min_images: int) -> list[int]`. `select_random_control_neurons(exclude: list[int], *, intermediate_size: int, count: int, rng: random.Random) -> list[int]`. Both consumed by Task 5's `main()`.

- [ ] **Step 1: Write the failing tests**

```python
import random

from members.alex_wu.experiments.stage3a_neuron_attribution import (
    select_random_control_neurons,
    stable_neurons_across_images,
)


def test_stable_neurons_across_images_keeps_neurons_in_at_least_min_images() -> None:
    per_image = [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    result = stable_neurons_across_images(per_image, min_images=2)
    assert sorted(result) == [2, 3, 4]


def test_stable_neurons_across_images_drops_neurons_seen_only_once() -> None:
    per_image = [[1], [2], [3]]
    result = stable_neurons_across_images(per_image, min_images=2)
    assert result == []


def test_stable_neurons_across_images_handles_empty_input() -> None:
    result = stable_neurons_across_images([], min_images=2)
    assert result == []


def test_select_random_control_neurons_excludes_the_given_set() -> None:
    rng = random.Random(0)
    result = select_random_control_neurons(
        exclude=[0, 1, 2], intermediate_size=10, count=3, rng=rng
    )
    assert len(result) == 3
    assert set(result).isdisjoint({0, 1, 2})


def test_select_random_control_neurons_is_deterministic_for_a_given_rng_seed() -> None:
    result_a = select_random_control_neurons(
        exclude=[], intermediate_size=100, count=5, rng=random.Random(42)
    )
    result_b = select_random_control_neurons(
        exclude=[], intermediate_size=100, count=5, rng=random.Random(42)
    )
    assert result_a == result_b
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage3a_neuron_attribution.py -v`
Expected: FAIL with `ImportError: cannot import name 'stable_neurons_across_images'`.

- [ ] **Step 3: Add the implementation**

```python
def stable_neurons_across_images(
    per_image_top_k: list[list[int]], *, min_images: int
) -> list[int]:
    """Neurons that appear in at least `min_images` of the per-image top-k
    lists -- the Phase 1 -> Phase 2 handoff: a cheap per-image gradient
    ranking is noisy, so only neurons that show up consistently across
    several real images become ablation candidates.
    """
    counts: dict[int, int] = {}
    for image_list in per_image_top_k:
        for neuron in set(image_list):
            counts[neuron] = counts.get(neuron, 0) + 1
    return sorted(neuron for neuron, count in counts.items() if count >= min_images)


def select_random_control_neurons(
    exclude: list[int], *, intermediate_size: int, count: int, rng: random.Random
) -> list[int]:
    """`count` neuron indices drawn from [0, intermediate_size), excluding
    `exclude` -- the control set Phase 2 ablates alongside the stable
    candidates, so "did ablating this neuron hurt the answer" can be
    compared against "does ablating ANY neuron hurt the answer about this
    much by chance".
    """
    candidates = [i for i in range(intermediate_size) if i not in set(exclude)]
    return rng.sample(candidates, count)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage3a_neuron_attribution.py -v`
Expected: 8 passed (3 from Task 1 + 5 new).

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage3a_neuron_attribution.py members/alex_wu/tests/test_stage3a_neuron_attribution.py
git commit -m "feat(alex-wu): stage 3a - stable_neurons_across_images and select_random_control_neurons"
```

---

### Task 3: `ablate_neurons_logprob` -- causal ablation check

**Files:**
- Modify: `members/alex_wu/experiments/stage3a_neuron_attribution.py`
- Test: `members/alex_wu/tests/test_stage3a_neuron_attribution.py`

**Interfaces:**
- Consumes: nothing new from earlier tasks (takes a plain `list[int]` of neuron indices).
- Produces: `ablate_neurons_logprob(model, prepared, architecture, *, layer: int, neuron_indices: list[int], target_token_id: int, final_position: int, device: torch.device) -> float` (GPU-dependent, not locally run -- manual code review only). Consumed by Task 5's `main()`.

- [ ] **Step 1: Add the implementation (no new pure test -- GPU-dependent, same precedent as `neuron_gradients` and the project's existing `jacobian_vjp_sensitivity`)**

```python
def ablate_neurons_logprob(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    neuron_indices: list[int],
    target_token_id: int,
    final_position: int,
    device: torch.device,
) -> float:
    """The log-probability of `target_token_id` at `final_position`, after
    zeroing `neuron_indices` in `layer`'s MLP activation across the WHOLE
    sequence (a neuron is a persistent computation unit, not specific to one
    position -- zeroing it only at final_position would not test "this
    neuron never fires", it would test a different and less meaningful
    question). Forward-only, no backward pass.
    """
    down_proj = architecture.decoder_blocks[layer].mlp.down_proj
    index_tensor = torch.tensor(neuron_indices, dtype=torch.long)

    def zero_neurons(_module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        ablated = args[0].clone()
        ablated[..., index_tensor] = 0.0
        return (ablated, *args[1:])

    handle = down_proj.register_forward_pre_hook(zero_neurons)
    try:
        with torch.no_grad():
            logits = gradient_logits(model, prepared, device=device)
    finally:
        handle.remove()
    log_probability = F.log_softmax(logits[0, final_position].float(), dim=-1)[target_token_id]
    return float(log_probability.item())
```

- [ ] **Step 2: Manually verify against `gradient_logits`'s own gradient-tracking requirement**

`gradient_logits` raises `QwenAdapterError("gradient mode requires torch gradient tracking")` if called outside a grad-enabled context (confirmed this session) -- but `ablate_neurons_logprob` wraps the call in `torch.no_grad()`, which would trip that check. Fix: wrap the call in `torch.enable_grad()` instead of `torch.no_grad()`, discarding the graph afterward without ever calling `.backward()` -- matches this project's own established pattern (every prior stage's logit-only reads, e.g. the Stage 2d/2e/2f baseline-answer checks, use `torch.no_grad()` around `model.generate()` but `torch.enable_grad()` around any `gradient_logits` call, since `gradient_logits` itself demands it regardless of whether a backward pass actually follows). Update the step 1 code: replace `with torch.no_grad():` with `with torch.enable_grad():` around the `gradient_logits` call. Record this correction in the ledger as a `Ruling:` -- the plan's own first-draft code had this wrong and a careful re-read of `gradient_logits`'s contract caught it before any Colab run would have hit the error.

```python
    handle = down_proj.register_forward_pre_hook(zero_neurons)
    try:
        with torch.enable_grad():
            logits = gradient_logits(model, prepared, device=device)
    finally:
        handle.remove()
```

- [ ] **Step 3: Run the full local test suite to confirm nothing else broke**

Run: `uv run pytest members/alex_wu/tests/test_stage3a_neuron_attribution.py -v`
Expected: 8 passed (unchanged from Task 2 -- this task added no new pure tests).

- [ ] **Step 4: Commit**

```bash
git add members/alex_wu/experiments/stage3a_neuron_attribution.py
git commit -m "feat(alex-wu): stage 3a - ablate_neurons_logprob zeroes neurons and re-reads the log-probability"
```

---

### Task 4: `summarize_ablation_comparison` -- pure summary stats

**Files:**
- Modify: `members/alex_wu/experiments/stage3a_neuron_attribution.py`
- Test: `members/alex_wu/tests/test_stage3a_neuron_attribution.py`

**Interfaces:**
- Consumes: nothing from earlier tasks directly (plain `float` lists).
- Produces: `summarize_ablation_comparison(baseline_logprob: float, stable_drops: list[float], control_drops: list[float]) -> dict[str, float]`. Consumed by Task 5's `main()`.

- [ ] **Step 1: Write the failing tests**

```python
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    summarize_ablation_comparison,
)


def test_summarize_ablation_comparison_computes_mean_drops() -> None:
    # stable_drops/control_drops are ALREADY-computed drops (baseline_logprob
    # - ablated_logprob, computed by the caller -- see main()'s own call
    # site), so this is a plain mean of each list, not a baseline-relative
    # computation inside the function itself.
    result = summarize_ablation_comparison(
        baseline_logprob=-1.0,
        stable_drops=[2.0, 3.0],
        control_drops=[0.1, -0.1],
    )
    assert result["mean_stable_drop"] == 2.5
    assert result["mean_control_drop"] == pytest.approx(0.0)
    assert result["stable_minus_control"] == pytest.approx(2.5)


def test_summarize_ablation_comparison_handles_empty_lists() -> None:
    result = summarize_ablation_comparison(
        baseline_logprob=-1.0, stable_drops=[], control_drops=[]
    )
    assert result["mean_stable_drop"] == 0.0
    assert result["mean_control_drop"] == 0.0
    assert result["stable_minus_control"] == 0.0
```

Add `import pytest` to the top of the test file if not already present (needed for `pytest.approx`).

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage3a_neuron_attribution.py -v`
Expected: FAIL with `ImportError: cannot import name 'summarize_ablation_comparison'`.

- [ ] **Step 3: Add the implementation**

```python
def summarize_ablation_comparison(
    baseline_logprob: float, stable_drops: list[float], control_drops: list[float]
) -> dict[str, float]:
    """Mean log-probability drop (baseline minus ablated) for the stable
    candidate neurons vs. an equal-sized random control set, and their
    difference -- a positive `stable_minus_control` means the stable
    neurons hurt the answer more than ablating random neurons does, the
    causal signal Phase 2 exists to check for. `stable_drops`/
    `control_drops` are each-neuron ablated log-probabilities already
    converted to drops (baseline_logprob - ablated_logprob) by the caller,
    OR raw ablated log-probabilities -- this function expects DROPS
    (positive = probability went down), computed by the caller as
    `baseline_logprob - ablate_neurons_logprob(...)` per neuron.
    """
    mean_stable = sum(stable_drops) / len(stable_drops) if stable_drops else 0.0
    mean_control = sum(control_drops) / len(control_drops) if control_drops else 0.0
    return {
        "mean_stable_drop": mean_stable,
        "mean_control_drop": mean_control,
        "stable_minus_control": mean_stable - mean_control,
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage3a_neuron_attribution.py -v`
Expected: 10 passed (8 from Tasks 1-2 + 2 new).

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage3a_neuron_attribution.py members/alex_wu/tests/test_stage3a_neuron_attribution.py
git commit -m "feat(alex-wu): stage 3a - summarize_ablation_comparison computes mean drop vs. control"
```

---

### Task 5: `main()` -- orchestrates both phases over 6 classes x 6 layers

**Files:**
- Modify: `members/alex_wu/experiments/stage3a_neuron_attribution.py`

**Interfaces:**
- Consumes: `neuron_gradients`, `top_k_neuron_indices` (Task 1), `stable_neurons_across_images`, `select_random_control_neurons` (Task 2), `ablate_neurons_logprob` (Task 3), `summarize_ablation_comparison` (Task 4) -- all by their exact signatures above.
- Produces: nothing further consumes `main()` -- it is the entrypoint.

- [ ] **Step 1: Add `main()`**

```python
def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Call the model's own .generate() -- mirrors stage2_lens_swap._generate,
    redefined here per this codebase's own convention of not importing
    underscore-prefixed names across modules.
    """
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 3a neuron attribution experiment")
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
            final_position = int(prepared.positions.final_user[0].item())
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

            # Ablation uses the first image for this class as the real
            # context to measure against -- the stable set was already
            # validated for cross-image consistency in Phase 1, so Phase 2
            # checks the causal effect on one concrete, real example.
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

            comparison = summarize_ablation_comparison(baseline_logprob, stable_drops, control_drops)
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
    output_path = results_dir / "stage3a-neuron-attribution-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run structural verification (no GPU execution -- Colab-only stage)**

Run: `uv run ruff format members/alex_wu/experiments/stage3a_neuron_attribution.py members/alex_wu/tests/test_stage3a_neuron_attribution.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage3a_neuron_attribution.py && uv run pytest members/alex_wu/tests -q && uv run pytest tests -q && uv run python scripts/check_tracked_files.py`
Expected: ruff clean, mypy clean, all pytest suites pass (10 new + the existing shared/alex_wu counts), tracked-files check passes.

- [ ] **Step 3: Commit**

```bash
git add members/alex_wu/experiments/stage3a_neuron_attribution.py
git commit -m "feat(alex-wu): stage 3a - main() runs the 6-class x 6-layer neuron attribution experiment"
```

- [ ] **Step 4: Push and hand off to Alex for the real Colab run**

```bash
git push origin alex-wu
```

Tell Alex: pull on Colab, then `!uv run python -m members.alex_wu.experiments.stage3a_neuron_attribution`, and bring back the real console output and `stage3a-neuron-attribution-summary.json` -- do NOT fabricate what the stable neuron sets or ablation drops turn out to be; this plan's Outcome section (added after the real run) must come from that actual run.

---

## Self-Review

**1. Spec coverage.** Phase 1 (gradient ranking) -> Task 1 + Task 5. Stability filter -> Task 2. Phase 2 (ablation + control) -> Task 3 + Task 5. Summary stats -> Task 4. Output JSON shape -> Task 5. Colab execution, no notebook scaffolding -> Task 5 Step 4. All covered.

**2. Placeholder scan.** No "TBD"/"implement later" language; every step has complete, literal code including the full `main()` body. Checked.

**3. Type consistency.** `neuron_gradients(...) -> Tensor` (Task 1) matches its one call site in `main()` (Task 5), wrapped in `torch.enable_grad()` there exactly as its own docstring implies it needs (gradient computation). `top_k_neuron_indices(gradients: Tensor, k: int) -> list[int]` (Task 1) matches its call `top_k_neuron_indices(gradients, TOP_K)` in Task 5. `stable_neurons_across_images(per_image_top_k: list[list[int]], *, min_images: int) -> list[int]` (Task 2) matches `stable_neurons_across_images(per_image_top_k, min_images=STABILITY_MIN_IMAGES)` in Task 5. `select_random_control_neurons(exclude, *, intermediate_size, count, rng) -> list[int]` (Task 2) matches its call in Task 5 with `intermediate_size=11008` (the real Qwen2.5-VL-3B value, confirmed via AutoConfig this session, not a guess). `ablate_neurons_logprob(..., neuron_indices: list[int], ...) -> float` (Task 3, corrected in Step 2 to use `torch.enable_grad()` not `torch.no_grad()`) matches its per-neuron call sites in Task 5 (`neuron_indices=[neuron]`, a one-element list each call -- Task 5 ablates one neuron at a time to get an individual drop per neuron, matching `summarize_ablation_comparison`'s expectation of one drop value per list entry). `summarize_ablation_comparison(baseline_logprob: float, stable_drops: list[float], control_drops: list[float]) -> dict[str, float]` (Task 4) matches its call in Task 5. Checked, consistent.

**4. Review Focus.** All five listed failure modes (non-single-token proxy word, too few eligible images, control-exclusion scoping, degenerate/tied gradients, cross-class neuron overlap) have an owning task and either a direct test (Task 1, Task 2) or a documented skip-and-print behavior (Task 5) or an explicit out-of-scope note. None left uncovered.

---

## Outcome

*(Left for after the real Colab run. Do not fill in with fabricated numbers -- record the actual stable neuron sets, their sizes per class/layer, and the real `mean_stable_drop` vs `mean_control_drop` comparison from `main()`'s real output and the written JSON. State plainly whether stable neurons showed a bigger ablation drop than random control neurons, class by class and layer by layer -- that comparison is this plan's entire causal claim, and it needs real numbers, not an assumption that Phase 1's gradient ranking "must" have found something causally real.)*
