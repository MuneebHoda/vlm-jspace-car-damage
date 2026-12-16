# Stage 2e: Multi-Token Target Injection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a multi-token TARGET-injection direction (a joint teacher-forced log-probability, computed via one real backward pass) and causally test whether it recovers any of the swap-into success that Stage 2c found to be exactly 0% for CarDD's three two-word classes under the existing single-proxy-word injection method.

**Architecture:** A new sibling file, `members/alex_wu/experiments/stage2e_multi_token_target.py`, imports reusable primitives from `stage1_jlens_pilot.py` (`jacobian_vjp_sensitivity`, `single_token_candidates`, `CLASS_PROXY_WORDS`), `stage2_lens_swap.py` (`apply_swap`, `scoped_swap_hooks`, `swap_succeeded`, `partial_success`, `FORCED_CHOICE_PROMPT_TEMPLATE`), and `stage2d_proxy_validity.py` (`SECONDARY_PROXY_WORDS`), without modifying any of them. One new pure function (`extend_prepared_input`) handles the tensor-extension logic needed to teacher-force a multi-token target and gets full local unit-test coverage. One new GPU-dependent function (`joint_teacher_forced_direction`) computes the actual multi-token direction via a real backward pass -- this and `main()` are verified by actually running them locally (this machine has a working MPS backend, confirmed in a prior spike), not just by structural ruff/mypy checks the way every earlier stage's GPU code had to be, since those only ran on Colab.

**Tech Stack:** Python 3.11, PyTorch (bf16 model weights, float32 for any `torch.linalg` calls), Hugging Face `transformers` (Qwen2.5-VL-3B-Instruct), pytest, mypy, ruff, uv. Runs locally on Apple Silicon via PyTorch's MPS backend -- no Colab cell for this stage.

**Spec:** This document's own "Experimental design" section below (informal spec, no separate spec doc -- same convention as every prior Alex-Wu plan on this branch).

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- Never modify or build on top of `qwen_vl_cardd_demo.ipynb` (Chenxin's notebook) -- read-only reference, untracked, untouched.
- Never modify `stage1_jlens_pilot.py`, `stage2_lens_swap.py`, or `stage2d_proxy_validity.py` -- only import from them.
- No new `colab_runner.ipynb` cell -- this stage's entrypoint (`uv run python -m members.alex_wu.experiments.stage2e_multi_token_target`) is a LOCAL run on this machine's MPS backend, not a Colab cell. This is a deliberate omission, not a missing task.
- `CARDD_ROOT` must be set via the environment variable (pointing at `/Users/wushangming/Desktop/vlm-jspace-car-damage/CarDD_release`, which takes precedence over `dev-alex.toml`) -- never hardcode Alex's personal absolute path into the tracked `dev-alex.toml` file.
- `torch.linalg.solve` (if used anywhere) has no bf16 kernel on CPU, CUDA, or MPS -- solve in float32 and cast back. (This stage's own new code does not use `torch.linalg.solve`, but any future edit that introduces one must follow this rule, per `stage2d_proxy_validity.py`'s own precedent.)
- Full verification loop before every commit: `uv run ruff format`, `uv run ruff check members/alex_wu/`, `uv run mypy src <changed file>`, `uv run pytest members/alex_wu/tests -q` plus the shared `tests/`, `uv run python scripts/check_tracked_files.py`.
- Git commit messages on this branch must NEVER include a "Co-Authored-By: Claude" trailer.
- Results JSON lands in `members/alex_wu/experiments/results/stage2e-multi-token-target-summary.json` (the `results/` directory is already git-excluded).
- New pure-logic code (`extend_prepared_input`) gets real pytest coverage via TDD. The GPU-dependent pieces (`joint_teacher_forced_direction`, `main()`) get REAL local verification this time (model actually loaded and invoked), not just structural checks -- see Task 2 and Task 4.

## Review Focus

- **A `PreparedQwenInput` whose `model_inputs` has no `mm_token_type_ids` key** -- `extend_prepared_input` must not crash; it should extend whatever keys are present and leave the rest of `model_inputs` untouched. Covered by Task 1's tests (one case with the field present, one without).
- **A target token sequence of length 1** -- the multi-token machinery should still produce a sane result (the sum-of-log-probabilities degenerates to a single log-probability) rather than behaving differently for length-1 vs length-2+. Covered by Task 1's shape/value tests generalizing to arbitrary-length sequences, and Task 2's docstring noting the degenerate case explicitly.
- **A target class whose two proxy words tokenize to more than one token each** -- `single_token_candidates` must be used to validate BOTH `CLASS_PROXY_WORDS` and `SECONDARY_PROXY_WORDS` entries for the three two-word classes before attempting to compute a direction; a class that fails validation must be skipped with a printed reason, not silently produce a wrong direction. Covered by Task 4's `main()`.
- **Teacher-forced log-probability computed from the wrong position** -- an off-by-one in indexing `logits[0, final_position + i]` would silently compute the gradient of the wrong token's probability. Covered by Task 2's manual verification step, which prints the actual log-probabilities and requires them to be finite, real numbers (not NaN, not wildly implausible), and by Task 3's causal test actually measuring whether the resulting direction produces the target class's answer at all -- a systematically wrong index would show up as a complete inability to ever succeed, distinguishable from a working-but-ineffective direction by checking a few raw `swapped_answer` strings by eye during the real run.
- **Running this on a machine without `CARDD_ROOT`/MPS set up** -- `main()` must raise the same clear `SystemExit` every prior stage raises when `config.paths.cardd_root is None`, not a confusing stack trace. Already the existing behavior of every prior stage's `main()`; Task 4 preserves it by following the same pattern.

---

### Task 1: `extend_prepared_input` -- teacher-forced tensor extension (pure, locally testable)

**Files:**
- Create: `members/alex_wu/experiments/stage2e_multi_token_target.py`
- Test: `members/alex_wu/tests/test_stage2e_multi_token_target.py`

**Interfaces:**
- Consumes: `PreparedQwenInput` (from `vlm_jspace.models.qwen_vl`, unmodified).
- Produces: `extend_prepared_input(prepared: PreparedQwenInput, target_token_ids: Sequence[int]) -> PreparedQwenInput`. Used by Task 2's `joint_teacher_forced_direction`.

- [ ] **Step 1: Write the failing tests**

Create `members/alex_wu/tests/test_stage2e_multi_token_target.py`:

```python
"""Unit tests for Stage 2e's multi-token target-injection pure-logic pieces."""

from __future__ import annotations

import torch

from members.alex_wu.experiments.stage2e_multi_token_target import extend_prepared_input
from vlm_jspace.models.qwen_vl import PreparedQwenInput, QwenSequencePositions


def _positions() -> QwenSequencePositions:
    # A minimal real instance -- extend_prepared_input never reads or
    # modifies `positions`, it only needs to pass the same object through.
    return QwenSequencePositions(final_user=torch.tensor([2]))


def test_extend_prepared_input_appends_token_ids_to_input_ids_and_mask() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10, 20])
    assert torch.equal(result.model_inputs["input_ids"], torch.tensor([[1, 2, 3, 10, 20]]))
    assert torch.equal(result.model_inputs["attention_mask"], torch.tensor([[1, 1, 1, 1, 1]]))


def test_extend_prepared_input_extends_mm_token_type_ids_with_zeros_when_present() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "mm_token_type_ids": torch.tensor([[1, 1, 0]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10, 20])
    assert torch.equal(result.model_inputs["mm_token_type_ids"], torch.tensor([[1, 1, 0, 0, 0]]))


def test_extend_prepared_input_works_without_mm_token_type_ids() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10, 20])
    assert "mm_token_type_ids" not in result.model_inputs


def test_extend_prepared_input_preserves_other_model_input_keys_unchanged() -> None:
    pixel_values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "pixel_values": pixel_values,
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10])
    assert torch.equal(result.model_inputs["pixel_values"], pixel_values)


def test_extend_prepared_input_handles_a_single_token_target() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [99])
    assert torch.equal(result.model_inputs["input_ids"], torch.tensor([[1, 2, 3, 99]]))


def test_extend_prepared_input_preserves_positions_object() -> None:
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
        positions=_positions(),
    )
    result = extend_prepared_input(prepared, [10])
    assert result.positions is prepared.positions
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage2e_multi_token_target.py -v`
Expected: FAIL with `ModuleNotFoundError` (the module doesn't exist yet)

- [ ] **Step 3: Write the implementation**

Create `members/alex_wu/experiments/stage2e_multi_token_target.py`:

```python
"""Stage 2e: can a multi-token TARGET direction -- computed via a joint
teacher-forced log-probability, one real backward pass -- recover any of
the swap-into success Stage 2c found to be exactly 0% for CarDD's three
two-word classes (lamp broken, tire flat, glass shatter) under the
existing single-proxy-word injection? Reuses Stage 1, Stage 2, and
Stage 2d's tested primitives without modifying any of them. Runs locally
on this machine's MPS backend, not on Colab.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vlm_jspace.models.qwen_vl import PreparedQwenInput


def extend_prepared_input(
    prepared: PreparedQwenInput, target_token_ids: Sequence[int]
) -> PreparedQwenInput:
    """Append `target_token_ids` to the end of `input_ids` (and extend
    `attention_mask` with 1s, and `mm_token_type_ids` with 0s -- text-token
    type -- if that field is present), leaving every other `model_inputs`
    key untouched. This simulates the model having just been handed those
    tokens as the next ones in the sequence (teacher forcing), so a
    downstream forward pass's logits at each new position are the model's
    real next-token predictions conditioned on everything before them,
    including any earlier appended target tokens.
    """
    targets = torch.tensor(
        [list(target_token_ids)],
        device=prepared.model_inputs["input_ids"].device,
        dtype=prepared.model_inputs["input_ids"].dtype,
    )
    extended = dict(prepared.model_inputs)
    extended["input_ids"] = torch.cat([extended["input_ids"], targets], dim=1)
    extended["attention_mask"] = torch.cat(
        [
            extended["attention_mask"],
            torch.ones_like(targets, dtype=extended["attention_mask"].dtype),
        ],
        dim=1,
    )
    if "mm_token_type_ids" in extended:
        type_ids = extended["mm_token_type_ids"]
        extended["mm_token_type_ids"] = torch.cat(
            [type_ids, torch.zeros_like(targets, dtype=type_ids.dtype)], dim=1
        )
    return PreparedQwenInput(model_inputs=extended, positions=prepared.positions)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage2e_multi_token_target.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: Lint, typecheck**

Run: `uv run ruff format members/alex_wu/experiments/stage2e_multi_token_target.py members/alex_wu/tests/test_stage2e_multi_token_target.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2e_multi_token_target.py`
Expected: all clean

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage2e_multi_token_target.py members/alex_wu/tests/test_stage2e_multi_token_target.py
git commit -m "feat(alex-wu): stage 2e - extend_prepared_input teacher-forces a target token sequence"
```

---

### Task 2: `joint_teacher_forced_direction` -- the real backward pass (GPU-dependent, locally verified)

**Files:**
- Modify: `members/alex_wu/experiments/stage2e_multi_token_target.py`

**Interfaces:**
- Consumes: `extend_prepared_input` (Task 1); `ResidualHookSpec`, `scoped_decoder_residual_hooks` (from `vlm_jspace.models.hooks`, unmodified); `gradient_logits` (from `vlm_jspace.models.qwen_vl`, unmodified).
- Produces: `joint_teacher_forced_direction(model, prepared, architecture, *, source_layer: int, target_token_ids: Sequence[int], final_position: int, device: torch.device) -> Tensor`. Used by Task 3 (manual verification) and Task 4's `main()`.

- [ ] **Step 1: Write the implementation**

This function cannot be meaningfully unit-tested without a real loaded model (same reason `jacobian_vjp_sensitivity` itself has no local unit test) -- it is verified by Step 2 below, a real local invocation, not a pytest. Add to `members/alex_wu/experiments/stage2e_multi_token_target.py`:

```python
from typing import Any, cast

import torch.nn.functional as F
from torch import Tensor, nn

from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.models.qwen_vl import QwenArchitecture, gradient_logits


def joint_teacher_forced_direction(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    source_layer: int,
    target_token_ids: Sequence[int],
    final_position: int,
    device: torch.device,
) -> Tensor:
    """The multi-token sibling of stage1_jlens_pilot.jacobian_vjp_sensitivity:
    one real backward pass of the TEACHER-FORCED JOINT log-probability of
    generating `target_token_ids` in sequence right after `final_position`,
    with respect to the hidden state at `source_layer`, position
    `final_position`. For target_token_ids = [t1, t2, ...], the logit
    predicting t1 is at position final_position (conditioned on everything
    up to and including the original prompt), the logit predicting t2 is at
    position final_position + 1 (conditioned on t1 now being in context,
    via teacher forcing), and so on -- the sum of each token's real
    log-probability at its own position is the joint sequence
    log-probability. With a single-token target this degenerates to one
    term, matching jacobian_vjp_sensitivity's own single-token gradient in
    spirit (though expressed as a log-probability rather than a raw logit).
    """
    extended = extend_prepared_input(prepared, target_token_ids)
    spec = ResidualHookSpec(name="source", layer=source_layer)
    with scoped_decoder_residual_hooks(
        architecture.decoder_blocks, [spec], mode="gradient", gradient_root_layer=source_layer
    ) as trace:
        logits = gradient_logits(model, extended, device=device)
        log_probability = cast(Tensor, 0.0)
        for offset, token_id in enumerate(target_token_ids):
            position_logits = logits[0, final_position + offset].float()
            log_probability = log_probability + F.log_softmax(position_logits, dim=-1)[token_id]
        (gradient,) = torch.autograd.grad(log_probability, trace.activations["source"])
    return gradient[0, final_position].detach().float().cpu()
```

- [ ] **Step 2: Manually verify locally against the real model**

This is the local equivalent of every prior stage's "manual Colab run" -- actually invoke the function once and read the output, since this machine can run the model.

```bash
CARDD_ROOT=/Users/wushangming/Desktop/vlm-jspace-car-damage/CarDD_release uv run python -c "
import torch
from PIL import Image
from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS, single_token_candidates
from members.alex_wu.experiments.stage2d_proxy_validity import SECONDARY_PROXY_WORDS
from members.alex_wu.experiments.stage2e_multi_token_target import joint_teacher_forced_direction
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import PINNED_QWEN_3B, inspect_qwen_architecture, load_qwen_model, load_qwen_processor, prepare_qwen_input

config = load_config('members/alex_wu/experiments/dev-alex.toml')
device = resolve_device(config.model.device)
processor = load_qwen_processor(PINNED_QWEN_3B)
model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=torch.bfloat16)
architecture = inspect_qwen_architecture(model)
split = load_cardd_split(config.paths.cardd_root, 'validation')
image = next(img for img in split.images if img.eligible)
pil_image = Image.open(config.paths.cardd_root / image.relative_path).convert('RGB')
tokenizer = processor.tokenizer
labels = ', '.join(f'\"{l}\"' for l in CLASS_PROXY_WORDS)
prompt = f'Look at the damage on the car in this image. Choose exactly ONE label from this list that best describes it: {labels}. Respond with ONLY that exact label, copied verbatim from the list -- no extra words, no punctuation, no explanation.'
prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
final_position = int(prepared.positions.final_user[0].item())
candidates = single_token_candidates(tokenizer, (SECONDARY_PROXY_WORDS['lamp broken'], CLASS_PROXY_WORDS['lamp broken']))
target_ids = [candidates[SECONDARY_PROXY_WORDS['lamp broken']], candidates[CLASS_PROXY_WORDS['lamp broken']]]
with torch.enable_grad():
    direction = joint_teacher_forced_direction(model, prepared, architecture, source_layer=32, target_token_ids=target_ids, final_position=final_position, device=device)
print('direction shape:', tuple(direction.shape))
print('direction norm:', direction.norm().item())
assert direction.shape == (2048,)
assert direction.norm().item() > 0 and direction.norm().item() < 1000
print('PASS: joint_teacher_forced_direction produces a sane direction')
"
```

Expected: prints `direction shape: (2048,)`, a finite positive norm, and `PASS: ...` -- no exceptions, no NaN.

- [ ] **Step 3: Lint, typecheck, full test suite (confirms Task 1's tests still pass after the new imports)**

Run: `uv run ruff format members/alex_wu/experiments/stage2e_multi_token_target.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2e_multi_token_target.py && uv run pytest members/alex_wu/tests -q`
Expected: all clean, all tests pass (6 from Task 1 + whatever the shared suite had)

- [ ] **Step 4: Commit**

```bash
git add members/alex_wu/experiments/stage2e_multi_token_target.py
git commit -m "feat(alex-wu): stage 2e - joint_teacher_forced_direction computes a multi-token target via one real backward pass"
```

---

### Task 3: `TargetInjectionTrial` + aggregation -- recording and summarizing trials (pure, locally testable)

**Files:**
- Modify: `members/alex_wu/experiments/stage2e_multi_token_target.py`
- Test: `members/alex_wu/tests/test_stage2e_multi_token_target.py`

**Interfaces:**
- Consumes: nothing from Tasks 1-2.
- Produces:
  - `TargetInjectionTrial` -- a `NamedTuple` with fields `source_class: str`, `layer: int`, `target_class: str`, `succeeded: bool`, `partial_succeeded: bool`. Used by Task 4's `main()`.
  - `aggregate_target_injection(trials: Sequence[TargetInjectionTrial], layers: Sequence[int]) -> dict[str, dict[str, float]]` -- `{layer: {"total", "success_rate", "partial_success_rate"}}`, pooled across every trial at that layer (source class and target class don't matter for this stage's own aggregation shape, since every trial here already has a source class in {dent, scratch} and a target in the three two-word classes by construction). Used by Task 4's `main()`.

- [ ] **Step 1: Write the failing tests**

Add to `members/alex_wu/tests/test_stage2e_multi_token_target.py`:

```python
from members.alex_wu.experiments.stage2e_multi_token_target import (
    TargetInjectionTrial,
    aggregate_target_injection,
)


def test_aggregate_target_injection_computes_rates_per_layer() -> None:
    trials = [
        TargetInjectionTrial(
            source_class="dent",
            layer=32,
            target_class="lamp broken",
            succeeded=True,
            partial_succeeded=True,
        ),
        TargetInjectionTrial(
            source_class="scratch",
            layer=32,
            target_class="tire flat",
            succeeded=False,
            partial_succeeded=True,
        ),
        TargetInjectionTrial(
            source_class="dent",
            layer=34,
            target_class="glass shatter",
            succeeded=False,
            partial_succeeded=False,
        ),
    ]
    result = aggregate_target_injection(trials, [32, 34])
    assert result["32"] == {"total": 2, "success_rate": 0.5, "partial_success_rate": 1.0}
    assert result["34"] == {"total": 1, "success_rate": 0.0, "partial_success_rate": 0.0}


def test_aggregate_target_injection_zero_trials_is_zero_not_division_error() -> None:
    result = aggregate_target_injection([], [32])
    assert result["32"] == {"total": 0, "success_rate": 0.0, "partial_success_rate": 0.0}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage2e_multi_token_target.py -k aggregate_target_injection -v`
Expected: FAIL with `ImportError: cannot import name 'TargetInjectionTrial'`

- [ ] **Step 3: Write the implementation**

Add to `members/alex_wu/experiments/stage2e_multi_token_target.py` (extend the `typing` import to add `NamedTuple`):

```python
from typing import Any, NamedTuple, cast


class TargetInjectionTrial(NamedTuple):
    """One (image, layer, target_class) trial's outcome using the new
    joint-teacher-forced target direction. Every trial in this stage has a
    source class in {dent, scratch} (chosen because Stage 2c already shows
    these swap away easily regardless of target) and a target class in the
    three two-word classes -- so, unlike Stage 2c/2d, there is no separate
    per-source-class or per-condition breakdown here; aggregate_target_injection
    pools across source and target class, keeping only layer as a dimension.
    """

    source_class: str
    layer: int
    target_class: str
    succeeded: bool
    partial_succeeded: bool


def aggregate_target_injection(
    trials: Sequence[TargetInjectionTrial], layers: Sequence[int]
) -> dict[str, dict[str, float]]:
    """Strict and partial success rate per layer, pooled across every
    (source, target) pair -- the number to compare directly against Stage
    2c's known baseline for this same slice of the data (dent/scratch
    sources, two-word targets): 0% strict at both layers, 11.1%/66.7%
    partial at layers 32/34.
    """
    counts = {layer: {"total": 0, "succeeded": 0, "partial_succeeded": 0} for layer in layers}
    for trial in trials:
        bucket = counts[trial.layer]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        str(layer): {
            "total": counts[layer]["total"],
            "success_rate": (
                counts[layer]["succeeded"] / counts[layer]["total"]
                if counts[layer]["total"]
                else 0.0
            ),
            "partial_success_rate": (
                counts[layer]["partial_succeeded"] / counts[layer]["total"]
                if counts[layer]["total"]
                else 0.0
            ),
        }
        for layer in layers
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage2e_multi_token_target.py -v`
Expected: PASS (8 passed -- 6 from Task 1 + 2 new)

- [ ] **Step 5: Lint, typecheck, full test suite**

Run: `uv run ruff format members/alex_wu/experiments/stage2e_multi_token_target.py members/alex_wu/tests/test_stage2e_multi_token_target.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2e_multi_token_target.py && uv run pytest members/alex_wu/tests -q && uv run pytest tests -q`
Expected: all clean, all tests pass

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage2e_multi_token_target.py members/alex_wu/tests/test_stage2e_multi_token_target.py
git commit -m "feat(alex-wu): stage 2e - TargetInjectionTrial and per-layer aggregation"
```

---

### Task 4: `main()` -- run the 18-image, 108-trial local experiment

**Files:**
- Modify: `members/alex_wu/experiments/stage2e_multi_token_target.py`

**Interfaces:**
- Consumes: `joint_teacher_forced_direction` (Task 2); `TargetInjectionTrial`, `aggregate_target_injection` (Task 3); from `stage2_lens_swap.py`: `apply_swap`, `scoped_swap_hooks`, `swap_succeeded`, `partial_success`, `FORCED_CHOICE_PROMPT_TEMPLATE`; from `stage1_jlens_pilot.py`: `CLASS_PROXY_WORDS`, `jacobian_vjp_sensitivity`, `single_token_candidates`; from `stage2d_proxy_validity.py`: `SECONDARY_PROXY_WORDS`; from `vlm_jspace`: `load_config`, `load_cardd_split`, `PINNED_QWEN_3B`, `load_qwen_model`, `load_qwen_processor`, `inspect_qwen_architecture`, `prepare_qwen_input`; from `stage0_cardd_baseline.py`: `resolve_device`.
- Produces: `main() -> int`, writes `members/alex_wu/experiments/results/stage2e-multi-token-target-summary.json`.

- [ ] **Step 1: Add the known-images constant and the local `_TORCH_DTYPES`/`_generate` helpers**

Add to `members/alex_wu/experiments/stage2e_multi_token_target.py`, after the imports:

```python
import json
from pathlib import Path

from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    jacobian_vjp_sensitivity,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import (
    FORCED_CHOICE_PROMPT_TEMPLATE,
    apply_swap,
    partial_success,
    scoped_swap_hooks,
    swap_succeeded,
)
from members.alex_wu.experiments.stage2d_proxy_validity import SECONDARY_PROXY_WORDS
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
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

# The 18 Stage 2c images whose baseline (source) class is dent or scratch --
# both already shown by Stage 2c's own data to swap away easily regardless
# of target, so isolating the target side of the multi-token question here
# doesn't get confounded by source-side resistance. Hardcoded from the real
# Stage 2c run transcript, same precedent Stage 2d already established.
KNOWN_EASY_SOURCE_IMAGES: list[tuple[int, str]] = [
    (54, "dent"),
    (59, "dent"),
    (83, "dent"),
    (84, "dent"),
    (86, "dent"),
    (130, "dent"),
    (149, "dent"),
    (156, "dent"),
    (157, "dent"),
    (17, "scratch"),
    (24, "scratch"),
    (25, "scratch"),
    (97, "scratch"),
    (105, "scratch"),
    (107, "scratch"),
    (109, "scratch"),
    (110, "scratch"),
    (137, "scratch"),
]

TWO_WORD_TARGET_CLASSES = ["lamp broken", "tire flat", "glass shatter"]
TARGET_INJECTION_LAYERS = [32, 34]

# Stage 2c's own baseline for this exact slice of its data (source class in
# {dent, scratch}, target class one of the three two-word classes) -- quoted
# here, not re-derived, so the comparison in this stage's own printed output
# doesn't require looking anything up separately.
STAGE_2C_BASELINE = {
    "32": {"total": 54, "success_rate": 0.0, "partial_success_rate": 6 / 54},
    "34": {"total": 54, "success_rate": 0.0, "partial_success_rate": 36 / 54},
}


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Call the model's own .generate() -- mirrors stage2_lens_swap._generate,
    redefined here per this codebase's own convention of not importing
    underscore-prefixed names across modules.
    """
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))
```

- [ ] **Step 2: Write `main()`**

Add to `members/alex_wu/experiments/stage2e_multi_token_target.py`:

```python
def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 2e target-injection experiment")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    images_by_id = {image.image_id: image for image in split.images}

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    secondary_words = tuple(SECONDARY_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words + secondary_words)
    for target_class in TWO_WORD_TARGET_CLASSES:
        for word in (CLASS_PROXY_WORDS[target_class], SECONDARY_PROXY_WORDS[target_class]):
            if word not in candidates:
                print(
                    f"##### {target_class}: proxy word {word!r} is not single-token, "
                    "trials for this target will be skipped #####"
                )

    layers = TARGET_INJECTION_LAYERS
    trials: list[TargetInjectionTrial] = []
    results: list[dict[str, object]] = []

    for image_id, source_class in KNOWN_EASY_SOURCE_IMAGES:
        image = images_by_id[image_id]
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")

        source_word = CLASS_PROXY_WORDS[source_class]
        if source_word not in candidates:
            print(f"##### image={image.identity}: source proxy word not single-token, skipping")
            continue

        labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
        prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
        final_position = int(prepared.positions.final_user[0].item())

        print(f"##### image={image.identity}: source={source_class!r} #####")
        per_layer: dict[str, object] = {}
        image_result: dict[str, object] = {
            "image": image.identity,
            "source_class": source_class,
            "per_layer": per_layer,
        }
        for layer in layers:
            with torch.enable_grad():
                source_direction = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=candidates[source_word],
                    final_position=final_position,
                    device=device,
                )
            source_unit = (source_direction / source_direction.norm()).to(
                device=device, dtype=dtype
            )
            layer_module = architecture.decoder_blocks[layer]

            per_target: dict[str, object] = {}
            for target_class in TWO_WORD_TARGET_CLASSES:
                primary_word = CLASS_PROXY_WORDS[target_class]
                secondary_word = SECONDARY_PROXY_WORDS[target_class]
                if primary_word not in candidates or secondary_word not in candidates:
                    print(
                        f"  layer {layer} target={target_class!r}: proxy word not single-token, skipping"
                    )
                    continue
                target_token_ids = [candidates[secondary_word], candidates[primary_word]]

                with torch.enable_grad():
                    target_direction = joint_teacher_forced_direction(
                        model,
                        prepared,
                        architecture,
                        source_layer=layer,
                        target_token_ids=target_token_ids,
                        final_position=final_position,
                        device=device,
                    )
                target_unit = (target_direction / target_direction.norm()).to(
                    device=device, dtype=dtype
                )

                with scoped_swap_hooks({layer_module: (source_unit, target_unit)}):
                    with torch.no_grad():
                        swapped_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                input_length = prepared.on(device)["input_ids"].shape[1]
                swapped_answer = tokenizer.batch_decode(
                    swapped_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                succeeded = swap_succeeded(swapped_answer, target_class)
                partially_succeeded = partial_success(swapped_answer, primary_word)

                print(
                    f"  layer {layer} target={target_class!r}: swapped_answer={swapped_answer!r} "
                    f"succeeded={succeeded} partial={partially_succeeded}"
                )
                per_target[target_class] = {
                    "swapped_answer": swapped_answer,
                    "succeeded": succeeded,
                    "partial_succeeded": partially_succeeded,
                }
                trials.append(
                    TargetInjectionTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        succeeded=succeeded,
                        partial_succeeded=partially_succeeded,
                    )
                )
            per_layer[str(layer)] = per_target
        results.append(image_result)

    summary_by_layer = aggregate_target_injection(trials, layers)

    print(f"\n##### summary over {len(results)} images, {len(trials)} total trials #####")
    for layer in layers:
        new_stats = summary_by_layer[str(layer)]
        baseline_stats = STAGE_2C_BASELINE[str(layer)]
        print(
            f"  layer {layer}: NEW method {new_stats['success_rate']:.1%} strict, "
            f"{new_stats['partial_success_rate']:.1%} partial, over {int(new_stats['total'])} trials "
            f"-- Stage 2c baseline was {baseline_stats['success_rate']:.1%} strict, "
            f"{baseline_stats['partial_success_rate']:.1%} partial, over {int(baseline_stats['total'])} trials"
        )

    summary: dict[str, object] = {
        "num_images": len(results),
        "num_trials": len(trials),
        "layers": layers,
        "summary_by_layer": summary_by_layer,
        "stage_2c_baseline": STAGE_2C_BASELINE,
        "results": results,
    }
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2e-multi-token-target-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Structural verification**

Run: `uv run ruff format members/alex_wu/experiments/stage2e_multi_token_target.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2e_multi_token_target.py`
Expected: all clean (confirms every imported name resolves and types check)

Run: `uv run pytest members/alex_wu/tests -q && uv run pytest tests -q`
Expected: all still pass

Run: `uv run python scripts/check_tracked_files.py`
Expected: passes

- [ ] **Step 4: Run the real experiment locally**

This is the local equivalent of every prior stage's Colab run. Unlike every prior stage, this one can actually be executed and verified end to end right now, on this machine:

```bash
CARDD_ROOT=/Users/wushangming/Desktop/vlm-jspace-car-damage/CarDD_release uv run python -m members.alex_wu.experiments.stage2e_multi_token_target
```

Expected: one `##### image=... source=... #####` block per evaluated image, each followed by `layer N target=...: swapped_answer=... succeeded=... partial=...` lines, ending with a `##### summary over 18 images, 108 total trials #####` block comparing the new method's rates against Stage 2c's quoted baseline per layer, then `wrote summary to .../stage2e-multi-token-target-summary.json`. Takes roughly 25-30 minutes based on the spike's per-trial timing (an estimate, not a promise -- record the real wall-clock time in the Outcome section below).

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage2e_multi_token_target.py
git commit -m "feat(alex-wu): stage 2e - main() runs the 18-image target-injection comparison locally"
```

---

## Self-review

**1. Spec coverage.**
- Multi-token target direction via joint teacher-forced log-probability, one backward pass → `joint_teacher_forced_direction` (Task 2), validated by a real local invocation (Task 2 Step 2). Covered.
- `extend_prepared_input` handles the `mm_token_type_ids` extension discovered in the spike → Task 1's implementation and its dedicated test (`test_extend_prepared_input_extends_mm_token_type_ids_with_zeros_when_present`) plus the no-field case. Covered.
- Scope: 18 known easy-source images x 2 layers x 3 two-word targets = 108 trials, matching the known Stage 2c baseline's own 108 trials → `KNOWN_EASY_SOURCE_IMAGES` (18 entries) x `TARGET_INJECTION_LAYERS` (2) x `TWO_WORD_TARGET_CLASSES` (3) in Task 4's `main()`. Covered.
- Target token order matches the class's natural word order (secondary word first, then primary word) → Task 4's `target_token_ids = [candidates[secondary_word], candidates[primary_word]]`. Covered.
- Baseline numbers quoted, not re-derived → `STAGE_2C_BASELINE` constant in Task 4 Step 1, used directly in the printed summary. Covered.
- Runs locally, not Colab, no new notebook cell → stated explicitly in Global Constraints and Task 4 Step 4; no notebook-editing task exists in this plan. Covered.
- `CARDD_ROOT` via environment variable, not hardcoded into `dev-alex.toml` → Task 2 Step 2 and Task 4 Step 4 both set it via `CARDD_ROOT=... uv run ...` inline, never editing the tracked TOML file. Covered.
- Neither `stage1_jlens_pilot.py`, `stage2_lens_swap.py`, nor `stage2d_proxy_validity.py` modified → every reference across all four tasks is an import; no task's Files section lists any of them as Modify. Covered.

**2. Placeholder scan.** No "TBD"/"implement later"/"handle appropriately" language; every step has literal, complete code including the full `main()` body and the full manual-verification script. Checked.

**3. Type consistency.** `extend_prepared_input(prepared: PreparedQwenInput, target_token_ids: Sequence[int]) -> PreparedQwenInput` (Task 1) matches its one call site inside `joint_teacher_forced_direction` (Task 2). `joint_teacher_forced_direction(model, prepared, architecture, *, source_layer, target_token_ids, final_position, device) -> Tensor` (Task 2) matches its call site in Task 4's `main()` exactly by keyword, and its manual-verification invocation in Task 2 Step 2. `TargetInjectionTrial`'s five fields (Task 3) match every construction site in Task 4's `main()` by keyword. `aggregate_target_injection(trials, layers) -> dict[str, dict[str, float]]` (Task 3) matches its call site in Task 4 (`aggregate_target_injection(trials, layers)`) and the shape Task 4 reads back out (`summary_by_layer[str(layer)]["success_rate"]` etc., matching `STAGE_2C_BASELINE`'s own shape for the side-by-side comparison print). Checked, consistent.

**4. Review Focus.** All five listed failure modes (missing `mm_token_type_ids`, single-token-length degenerate case, un-single-token two-word class proxy words, off-by-one position indexing, missing `CARDD_ROOT` locally) have an owning task and either a direct test (Task 1) or a documented manual-verification/skip-and-print answer (Task 2, Task 4). None left uncovered.

---

## Outcome

**The first real run (18 images, 108 trials) had a critical bug and its numbers are void.** `joint_teacher_forced_direction` read the appended target tokens' log-probabilities from `final_position` (`positions.final_user`), but `extend_prepared_input` appends those tokens after `prepared`'s REAL end of sequence -- several positions later, once chat-template/assistant-prefix boilerplate (`. <|im_end|> \n <|im_start|> assistant \n`, confirmed 5 tokens on a real prompt) is counted. The appended tokens therefore had zero causal influence on the computed scalar: `extend_prepared_input` was a no-op in practice, and the "joint teacher-forced log-probability" was actually just two single-word lens log-probabilities read from fixed template positions, unconditioned on each other. This was caught by a fresh-context final review (see the SDD ledger) and confirmed independently against a real prepared input. The first run's headline numbers (31.5% strict @ L32, 40.7% strict @ L34, vs Stage 2c's 0% baseline) must be discarded -- they were never testing the mechanism this plan describes.

**Fix**: extract `_teacher_forcing_start(prepared)` (the prepared input's real end-of-sequence index) and use it, not `final_position`, to index the appended tokens' logits; keep `final_position` only as the gradient's tap point, which remains valid since causal attention lets every later position's logits depend on it.

**The corrected real run** (same 18 images, 108 trials, re-run after the fix; source-class baseline audit added during the fix pass found zero mismatches, ruling out source-labeling drift as a confound):

| layer | NEW method strict | NEW method partial | Stage 2c baseline strict | Stage 2c baseline partial |
|---|---|---|---|---|
| 32 | 0.0% (0/54) | 0.0% (0/54) | 0.0% | 11.1% |
| 34 | 1.9% (1/54) | 1.9% (1/54) | 0.0% | 66.7% |

Per two-word target class (pooled across both source classes, 18 trials/layer/target): glass shatter 0/18 both layers, lamp broken 0/18 both layers, tire flat 0/18 at L32 and 1/18 at L34. Nearly every trial's swapped answer was simply `"crack"` regardless of which target was intended, at both layers, across almost every image -- the swap is removing the source concept but not injecting anything resembling the intended target.

**Why**: a follow-up diagnostic (same image, layer 32) compared gradient norms at the same `final_position` tap point: the established single-position method (`jacobian_vjp_sensitivity`, reading the logit at `final_position` itself) produced norm 0.668 for `" dent"`; `joint_teacher_forced_direction`'s single-token degenerate case (reading from `_teacher_forcing_start`, 5 positions downstream) produced norm 0.0017 for `" broken"` -- about 400x smaller, with the attenuation already present in the single-token case (not caused by summing two tokens). This points to vanishing/saturated gradient signal across the span between the tap point and the readout position, likely because the model is highly confident about the deterministic chat-template tokens in between, pushing the relevant `log_softmax` terms into their low-gradient regime.

**Second fix, with Alex's approval to pursue it**: moved the gradient's tap point from `final_position` to `_teacher_forcing_start` as well (not just the log-probability readout). A direct norm comparison at the same image confirmed the hypothesis: tapping at `final_position` gave norm 0.0014 (the collapsed first-fix result above); tapping at `_teacher_forcing_start` instead gave norm 0.547 -- in the same range as the established single-position method's 0.668 for a different word, eliminating the ~400x attenuation. `final_position` is no longer used by `joint_teacher_forced_direction` at all (removed from its signature); source's own `jacobian_vjp_sensitivity` tap point is unchanged.

**The twice-corrected real run** (same 18 images, 108 trials, re-run after the tap-point fix; source-class baseline audit again found zero mismatches):

| layer | NEW method strict | Stage 2c baseline strict |
|---|---|---|
| 32 | **63.0% (34/54)** | 0.0% |
| 34 | **57.4% (31/54)** | 0.0% |

Per two-word target class (pooled across both source classes, 18 trials/layer/target):

| target class | layer 32 | layer 34 |
|---|---|---|
| glass shatter | **100.0%** (18/18) | **100.0%** (18/18) |
| lamp broken | 83.3% (15/18) | 50.0% (9/18) |
| tire flat | 5.6% (1/18) | 22.2% (4/18) |

**Conclusion**: the joint-teacher-forced-log-probability mechanism DOES recover substantial two-word-target swap-success once BOTH bugs are fixed (reading the appended tokens' log-probabilities from their real position, and tapping the gradient at that same position rather than `final_user`) -- a genuine, large, well-diagnosed effect, not an artifact of the kind that discredited the first run. The improvement is highly uneven across classes: glass shatter goes from Stage 2c's 0% to a clean 100% at both layers; lamp broken recovers substantially (50-83%); tire flat barely moves (6-22%), remaining the hardest class in every stage of this project so far (also the worst performer in Stage 2d's source-side experiment). This means the method works well for classes whose two-token joint log-probability carries a clean, learnable gradient signal, but not uniformly -- tire flat's resistance looks like a property of that specific class/token pair, not a remaining implementation defect.

No images or target classes were skipped (every two-word class's proxy words tokenized to single tokens; every source proxy word did too). Wall-clock time was not precisely instrumented for either corrected run; each completed within the plan's ~20-30 minute estimate for 108 trials on the local M4/MPS backend.
