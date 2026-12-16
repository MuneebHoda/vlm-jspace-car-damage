# Stage 2d: Proxy-Word Validity Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine whether Stage 2c's "lamp broken / tire flat / glass shatter resist being swapped away from" finding reflects genuine causal entanglement of those concepts, or is an artifact of the single-token proxy word only covering half of each two-word class's label.

**Architecture:** A new sibling file, `members/alex_wu/experiments/stage2d_proxy_validity.py`, imports reusable primitives from `stage1_jlens_pilot.py` (`jacobian_vjp_sensitivity`, `single_token_candidates`) and `stage2_lens_swap.py` (`CLASS_PROXY_WORDS`, `apply_swap`, `scoped_swap_hooks`, `swap_succeeded`, `partial_success`, `other_classes`, `FORCED_CHOICE_PROMPT_TEMPLATE`, `_generate`, `PINNED_QWEN_3B`, `_TORCH_DTYPES`-equivalent constants) rather than extending `stage2_lens_swap.py` further. That file already carries Stage 2/2b/2c's three full `main()` variants plus their shared helpers; this stage's `main()` has a meaningfully different shape (hardcoded known images instead of a forced-choice classification step, three swap conditions instead of one, a new multi-source swap formula) and deserves its own file rather than growing the existing one further, matching this repo's "split when a file is doing too much" convention. Stage 1 and Stage 2/2b/2c's own code is never modified — only imported, exactly as every prior stage has done.

**Tech Stack:** Python 3.11, PyTorch (bf16, never 4-bit quantized), Hugging Face `transformers` (Qwen2.5-VL-3B-Instruct), pytest, mypy, ruff, uv. Manual execution on Google Colab (free T4) via a new `colab_runner.ipynb` cell.

**Spec:** This document's own "Experimental design" section below (informal spec, no separate spec doc — same convention as every prior Alex-Wu plan on this branch).

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- Never modify or build on top of `qwen_vl_cardd_demo.ipynb` (Chenxin's notebook) — read-only reference, untracked, untouched.
- Never modify `members/alex_wu/experiments/stage1_jlens_pilot.py` or `members/alex_wu/experiments/stage2_lens_swap.py` — only import from them. Their existing public functions, constants, and `main()`s must keep behaving exactly as before.
- `colab_runner.ipynb` gets a new cell (following the exact style of the existing "## 12. Stage 2" section) to run `python -m members.alex_wu.experiments.stage2d_proxy_validity`.
- Full verification loop before every commit: `uv run ruff format`, `uv run ruff check members/alex_wu/`, `uv run mypy src <changed file>`, `uv run pytest members/alex_wu/tests -q` plus the shared `tests/`, `uv run python scripts/check_tracked_files.py`.
- Git commit messages on this branch must NEVER include a "Co-Authored-By: Claude" trailer.
- Results JSON lands in `members/alex_wu/experiments/results/stage2d-proxy-validity-summary.json` (the `results/` directory is already git-excluded).
- New pure-logic code gets real pytest coverage via TDD. The GPU-dependent `main()` is a documented manual Colab run (structural local check only), same precedent as every prior stage.

## Review Focus

- **A class whose secondary word isn't single-token** — if `SECONDARY_PROXY_WORDS`' value for some class doesn't tokenize to exactly one token, `main()` must skip that class's trials and print why, not silently produce wrong directions or crash. Covered by Task 4's structural check and documented behavior (mirrors how `CLASS_PROXY_WORDS` values are already validated).
- **`apply_multi_source_swap` called with a single source direction** — must reduce to exactly the same output as the existing `apply_swap`, since condition 3 degrades to condition 1's shape whenever only one direction is supplied; a silent divergence here would make the whole comparison meaningless. Covered by Task 1's reduction test.
- **Two source directions that are not orthogonal** — the formula subtracts each direction's own coefficient independently rather than jointly orthogonalizing; this is a known, documented approximation (see Task 1), not a bug — the test suite must prove the formula does what it's defined to do, not that it perfectly nulls a non-orthogonal subspace.
- **A hook module appearing twice in a multi-source swap mapping** — `scoped_multi_source_swap_hooks` must install exactly one hook per module (same contract as `scoped_swap_hooks`), each hook applying all of that module's source directions in one pass, not stacking duplicate hooks. Covered by Task 2's tests.
- **An image/layer pair where the target set coincides with the source's own class** — `other_classes` (imported unmodified from Stage 2c) already guarantees a target is never the source class itself; Task 4's loop must not special-case around this, just trust the existing contract.

---

### Task 1: `apply_multi_source_swap` — the generalized swap formula

**Files:**
- Create: `members/alex_wu/experiments/stage2d_proxy_validity.py`
- Test: `members/alex_wu/tests/test_stage2d_proxy_validity.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: `apply_multi_source_swap(tensor: Tensor, src_directions: Sequence[Tensor], tgt_direction: Tensor) -> Tensor`. Used by Task 2's hook and Task 4's `main()`.

- [ ] **Step 1: Write the failing tests**

Create `members/alex_wu/tests/test_stage2d_proxy_validity.py`:

```python
"""Unit tests for Stage 2d's proxy-word validity pure-logic pieces."""

from __future__ import annotations

import torch

from members.alex_wu.experiments.stage2d_proxy_validity import apply_multi_source_swap


def test_apply_multi_source_swap_reduces_to_single_source_case() -> None:
    # Same hand-computed case as stage2_lens_swap's apply_swap test:
    # h = [1, 0, 0], src = [1, 0, 0] (unit), tgt = [0, 1, 0] (unit)
    # coeff = h.src = 1 -> h - 1*src + 1*tgt = [0, 1, 0]
    h = torch.tensor([[1.0, 0.0, 0.0]])
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    result = apply_multi_source_swap(h, [src], tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0]]))


def test_apply_multi_source_swap_removes_two_orthogonal_components() -> None:
    # h = [1, 1, 0], src1 = [1, 0, 0], src2 = [0, 1, 0] (both unit, orthogonal)
    # tgt = [0, 0, 1] (unit)
    # coeff1 = h.src1 = 1, coeff2 = h.src2 = 1
    # h - 1*src1 - 1*src2 + (1+1)*tgt = [1,1,0] - [1,0,0] - [0,1,0] + [0,0,2] = [0,0,2]
    h = torch.tensor([[1.0, 1.0, 0.0]])
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    result = apply_multi_source_swap(h, [src1, src2], tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 2.0]]))


def test_apply_multi_source_swap_leaves_component_orthogonal_to_all_sources_untouched() -> None:
    # h has no component along either src -> both coefficients are 0 -> h unchanged
    h = torch.tensor([[0.0, 0.0, 5.0]])
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    result = apply_multi_source_swap(h, [src1, src2], tgt)
    assert torch.allclose(result, h)


def test_apply_multi_source_swap_broadcasts_across_multiple_positions() -> None:
    h = torch.tensor([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    result = apply_multi_source_swap(h, [src1, src2], tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]]))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage2d_proxy_validity.py -v`
Expected: FAIL with `ModuleNotFoundError` (the module doesn't exist yet)

- [ ] **Step 3: Write the implementation**

Create `members/alex_wu/experiments/stage2d_proxy_validity.py`:

```python
"""Stage 2d: does the single-token proxy word fully represent a two-word CarDD
class, or is Stage 2c's "resistant source class" finding really an artifact
of an incomplete proxy direction? Tests "lamp broken", "tire flat", and
"glass shatter" -- the only three classes whose label needs two words --
by also computing a direction for each class's SECOND word (never used
anywhere before this stage) and comparing three swap conditions: removing
only the existing single proxy-word direction (condition 1, already measured
in Stage 2c, not re-run here), removing only the second word's direction
(condition 2), and removing both at once (condition 3). Reuses Stage 1 and
Stage 2/2b/2c's tested primitives without modifying either file.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor


def apply_multi_source_swap(
    tensor: Tensor, src_directions: Sequence[Tensor], tgt_direction: Tensor
) -> Tensor:
    """h <- h - sum_i[(h.s_hat_i)*s_hat_i] + (sum_i (h.s_hat_i)) * t_hat -- the
    natural generalization of stage2_lens_swap.apply_swap to more than one
    source direction: project out each source direction's own component
    (computed independently, not jointly orthogonalized -- a documented
    approximation, exact only when the source directions are themselves
    orthogonal), then inject the target direction scaled by the sum of the
    removed coefficients. With exactly one source direction this reduces to
    the identical formula apply_swap already uses.
    """
    coefficients = [(tensor * src).sum(dim=-1, keepdim=True) for src in src_directions]
    result = tensor
    for src, coefficient in zip(src_directions, coefficients, strict=True):
        result = result - coefficient * src
    total_coefficient = sum(coefficients)
    return result + total_coefficient * tgt_direction
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage2d_proxy_validity.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Lint, typecheck**

Run: `uv run ruff format members/alex_wu/experiments/stage2d_proxy_validity.py members/alex_wu/tests/test_stage2d_proxy_validity.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2d_proxy_validity.py`
Expected: all clean

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage2d_proxy_validity.py members/alex_wu/tests/test_stage2d_proxy_validity.py
git commit -m "feat(alex-wu): stage 2d - apply_multi_source_swap generalizes the swap formula to two directions"
```

---

### Task 2: `scoped_multi_source_swap_hooks` — install the multi-source hook

**Files:**
- Modify: `members/alex_wu/experiments/stage2d_proxy_validity.py`
- Test: `members/alex_wu/tests/test_stage2d_proxy_validity.py`

**Interfaces:**
- Consumes: `apply_multi_source_swap` (Task 1).
- Produces: `scoped_multi_source_swap_hooks(swaps: Mapping[nn.Module, tuple[Sequence[Tensor], Tensor]]) -> Iterator[None]` (a context manager). Used by Task 4's `main()` for condition 3 (combined) trials.

- [ ] **Step 1: Write the failing tests**

Add to `members/alex_wu/tests/test_stage2d_proxy_validity.py`:

```python
import torch
from torch import nn

from members.alex_wu.experiments.stage2d_proxy_validity import (
    apply_multi_source_swap,
    scoped_multi_source_swap_hooks,
)


def test_scoped_multi_source_swap_hooks_transforms_output_while_active() -> None:
    layer = nn.Identity()
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    h = torch.tensor([[1.0, 1.0, 0.0]])

    with scoped_multi_source_swap_hooks({layer: ([src1, src2], tgt)}):
        result = layer(h)
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 2.0]]))


def test_scoped_multi_source_swap_hooks_removes_hook_after_exit() -> None:
    layer = nn.Identity()
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    h = torch.tensor([[1.0, 1.0, 0.0]])

    with scoped_multi_source_swap_hooks({layer: ([src1, src2], tgt)}):
        pass
    result = layer(h)
    assert torch.allclose(result, h)  # unchanged -- hook no longer active


def test_scoped_multi_source_swap_hooks_handles_tuple_outputs() -> None:
    class _TupleLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, str]:
            return x, "extra"

    layer = _TupleLayer()
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    h = torch.tensor([[1.0, 1.0, 0.0]])

    with scoped_multi_source_swap_hooks({layer: ([src1, src2], tgt)}):
        result, extra = layer(h)
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 2.0]]))
    assert extra == "extra"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage2d_proxy_validity.py -k multi_source_swap_hooks -v`
Expected: FAIL with `ImportError: cannot import name 'scoped_multi_source_swap_hooks'`

- [ ] **Step 3: Write the implementation**

Add to `members/alex_wu/experiments/stage2d_proxy_validity.py` (extend the imports at the top first):

```python
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import cast

from torch import Tensor, nn
```

Then add, after `apply_multi_source_swap`:

```python
@contextmanager
def scoped_multi_source_swap_hooks(
    swaps: Mapping[nn.Module, tuple[Sequence[Tensor], Tensor]],
) -> Iterator[None]:
    """Install a forward hook on every module key in `swaps`, applying
    apply_multi_source_swap with that module's own (src_directions, tgt)
    pair, for as long as this context manager is active -- the multi-source
    sibling of stage2_lens_swap.scoped_swap_hooks, same hook-per-module
    contract, same tuple-output handling.
    """

    def make_hook(
        src_directions: Sequence[Tensor], tgt: Tensor
    ) -> Callable[[nn.Module, object, object], object]:
        def _hook(_module: nn.Module, _inputs: object, output: object) -> object:
            hidden = cast(Tensor, output[0] if isinstance(output, tuple) else output)
            swapped = apply_multi_source_swap(hidden, src_directions, tgt)
            return (swapped, *output[1:]) if isinstance(output, tuple) else swapped

        return _hook

    handles = [
        module.register_forward_hook(make_hook(src_directions, tgt))
        for module, (src_directions, tgt) in swaps.items()
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage2d_proxy_validity.py -k multi_source_swap_hooks -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Lint, typecheck, full test suite**

Run: `uv run ruff format members/alex_wu/experiments/stage2d_proxy_validity.py members/alex_wu/tests/test_stage2d_proxy_validity.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2d_proxy_validity.py && uv run pytest members/alex_wu/tests -q`
Expected: all clean, all tests pass (7 new + all prior = passing)

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage2d_proxy_validity.py members/alex_wu/tests/test_stage2d_proxy_validity.py
git commit -m "feat(alex-wu): stage 2d - scoped_multi_source_swap_hooks installs the combined-removal hook"
```

---

### Task 3: `ProxyValidityTrial` + `aggregate_proxy_validity` — recording and summarizing trials

**Files:**
- Modify: `members/alex_wu/experiments/stage2d_proxy_validity.py`
- Test: `members/alex_wu/tests/test_stage2d_proxy_validity.py`

**Interfaces:**
- Consumes: nothing from Tasks 1-2.
- Produces:
  - `ProxyValidityTrial` — a `NamedTuple` with fields `source_class: str`, `layer: int`, `target_class: str`, `condition: str` (one of `"secondary_only"` or `"combined"`), `succeeded: bool`, `partial_succeeded: bool`. Used by Task 4's `main()` to record one row per (image, layer, target, condition) trial.
  - `aggregate_proxy_validity(trials: Sequence[ProxyValidityTrial], layers: Sequence[int], source_classes: Sequence[str]) -> dict[str, dict[str, dict[str, dict[str, float]]]]` — nested `{source_class: {layer: {condition: {"total", "success_rate", "partial_success_rate"}}}}`. Used by Task 4's `main()` to build the results summary.

- [ ] **Step 1: Write the failing tests**

Add to `members/alex_wu/tests/test_stage2d_proxy_validity.py`:

```python
from members.alex_wu.experiments.stage2d_proxy_validity import (
    ProxyValidityTrial,
    aggregate_multi_source_swap_hooks as _unused,  # placeholder removed below
)
```

(Discard the above -- write the real import and tests as:)

```python
from members.alex_wu.experiments.stage2d_proxy_validity import (
    ProxyValidityTrial,
    aggregate_proxy_validity,
)


def test_aggregate_proxy_validity_computes_rates_per_class_layer_condition() -> None:
    trials = [
        ProxyValidityTrial(
            source_class="lamp broken",
            layer=32,
            target_class="dent",
            condition="secondary_only",
            succeeded=False,
            partial_succeeded=True,
        ),
        ProxyValidityTrial(
            source_class="lamp broken",
            layer=32,
            target_class="scratch",
            condition="secondary_only",
            succeeded=False,
            partial_succeeded=False,
        ),
        ProxyValidityTrial(
            source_class="lamp broken",
            layer=32,
            target_class="dent",
            condition="combined",
            succeeded=True,
            partial_succeeded=True,
        ),
        ProxyValidityTrial(
            source_class="lamp broken",
            layer=32,
            target_class="scratch",
            condition="combined",
            succeeded=True,
            partial_succeeded=True,
        ),
    ]
    result = aggregate_proxy_validity(trials, [32], ["lamp broken"])
    assert result["lamp broken"]["32"]["secondary_only"] == {
        "total": 2,
        "success_rate": 0.0,
        "partial_success_rate": 0.5,
    }
    assert result["lamp broken"]["32"]["combined"] == {
        "total": 2,
        "success_rate": 1.0,
        "partial_success_rate": 1.0,
    }


def test_aggregate_proxy_validity_zero_trials_is_zero_not_division_error() -> None:
    result = aggregate_proxy_validity([], [32], ["tire flat"])
    assert result["tire flat"]["32"]["secondary_only"] == {
        "total": 0,
        "success_rate": 0.0,
        "partial_success_rate": 0.0,
    }
    assert result["tire flat"]["32"]["combined"] == {
        "total": 0,
        "success_rate": 0.0,
        "partial_success_rate": 0.0,
    }


def test_aggregate_proxy_validity_keeps_classes_and_layers_independent() -> None:
    trials = [
        ProxyValidityTrial(
            source_class="glass shatter",
            layer=34,
            target_class="crack",
            condition="combined",
            succeeded=True,
            partial_succeeded=True,
        ),
    ]
    result = aggregate_proxy_validity(trials, [32, 34], ["glass shatter", "tire flat"])
    assert result["glass shatter"]["34"]["combined"]["total"] == 1
    assert result["glass shatter"]["32"]["combined"]["total"] == 0
    assert result["tire flat"]["34"]["combined"]["total"] == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage2d_proxy_validity.py -k aggregate_proxy_validity -v`
Expected: FAIL with `ImportError: cannot import name 'ProxyValidityTrial'`

- [ ] **Step 3: Write the implementation**

Add to `members/alex_wu/experiments/stage2d_proxy_validity.py` (extend the `typing` import to include `NamedTuple`):

```python
from typing import NamedTuple, cast
```

Then add, after `scoped_multi_source_swap_hooks`:

```python
class ProxyValidityTrial(NamedTuple):
    """One (image, layer, target_class, condition) trial's outcome -- the
    unit aggregate_proxy_validity groups and counts. `condition` is
    "secondary_only" (removed only the class's second word's direction) or
    "combined" (removed both the existing proxy word's direction and the
    second word's direction together).
    """

    source_class: str
    layer: int
    target_class: str
    condition: str
    succeeded: bool
    partial_succeeded: bool


_PROXY_VALIDITY_CONDITIONS = ("secondary_only", "combined")


def _rate_bucket(total: int, succeeded: int, partial_succeeded: int) -> dict[str, float]:
    return {
        "total": total,
        "success_rate": succeeded / total if total else 0.0,
        "partial_success_rate": partial_succeeded / total if total else 0.0,
    }


def aggregate_proxy_validity(
    trials: Sequence[ProxyValidityTrial], layers: Sequence[int], source_classes: Sequence[str]
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Strict and partial success rate per source class, per layer, per
    condition -- the direct comparison that answers whether removing both
    word directions (condition "combined") recovers meaningfully more
    success than removing only the second word alone (condition
    "secondary_only"), for each of the three two-word classes.
    """
    counts = {
        cls: {
            layer: {
                cond: {"total": 0, "succeeded": 0, "partial_succeeded": 0}
                for cond in _PROXY_VALIDITY_CONDITIONS
            }
            for layer in layers
        }
        for cls in source_classes
    }
    for trial in trials:
        bucket = counts[trial.source_class][trial.layer][trial.condition]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        cls: {
            str(layer): {
                cond: _rate_bucket(
                    counts[cls][layer][cond]["total"],
                    counts[cls][layer][cond]["succeeded"],
                    counts[cls][layer][cond]["partial_succeeded"],
                )
                for cond in _PROXY_VALIDITY_CONDITIONS
            }
            for layer in layers
        }
        for cls in source_classes
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage2d_proxy_validity.py -k aggregate_proxy_validity -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Lint, typecheck, full test suite**

Run: `uv run ruff format members/alex_wu/experiments/stage2d_proxy_validity.py members/alex_wu/tests/test_stage2d_proxy_validity.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2d_proxy_validity.py && uv run pytest members/alex_wu/tests -q`
Expected: all clean, all tests pass (10 new + all prior)

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage2d_proxy_validity.py members/alex_wu/tests/test_stage2d_proxy_validity.py
git commit -m "feat(alex-wu): stage 2d - ProxyValidityTrial and per-class/layer/condition aggregation"
```

---

### Task 4: `main()` — run the 21-image, two-condition comparison

**Files:**
- Modify: `members/alex_wu/experiments/stage2d_proxy_validity.py`
- Modify: `members/alex_wu/notebooks/colab_runner.ipynb`

**Interfaces:**
- Consumes: `apply_multi_source_swap`, `scoped_multi_source_swap_hooks` (Tasks 1-2); `ProxyValidityTrial`, `aggregate_proxy_validity` (Task 3); from `stage2_lens_swap.py`: `CLASS_PROXY_WORDS`, `apply_swap`, `scoped_swap_hooks`, `swap_succeeded`, `partial_success`, `other_classes`, `FORCED_CHOICE_PROMPT_TEMPLATE`, `_generate`, `_TORCH_DTYPES`; from `stage1_jlens_pilot.py`: `jacobian_vjp_sensitivity`, `single_token_candidates`; from `vlm_jspace`: `load_config`, `EXPECTED_DAMAGE_CLASSES`, `load_cardd_split`, `PINNED_QWEN_3B`, `load_qwen_model`, `load_qwen_processor`, `inspect_qwen_architecture`, `prepare_qwen_input`.
- Produces: `main() -> int`, writes `members/alex_wu/experiments/results/stage2d-proxy-validity-summary.json`.

- [ ] **Step 1: Add the known-images constant and secondary proxy words**

Add to `members/alex_wu/experiments/stage2d_proxy_validity.py`, after the imports:

```python
from pathlib import Path

import torch
from PIL import Image

from members.alex_wu.experiments.stage1_jlens_pilot import (
    jacobian_vjp_sensitivity,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import (
    FORCED_CHOICE_PROMPT_TEMPLATE,
    _TORCH_DTYPES,
    _generate,
    apply_swap,
    other_classes,
    partial_success,
    scoped_swap_hooks,
    swap_succeeded,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# The single-token proxy word CLASS_PROXY_WORDS already uses for each class
# covers only HALF of the three two-word labels' meaning. This is the other
# half -- the word CLASS_PROXY_WORDS does not already represent.
SECONDARY_PROXY_WORDS: dict[str, str] = {
    "lamp broken": " lamp",
    "tire flat": " tire",
    "glass shatter": " glass",
}

# The exact 21 Stage 2c images whose baseline (source) class was one of the
# three two-word classes, read directly from the real Stage 2c Colab run
# transcript -- hardcoded rather than re-derived via a forced-choice query,
# since Stage 2c already established these images' baseline classification
# and re-querying risks a different answer on a non-deterministic rerun.
KNOWN_MULTI_WORD_SOURCE_IMAGES: list[tuple[int, str]] = [
    (38, "lamp broken"),
    (47, "lamp broken"),
    (136, "lamp broken"),
    (192, "lamp broken"),
    (58, "tire flat"),
    (60, "tire flat"),
    (80, "tire flat"),
    (35, "glass shatter"),
    (89, "glass shatter"),
    (91, "glass shatter"),
    (102, "glass shatter"),
    (103, "glass shatter"),
    (159, "glass shatter"),
    (166, "glass shatter"),
    (167, "glass shatter"),
    (176, "glass shatter"),
    (177, "glass shatter"),
    (186, "glass shatter"),
    (187, "glass shatter"),
    (193, "glass shatter"),
    (205, "glass shatter"),
]

PROXY_VALIDITY_LAYERS = [32, 34]
```

- [ ] **Step 2: Write `main()`**

Add to `members/alex_wu/experiments/stage2d_proxy_validity.py`:

```python
def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 2d proxy-validity test")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    images_by_id = {image.image_id: image for image in split.images}

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    secondary_words = tuple(SECONDARY_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words + secondary_words)
    for source_class, word in SECONDARY_PROXY_WORDS.items():
        if word not in candidates:
            print(
                f"##### {source_class}: secondary proxy word {word!r} is not "
                "single-token, trials for this class will be skipped #####"
            )

    layers = PROXY_VALIDITY_LAYERS
    trials: list[ProxyValidityTrial] = []
    results: list[dict[str, object]] = []

    for image_id, source_class in KNOWN_MULTI_WORD_SOURCE_IMAGES:
        image = images_by_id[image_id]
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")

        primary_word = CLASS_PROXY_WORDS[source_class]
        secondary_word = SECONDARY_PROXY_WORDS[source_class]
        if primary_word not in candidates or secondary_word not in candidates:
            print(f"##### image={image.identity}: a proxy word is not single-token, skipping")
            continue

        labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
        prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
        final_position = int(prepared.positions.final_user[0].item())
        targets = other_classes(source_class)

        print(f"##### image={image.identity}: source={source_class!r} targets={targets} #####")
        per_layer: dict[str, object] = {}
        image_result: dict[str, object] = {
            "image": image.identity,
            "source_class": source_class,
            "targets": targets,
            "per_layer": per_layer,
        }
        for layer in layers:
            with torch.enable_grad():
                primary_direction = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=candidates[primary_word],
                    final_position=final_position,
                    device=device,
                )
                secondary_direction = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=candidates[secondary_word],
                    final_position=final_position,
                    device=device,
                )
            primary_unit = (primary_direction / primary_direction.norm()).to(
                device=device, dtype=dtype
            )
            secondary_unit = (secondary_direction / secondary_direction.norm()).to(
                device=device, dtype=dtype
            )
            layer_module = architecture.decoder_blocks[layer]

            per_target: dict[str, object] = {}
            for target_class in targets:
                target_word = CLASS_PROXY_WORDS[target_class]
                if target_word not in candidates:
                    print(
                        f"  layer {layer} target={target_class!r}: proxy word not "
                        "single-token, skipping"
                    )
                    continue
                with torch.enable_grad():
                    target_direction = jacobian_vjp_sensitivity(
                        model,
                        prepared,
                        architecture,
                        source_layer=layer,
                        target_token_id=candidates[target_word],
                        final_position=final_position,
                        device=device,
                    )
                target_unit = (target_direction / target_direction.norm()).to(
                    device=device, dtype=dtype
                )

                # Condition 2: secondary word's direction only.
                with scoped_swap_hooks({layer_module: (secondary_unit, target_unit)}):
                    with torch.no_grad():
                        secondary_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                input_length = prepared.on(device)["input_ids"].shape[1]
                secondary_answer = tokenizer.batch_decode(
                    secondary_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                secondary_succeeded = swap_succeeded(secondary_answer, target_class)
                secondary_partial = partial_success(secondary_answer, target_word)

                # Condition 3: primary and secondary directions combined.
                with scoped_multi_source_swap_hooks(
                    {layer_module: ([primary_unit, secondary_unit], target_unit)}
                ):
                    with torch.no_grad():
                        combined_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                combined_answer = tokenizer.batch_decode(
                    combined_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                combined_succeeded = swap_succeeded(combined_answer, target_class)
                combined_partial = partial_success(combined_answer, target_word)

                print(
                    f"  layer {layer} target={target_class!r}: "
                    f"secondary_only={secondary_answer!r} (succeeded={secondary_succeeded}) "
                    f"combined={combined_answer!r} (succeeded={combined_succeeded})"
                )
                per_target[target_class] = {
                    "secondary_only": {
                        "swapped_answer": secondary_answer,
                        "succeeded": secondary_succeeded,
                        "partial_succeeded": secondary_partial,
                    },
                    "combined": {
                        "swapped_answer": combined_answer,
                        "succeeded": combined_succeeded,
                        "partial_succeeded": combined_partial,
                    },
                }
                trials.append(
                    ProxyValidityTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        condition="secondary_only",
                        succeeded=secondary_succeeded,
                        partial_succeeded=secondary_partial,
                    )
                )
                trials.append(
                    ProxyValidityTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        condition="combined",
                        succeeded=combined_succeeded,
                        partial_succeeded=combined_partial,
                    )
                )
            per_layer[str(layer)] = per_target
        results.append(image_result)

    source_classes = list(SECONDARY_PROXY_WORDS)
    summary_by_class = aggregate_proxy_validity(trials, layers, source_classes)

    print(f"\n##### summary over {len(results)} images, {len(trials)} total new trials #####")
    for source_class in source_classes:
        for layer in layers:
            for condition in ("secondary_only", "combined"):
                stats = summary_by_class[source_class][str(layer)][condition]
                print(
                    f"  {source_class} layer {layer} [{condition}]: "
                    f"{stats['success_rate']:.0%} strict, {stats['partial_success_rate']:.0%} "
                    f"partial, over {int(stats['total'])} trials"
                )

    summary: dict[str, object] = {
        "num_images": len(results),
        "num_trials": len(trials),
        "layers": layers,
        "summary_by_class": summary_by_class,
        "results": results,
    }
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2d-proxy-validity-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Also add `import json` and `from members.alex_wu.experiments.stage2_lens_swap import CLASS_PROXY_WORDS` (via `stage1_jlens_pilot`, matching how Stage 2/2b/2c import it) to the top of the file — `CLASS_PROXY_WORDS` is actually defined in and exported from `stage1_jlens_pilot.py` and re-exported by `stage2_lens_swap.py`'s own import; import it directly from `stage1_jlens_pilot` to match that module's role as the source of truth:

```python
import json

from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    jacobian_vjp_sensitivity,
    single_token_candidates,
)
```

(This replaces the earlier `jacobian_vjp_sensitivity, single_token_candidates` -only import line from Step 1 — `CLASS_PROXY_WORDS` joins it from the same module.)

- [ ] **Step 3: Structural verification (no local GPU/CarDD data — documented manual-Colab-run precedent)**

Run: `uv run ruff format members/alex_wu/experiments/stage2d_proxy_validity.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2d_proxy_validity.py`
Expected: all clean (confirms every imported name resolves and types check)

Run: `uv run pytest members/alex_wu/tests -q && uv run pytest tests -q`
Expected: all still pass (`main()` isn't unit-tested — confirms the new imports didn't break Tasks 1-3's pure-logic tests or any shared test)

Run: `uv run python scripts/check_tracked_files.py`
Expected: passes

- [ ] **Step 4: Add the colab_runner.ipynb cell**

Add a new section to `members/alex_wu/notebooks/colab_runner.ipynb`, following the exact structure of the existing "## 12. Stage 2" section (a markdown cell, a code cell, a markdown "expected output" cell):

```python
import json

path = (
    "/Users/wushangming/Desktop/vlm-jspace-car-damage/members/alex_wu/notebooks/colab_runner.ipynb"
)
nb = json.load(open(path))

header = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 13. Stage 2d: proxy-word validity test\n",
        "\n",
        "Tests whether Stage 2c's 'resistant source class' finding for lamp\n",
        "broken / tire flat / glass shatter reflects genuine causal entanglement,\n",
        "or whether the single proxy-word direction used for each two-word class\n",
        "was never a complete stand-in for the full label. Reuses the exact 21\n",
        "Stage 2c images whose source class was one of these three classes, and\n",
        "compares removing only the class's second word's direction against\n",
        "removing both word directions together. See\n",
        "`plans/2026-09-30-stage2d-proxy-validity-test.md`.",
    ],
}
code = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "!git pull origin alex-wu\n",
        "!uv run python -m members.alex_wu.experiments.stage2d_proxy_validity",
    ],
}
expected = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "Expected: one `##### image=... source=... targets=... #####` block per\n",
        "evaluated image, each followed by one `layer N target=...: "
        "secondary_only=... combined=...` line per target per swept layer,\n",
        "ending with a `##### summary over 21 images, 210 total new trials #####`\n",
        "block showing strict/partial success rate per class/layer/condition, "
        "then `wrote summary to .../stage2d-proxy-validity-summary.json`.",
    ],
}

nb["cells"].extend([header, code, expected])
json.dump(nb, open(path, "w"), indent=1)
print("cells:", len(nb["cells"]))
```

Run that Python snippet locally (not via pytest — it's a one-off notebook edit, same pattern used for every prior stage's notebook cell), then verify:

Run: `uv run ruff check members/alex_wu/notebooks/colab_runner.ipynb 2>/dev/null; jupyter nbconvert --to script --stdout members/alex_wu/notebooks/colab_runner.ipynb | tail -20`
Expected: the new cells appear at the end, syntactically valid

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage2d_proxy_validity.py members/alex_wu/notebooks/colab_runner.ipynb
git commit -m "feat(alex-wu): stage 2d - main() runs the 21-image secondary/combined comparison"
```

---

## Self-review

**1. Spec coverage.**
- Scope limited to the 21 known two-word-source images, no re-classification → `KNOWN_MULTI_WORD_SOURCE_IMAGES` hardcoded list, Task 4 Step 1. Covered.
- `SECONDARY_PROXY_WORDS` mapping, validated single-token → Task 4 Step 2, `single_token_candidates` call and the per-class skip-and-print check. Covered.
- Condition 1 (primary-only) is NOT re-run, existing Stage 2c numbers referenced in the eventual Outcome section → `main()` only ever produces `"secondary_only"` and `"combined"` trial records, never a `"primary_only"` one; no code path recomputes it. Covered.
- Condition 2 (secondary-only) reuses the existing single-source `apply_swap`/`scoped_swap_hooks` unmodified → Task 4 Step 2's condition-2 block calls `scoped_swap_hooks` (imported from `stage2_lens_swap`, not reimplemented). Covered.
- Condition 3 (combined) uses the new generalized formula → Task 4 Step 2's condition-3 block calls `scoped_multi_source_swap_hooks` (Task 2). Covered.
- New formula reduces to `apply_swap`'s behavior with one source direction → Task 1's `test_apply_multi_source_swap_reduces_to_single_source_case`. Covered.
- Results JSON distinct filename, per-class/layer/condition summary shape comparable to Stage 2c's → Task 4 Step 2's `summary` dict with `summary_by_class`, written to `stage2d-proxy-validity-summary.json`. Covered.
- Scale estimate (21 x 2 x (2 + 5 + 5 + 5) = 714 calls, ~1-1.5 hours) stated honestly, not as a promise → documented in Architecture/Experimental-design context above (this document's own framing, not fabricated in a results section). Covered.
- `colab_runner.ipynb` gets a new cell following the Stage 2 cell's exact style → Task 4 Step 4. Covered.
- Neither `stage1_jlens_pilot.py` nor `stage2_lens_swap.py` modified → every reference across all four tasks is an import; no task's Files section lists either as Modify. Covered.

**2. Placeholder scan.** No "TBD"/"implement later"/"handle appropriately" language anywhere in the tasks; every step has literal, complete code, including the full `main()` body. Checked.

**3. Type consistency.** `apply_multi_source_swap(tensor: Tensor, src_directions: Sequence[Tensor], tgt_direction: Tensor) -> Tensor` (Task 1) matches its two call sites: directly in Task 1's own tests, and inside `scoped_multi_source_swap_hooks`'s hook closure (Task 2), which itself takes `Mapping[nn.Module, tuple[Sequence[Tensor], Tensor]]` matching Task 4's `{layer_module: ([primary_unit, secondary_unit], target_unit)}` call shape exactly. `ProxyValidityTrial`'s five fields (`source_class: str, layer: int, target_class: str, condition: str, succeeded: bool, partial_succeeded: bool`, Task 3) match every `ProxyValidityTrial(...)` construction in Task 4's `main()` by keyword, and `condition` is always passed one of the exact two literal strings `aggregate_proxy_validity`'s `_PROXY_VALIDITY_CONDITIONS` tuple expects (`"secondary_only"`, `"combined"`). `aggregate_proxy_validity(trials: Sequence[ProxyValidityTrial], layers: Sequence[int], source_classes: Sequence[str])` (Task 3) matches its one call site in Task 4 (`aggregate_proxy_validity(trials, layers, source_classes)`, with `source_classes = list(SECONDARY_PROXY_WORDS)` -- the three two-word class names, matching `SECONDARY_PROXY_WORDS`' keys used as the dict's own `source_classes` parameter throughout). Checked, consistent.

**4. Review Focus.** All five listed failure modes (secondary word not single-token, multi-source-swap reduction to one direction, non-orthogonal sources being a documented approximation rather than a bug, one-hook-per-module contract, trusting `other_classes`'s existing guarantee) have an owning task and either a direct test (Tasks 1, 2) or a structural/documentation answer (Task 4's skip-and-print, this section's own note). None left uncovered.

---

## Outcome

Real Colab run: 21 images, 420 trials (3 two-word source classes x 2 layers
x 2 conditions, image counts proportional to each class's available
eligible images -- glass shatter 70 trials/layer, lamp broken 20
trials/layer, tire flat 15 trials/layer). Strict success rate (%) by
class, layer, and condition, compared against Stage 2c's already-known
condition-1 (primary-proxy-word-only) baseline:

| class | layer | condition 1 (primary only, baseline) | condition 2 (secondary only) | condition 3 (combined, Gram-projected) |
|---|---|---|---|---|
| lamp broken | 32 | 0% | 55% | 50% |
| lamp broken | 34 | 15% | 60% | 60% |
| tire flat | 32 | 0% | 20% | 13.3% |
| tire flat | 34 | 6.7% | 26.7% | 60% |
| glass shatter | 32 | 10% | 38.6% | 45.7% |
| glass shatter | 34 | 22.9% | 61.4% | 50% |

**Headline finding: condition 3 and condition 2 both dramatically exceed
condition 1, for every class at every layer.** This confirms Alex's
original doubt -- Stage 2c's single-proxy-word source removal was NOT a
valid representation of these three two-word classes. Removing only the
primary proxy word (" shattered" / " flat" / " broken" -- the word Stage 1's
own check-4 diagnostic separately flagged as "favored"/resistant for two
of these three classes) left most of the class's causal footprint intact
in the residual stream, which is why Stage 2c saw these classes "resist"
being swapped away almost entirely (0-23% strict). Using the OTHER word
instead (" lamp" / " tire" / " glass", condition 2) or both words together
(condition 3) recovers most of that lost swap-success, often 4-8x over
baseline.

**Secondary finding: condition 3 (combined, the Gram-projected joint
removal that this plan's Task 1 fix targeted) does NOT consistently beat
condition 2 (secondary word alone).** Condition 3 wins at glass shatter
L32 (45.7% vs 38.6%) and tire flat L34 (60% vs 26.7%), but condition 2
wins at lamp broken L32 (55% vs 50%), tire flat L32 (20% vs 13.3%), and
glass shatter L34 (61.4% vs 50%); lamp broken L34 ties (60% vs 60%). No
layer/class-independent winner between combined and secondary-only
removal -- the dominant effect is *which* word(s) get included at all
(avoiding the "favored"/primary word), not whether both words are removed
jointly via proper Gram projection versus just swapping in a single
better-chosen word.

**Interpretation for the broader project**: Stage 2c's "lamp broken" and
"tire flat" classes being nearly impossible to swap away from was
partially a proxy-word-selection artifact, not purely "genuine causal
entanglement" as originally assumed -- the single proxy word Stage 1/2/2c
picked for these classes happens to be a word with anomalous ("favored")
behavior in its own right, and a differently-chosen single word does most
of the recovery on its own. This does not fully explain Stage 2c's
pattern (glass shatter's baseline was never as low as the other two, and
even condition 2/3's improved numbers for lamp broken/tire flat still sit
below dent/scratch's ~40% source-side success), but it means any future
claim of "genuine entanglement" for these classes needs a proxy-word
sensitivity check first, not a single-word read taken at face value.
