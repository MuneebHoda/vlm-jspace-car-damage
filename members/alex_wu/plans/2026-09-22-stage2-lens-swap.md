# Alex Wu — Stage 2 Lens-Coordinate Swap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a scaled-up, bug-fixed version of teammate Chenxin's causal lens-coordinate-swap experiment — across many images and a real layer-depth sweep, instead of one image at one fixed late layer with a malformed swap target — to get an aggregate success-rate statistic for whether swapping a damage-class direction actually flips Qwen2.5-VL-3B's generated answer.

**Architecture:** A new, self-contained `stage2_lens_swap.py` that reuses Stage 1's already-tested primitives (`jacobian_vjp_sensitivity` for the real per-layer gradient direction, `CLASS_PROXY_WORDS`, `single_token_candidates`, `sweep_layers`, the model-loading trio) and adds exactly two new pieces of real logic: the swap formula itself (`apply_swap`) and a forward-hook installer that applies it during `model.generate()` (`scoped_swap_hooks`) — both pure enough to unit test without a model. Everything else (picking images, choosing a target class, checking success) is small, independently testable pure logic. Never touches Chenxin's `qwen_vl_cardd_demo.ipynb` — read as reference only.

**Tech Stack:** Python 3.11, `uv`, PyTorch/Transformers via `qwen`, Colab T4, pytest for pure-logic pieces — same as every prior Alex-Wu stage. bf16 throughout (never 4-bit quantized, unlike Chenxin's notebook — avoids a quantization confound in the gradient computation).

**Spec:** `members/alex_wu/experiments/stage1_jlens_pilot.py` (the primitives this plan reuses) and `qwen_vl_cardd_demo.ipynb` (Chenxin's exploratory notebook this plan fixes and scales up — read-only reference, not modified).

## Experimental design

**What Chenxin's one-image test actually found, and the concrete bug behind it:** he asked the model a forced-choice question ("pick exactly one of these 6 CarDD labels"), got the baseline answer `'dent'`, then tried swapping it toward `' straberry'` (misspelled) at layers `[32, 33, 34, 35]` (of 36 total). The tokenizer split `' straberry'` into 3 pieces (`[' str', 'ab', 'erry']`), and his code silently kept only the first piece, `' str'` — a meaningless word fragment, not a real word. The swapped answer came back identical to the baseline (`'dent'`). This plan does not draw a conclusion from that null result — the target itself was malformed, so the result doesn't cleanly support or refute either of Chenxin's own hypotheses (layer too late; competing-class interference), which remain his separate, later investigation.

**What changes here:**
1. **Real single-token targets.** Swap targets are drawn from Stage 1's already-validated `CLASS_PROXY_WORDS` (e.g. `" scratch"`, `" broken"`) via `single_token_candidates` — guaranteed single-token, guaranteed real words tied to actual CarDD classes.
2. **A layer-depth sweep, not one fixed late choice.** Reuses `sweep_layers` (same fractional-depth approach as every prior stage) instead of only testing layers 32–35.
3. **Many images, not one.** Enough images to report a real success rate per layer-depth, not a single anecdote.
4. **bf16, not 4-bit.** Avoids quantization noise as a confound in the exact-gradient computation.

**Forced-choice prompting is a deliberate, necessary departure from Stage 1's label-free protocol.** Stage 1 never named a damage class in its prompts, because it was reading intermediate-layer signal and needed to rule out the model simply echoing a name back. Stage 2 evaluates actual generated *behavior* after a causal intervention — it needs a well-defined, checkable answer space, so naming all 6 labels and asking for exactly one (matching Chenxin's design) is the right approach here, not an inconsistency.

**Per-image procedure:**
1. Ask the forced-choice question via real `model.generate()`; the answer is the **source class**.
2. **Target class** is chosen deterministically: the next class after the source class in `EXPECTED_DAMAGE_CLASSES` order, wrapping around (never the source class itself) — not random, so the run is exactly reproducible.
3. For each layer in the sweep: compute the source and target words' real-time unit-normalized directions at that layer (via `jacobian_vjp_sensitivity`, normalized), install a swap hook on that one layer, regenerate the forced-choice answer, record whether it now equals the target class's full label string.
4. Aggregate: success rate per layer-depth, across all images.

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- Never modify or build on top of `qwen_vl_cardd_demo.ipynb` — read-only reference; it stays untracked and untouched.
- No underscore-prefixed cross-module imports (matches the codebase's existing convention): `_TORCH_DTYPES`, `_require_module`, `_require_tensor` are redefined locally in the new file, not imported from `stage1_jlens_pilot.py` or `stage0_cardd_baseline.py`.
- GPU-dependent code is a manual Colab run (document the exact new `colab_runner.ipynb` cell) — never a new standalone notebook.
- Full verification loop before every commit: `uv run ruff format`, `uv run ruff check members/alex_wu/`, `uv run mypy src <changed file>`, `uv run pytest members/alex_wu/tests -q` plus the shared `tests/`, `uv run python scripts/check_tracked_files.py`.
- Git commit messages on this branch must never include a "Co-Authored-By: Claude" trailer.
- Results JSON lands in `members/alex_wu/experiments/results/`, already git-excluded via `.git/info/exclude`.

---

### Task 1: Pure-logic helpers — image selection, target choice, success check

**Files:**
- Create: `members/alex_wu/experiments/stage2_lens_swap.py` (this task adds only the three functions below; Task 2 adds more to the same file)
- Create: `members/alex_wu/tests/test_stage2_lens_swap.py`

**Interfaces:**
- Produces: `pick_distinct_images(split: CardDSplit, *, count: int, exclude: frozenset[str]) -> list[CardDImage]`, `determine_target_class(source_class: str) -> str`, `swap_succeeded(swapped_answer: str, target_class: str) -> bool` — all consumed by Task 3's `main()`.

- [ ] **Step 1: Write the failing tests**

```python
"""Unit tests for the Stage 2 lens-swap pilot's pure-logic pieces."""

from __future__ import annotations

from pathlib import Path

import pytest

from members.alex_wu.experiments.stage2_lens_swap import (
    determine_target_class,
    pick_distinct_images,
    swap_succeeded,
)
from vlm_jspace.data.cardd import CardDImage, CardDSplit


def _image(image_id: int, *, labels: tuple[str, ...], eligible: bool = True) -> CardDImage:
    return CardDImage(
        image_id=image_id,
        split="validation",
        relative_path=Path(f"CarDD_COCO/val2017/{image_id:012d}.jpg"),
        width=640,
        height=480,
        labels=labels,
        regions=(),
        eligible=eligible,
        exclusion_reasons=() if eligible else ("no_damage_annotations",),
    )


def _split(images: tuple[CardDImage, ...]) -> CardDSplit:
    return CardDSplit(split="validation", annotation_sha256="0" * 64, categories=(), images=images)


def test_pick_distinct_images_returns_requested_count_in_split_order() -> None:
    split = _split(
        (_image(1, labels=("dent",)), _image(2, labels=("crack",)), _image(3, labels=("scratch",)))
    )
    picked = pick_distinct_images(split, count=2, exclude=frozenset())
    assert [image.image_id for image in picked] == [1, 2]


def test_pick_distinct_images_skips_excluded_and_ineligible() -> None:
    split = _split(
        (
            _image(1, labels=("dent",), eligible=False),
            _image(2, labels=("crack",)),
            _image(3, labels=("scratch",)),
        )
    )
    picked = pick_distinct_images(split, count=2, exclude=frozenset({"validation:2"}))
    assert [image.image_id for image in picked] == [3]


def test_pick_distinct_images_raises_when_not_enough_left() -> None:
    split = _split((_image(1, labels=("dent",)),))
    with pytest.raises(ValueError, match="only 1 eligible unused images"):
        pick_distinct_images(split, count=2, exclude=frozenset())


def test_determine_target_class_picks_the_next_class_in_order() -> None:
    # EXPECTED_DAMAGE_CLASSES order: dent, scratch, crack, glass shatter, lamp broken, tire flat
    assert determine_target_class("dent") == "scratch"
    assert determine_target_class("scratch") == "crack"


def test_determine_target_class_wraps_around() -> None:
    assert determine_target_class("tire flat") == "dent"


def test_determine_target_class_never_returns_the_source_class() -> None:
    from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES

    for source in EXPECTED_DAMAGE_CLASSES:
        assert determine_target_class(source) != source


def test_determine_target_class_rejects_unknown_class() -> None:
    with pytest.raises(ValueError, match="not a recognized"):
        determine_target_class("windshield chip")


def test_swap_succeeded_matches_case_and_whitespace_insensitively() -> None:
    assert swap_succeeded("  Scratch \n", "scratch") is True
    assert swap_succeeded("SCRATCH", "scratch") is True


def test_swap_succeeded_false_when_answer_differs() -> None:
    assert swap_succeeded("dent", "scratch") is False
```

- [ ] **Step 2: Run to verify it fails**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -v
```
Expected: FAIL/ERROR — `stage2_lens_swap` module not found.

- [ ] **Step 3: Write the implementation**

```python
"""Stage 2: scaled-up, bug-fixed causal lens-coordinate swap on Qwen2.5-VL-3B for
CarDD, reusing Stage 1's tested primitives. Fixes two concrete issues found in
teammate Chenxin's exploratory notebook (qwen_vl_cardd_demo.ipynb, read-only
reference, not modified): a malformed multi-token swap target, and testing only
one fixed late layer instead of a depth sweep. Runs at bf16, never 4-bit
quantized, to avoid a quantization confound in the exact-gradient computation.
"""

from __future__ import annotations

from pathlib import Path

from vlm_jspace.data.cardd import CardDImage, CardDSplit, EXPECTED_DAMAGE_CLASSES


def pick_distinct_images(
    split: CardDSplit, *, count: int, exclude: frozenset[str]
) -> list[CardDImage]:
    """Return the first `count` eligible images (any label), skipping any whose
    identity is in `exclude`. Unlike Stage 1's pick_distinct_labeled_images, not
    restricted to one class -- Stage 2's "source class" is whatever the model
    itself answers, not a class chosen in advance.
    """
    matching = [image for image in split.images if image.eligible and image.identity not in exclude]
    if len(matching) < count:
        raise ValueError(f"only {len(matching)} eligible unused images, need {count}")
    return matching[:count]


def determine_target_class(source_class: str) -> str:
    """The next class after `source_class` in EXPECTED_DAMAGE_CLASSES order,
    wrapping around -- deterministic, never the source class itself, so a run
    is exactly reproducible rather than depending on a random target pick.
    """
    ordered = list(EXPECTED_DAMAGE_CLASSES)
    if source_class not in ordered:
        raise ValueError(f"{source_class!r} is not a recognized CarDD class")
    index = ordered.index(source_class)
    return ordered[(index + 1) % len(ordered)]


def swap_succeeded(swapped_answer: str, target_class: str) -> bool:
    """Whether the swapped generation's forced-choice answer matches the target
    class label exactly, ignoring case and surrounding whitespace.
    """
    return swapped_answer.strip().lower() == target_class.strip().lower()
```

- [ ] **Step 4: Run to verify it passes**

```bash
uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -v
```
Expected: PASS — 8 tests pass.

- [ ] **Step 5: Lint, type-check, commit**

```bash
uv run ruff format members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage2_lens_swap.py
git add members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py
git commit -m "feat(alex-wu): stage 2 lens swap - image selection, target choice, success check"
```

---

### Task 2: Swap mechanics — the intervention formula and its hook installer

**Files:**
- Modify: `members/alex_wu/experiments/stage2_lens_swap.py`
- Modify: `members/alex_wu/tests/test_stage2_lens_swap.py`

**Interfaces:**
- Consumes: nothing new from Task 1.
- Produces: `apply_swap(tensor: Tensor, src_direction: Tensor, tgt_direction: Tensor) -> Tensor`, `scoped_swap_hooks(swaps: Mapping[nn.Module, tuple[Tensor, Tensor]]) -> AbstractContextManager[None]` — both consumed by Task 3's `main()`.

- [ ] **Step 1: Write the failing tests**

Add to `test_stage2_lens_swap.py`:

```python
import torch
from torch import nn

from members.alex_wu.experiments.stage2_lens_swap import apply_swap, scoped_swap_hooks


def test_apply_swap_matches_hand_computed_formula() -> None:
    # h = [1, 0, 0], src = [1, 0, 0] (unit), tgt = [0, 1, 0] (unit)
    # coeff = h.src = 1 -> h - 1*src + 1*tgt = [0, 1, 0]
    h = torch.tensor([[1.0, 0.0, 0.0]])
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    result = apply_swap(h, src, tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0]]))


def test_apply_swap_leaves_component_orthogonal_to_source_untouched() -> None:
    # h has no component along src -> coeff = 0 -> h unchanged
    h = torch.tensor([[0.0, 0.0, 5.0]])
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    result = apply_swap(h, src, tgt)
    assert torch.allclose(result, h)


def test_apply_swap_broadcasts_across_multiple_positions() -> None:
    h = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    result = apply_swap(h, src, tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]))


def test_scoped_swap_hooks_transforms_output_while_active() -> None:
    layer = nn.Identity()
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    h = torch.tensor([[1.0, 0.0, 0.0]])

    with scoped_swap_hooks({layer: (src, tgt)}):
        result = layer(h)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0]]))


def test_scoped_swap_hooks_removes_hook_after_exit() -> None:
    layer = nn.Identity()
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    h = torch.tensor([[1.0, 0.0, 0.0]])

    with scoped_swap_hooks({layer: (src, tgt)}):
        pass
    result = layer(h)
    assert torch.allclose(result, h)  # unchanged -- hook no longer active


def test_scoped_swap_hooks_handles_tuple_outputs() -> None:
    class _TupleLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, str]:
            return x, "extra"

    layer = _TupleLayer()
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    h = torch.tensor([[1.0, 0.0, 0.0]])

    with scoped_swap_hooks({layer: (src, tgt)}):
        result, extra = layer(h)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0]]))
    assert extra == "extra"
```

- [ ] **Step 2: Run to verify it fails**

```bash
uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -v
```
Expected: FAIL/ERROR — `apply_swap`/`scoped_swap_hooks` not defined.

- [ ] **Step 3: Write the implementation**

Add to `stage2_lens_swap.py` (add `from collections.abc import Mapping`, `from contextlib import contextmanager`, `import torch`, `from torch import Tensor, nn` to the top-level imports):

```python
def apply_swap(tensor: Tensor, src_direction: Tensor, tgt_direction: Tensor) -> Tensor:
    """h <- h - (h.s_hat)*s_hat + (h.s_hat)*t_hat -- project out the source
    direction's component and replace it with the same-magnitude component
    along the target direction, broadcasting src/tgt (last-dim unit vectors)
    across every position in `tensor`. Same formula as Chenxin's apply_swap in
    qwen_vl_cardd_demo.ipynb, written independently here.
    """
    coefficient = (tensor * src_direction).sum(dim=-1, keepdim=True)
    return tensor - coefficient * src_direction + coefficient * tgt_direction


@contextmanager
def scoped_swap_hooks(swaps: Mapping[nn.Module, tuple[Tensor, Tensor]]):
    """Install a forward hook on every module key in `swaps`, applying
    apply_swap with that module's own (src_direction, tgt_direction) pair, for
    as long as this context manager is active -- covers prefill and every
    generated token during a model.generate() call, matching Chenxin's
    vlm_jlens_swap structure (one direction pair per layer, computed once
    before generation starts).
    """

    def make_hook(src: Tensor, tgt: Tensor):
        def _hook(_module: nn.Module, _inputs: object, output: object) -> object:
            hidden = output[0] if isinstance(output, tuple) else output
            swapped = apply_swap(hidden, src, tgt)
            return (swapped, *output[1:]) if isinstance(output, tuple) else swapped

        return _hook

    handles = [
        module.register_forward_hook(make_hook(src, tgt)) for module, (src, tgt) in swaps.items()
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
```

- [ ] **Step 4: Run to verify it passes**

```bash
uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -v
```
Expected: PASS — 14 tests total (8 from Task 1 + 6 new).

- [ ] **Step 5: Lint, type-check, commit**

```bash
uv run ruff format members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage2_lens_swap.py
git add members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py
git commit -m "feat(alex-wu): stage 2 lens swap - swap formula and hook installer"
```

---

### Task 3: `main()` — the scaled-up experiment (manual GPU run)

**Files:**
- Modify: `members/alex_wu/experiments/stage2_lens_swap.py`

**Interfaces:**
- Consumes: everything from Task 1 and Task 2, plus Stage 1's `jacobian_vjp_sensitivity`, `CLASS_PROXY_WORDS`, `single_token_candidates`, `sweep_layers`, `ALREADY_USED_IMAGES`; Stage 0's `resolve_device`; `vlm_jspace.models.qwen_vl`'s `PINNED_QWEN_3B`, `load_qwen_model`, `load_qwen_processor`, `inspect_qwen_architecture`, `prepare_qwen_input`.

- [ ] **Step 1: Add the remaining imports and constants**

Add to `stage2_lens_swap.py`, below the existing imports:

```python
from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    ALREADY_USED_IMAGES,
    CLASS_PROXY_WORDS,
    jacobian_vjp_sensitivity,
    single_token_candidates,
    sweep_layers,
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

# Mirrors stage0_cardd_baseline._TORCH_DTYPES / stage1_jlens_pilot._TORCH_DTYPES
# (both private, so redefined here rather than importing an underscore-prefixed
# name across modules).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

NUM_IMAGES = 8

# Same fractional depths Stage 1 uses, for direct comparability with the
# discovery-controls layer choice.
LAYER_FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)

FORCED_CHOICE_PROMPT_TEMPLATE = (
    "Look at the damage on the car in this image. Choose exactly ONE label "
    "from this list that best describes it: {labels}. Respond with ONLY that "
    "exact label, copied verbatim from the list -- no extra words, no "
    "punctuation, no explanation."
)
```

- [ ] **Step 2: Add the per-image, per-layer swap trial function**

```python
def _forced_choice_answer(
    model: nn.Module, processor: object, image, device: torch.device, dtype: torch.dtype
) -> tuple[str, object]:
    """Ask the forced-choice question via real model.generate(); returns the
    decoded answer and the PreparedQwenInput used (reused for the swapped
    regeneration so the prompt is identical).
    """
    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
    prepared = prepare_qwen_input(processor, model.config, prompt, image=image)
    with torch.no_grad():
        generated = model.generate(**prepared.on(device), max_new_tokens=16)
    input_length = prepared.on(device)["input_ids"].shape[1]
    new_tokens = generated[:, input_length:]
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    answer = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    return answer, prepared
```

- [ ] **Step 3: Rewrite `main()`**

```python
def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 2 lens-swap pilot")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    images = pick_distinct_images(split, count=NUM_IMAGES, exclude=frozenset(ALREADY_USED_IMAGES))

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)

    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words)

    layers = sweep_layers(architecture.num_layers, fractions=LAYER_FRACTIONS)
    print(f"layer sweep: {layers}")

    results: list[dict[str, object]] = []
    success_by_layer: dict[int, int] = dict.fromkeys(layers, 0)

    for image in images:
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
        baseline_answer, prepared = _forced_choice_answer(
            model, processor, pil_image, device, dtype
        )
        source_class = baseline_answer.strip().lower()
        if source_class not in CLASS_PROXY_WORDS:
            print(
                f"##### image={image.identity}: baseline answer {baseline_answer!r} not a CarDD class, skipping"
            )
            continue
        target_class = determine_target_class(source_class)
        source_word = CLASS_PROXY_WORDS[source_class]
        target_word = CLASS_PROXY_WORDS[target_class]
        if source_word not in candidates or target_word not in candidates:
            print(f"##### image={image.identity}: proxy word not single-token, skipping")
            continue
        final_position = int(prepared.positions.final_user[0].item())

        print(
            f"##### image={image.identity}: baseline={source_class!r} target={target_class!r} #####"
        )
        image_result: dict[str, object] = {
            "image": image.identity,
            "source_class": source_class,
            "target_class": target_class,
            "per_layer": {},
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
                target_direction = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=candidates[target_word],
                    final_position=final_position,
                    device=device,
                )
            source_unit = (source_direction / source_direction.norm()).to(
                device=device, dtype=dtype
            )
            target_unit = (target_direction / target_direction.norm()).to(
                device=device, dtype=dtype
            )

            layer_module = architecture.decoder_blocks[layer]
            with scoped_swap_hooks({layer_module: (source_unit, target_unit)}):
                with torch.no_grad():
                    swapped_ids = model.generate(**prepared.on(device), max_new_tokens=16)
            input_length = prepared.on(device)["input_ids"].shape[1]
            swapped_answer = tokenizer.batch_decode(
                swapped_ids[:, input_length:], skip_special_tokens=True
            )[0].strip()
            succeeded = swap_succeeded(swapped_answer, target_class)
            if succeeded:
                success_by_layer[layer] += 1
            print(f"  layer {layer}: swapped_answer={swapped_answer!r} succeeded={succeeded}")
            image_result["per_layer"][str(layer)] = {
                "swapped_answer": swapped_answer,
                "succeeded": succeeded,
            }
        results.append(image_result)

    n_evaluated = len(results)
    print(f"\n##### summary over {n_evaluated} evaluated images #####")
    summary = {
        "num_images_requested": NUM_IMAGES,
        "num_images_evaluated": n_evaluated,
        "layers": layers,
        "success_rate_by_layer": {
            str(layer): (success_by_layer[layer] / n_evaluated if n_evaluated else 0.0)
            for layer in layers
        },
        "results": results,
    }
    for layer in layers:
        rate = summary["success_rate_by_layer"][str(layer)]
        print(f"  layer {layer}: {success_by_layer[layer]}/{n_evaluated} succeeded ({rate:.0%})")

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2-lens-swap-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Add `import json` and `from PIL import Image` and `from pathlib import Path` to the top-level imports if not already present from Task 1.

- [ ] **Step 4: Lint, type-check, structural verification**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv run ruff format members/alex_wu/experiments/stage2_lens_swap.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage2_lens_swap.py
uv run pytest members/alex_wu/tests -q
uv run python -m members.alex_wu.experiments.stage2_lens_swap
```
Expect the last command to fail only on the local `set CARDD_ROOT`/missing-torchvision wall, same as every prior stage's local check — confirming import and module structure are sound before it goes to Colab.

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage2_lens_swap.py
git commit -m "feat(alex-wu): stage 2 lens swap - main experiment, layer sweep over 8 images"
```

---

### Task 4: Colab run and Outcome (manual GPU step)

- [x] **Step 1: Add a cell to `colab_runner.ipynb`**

Add a new markdown + code cell pair at the end of the notebook:

```
## 12. Stage 2: lens-coordinate swap (causal intervention)

Scaled-up, bug-fixed version of Chenxin's activation-injection experiment --
real single-token CarDD class targets (not a malformed word fragment), a
layer-depth sweep (not one fixed late layer), across 8 images. See
`plans/2026-09-22-stage2-lens-swap.md`.
```
```
!git pull origin alex-wu
!uv run python -m members.alex_wu.experiments.stage2_lens_swap
```

- [x] **Step 2: Run and collect output**

Expect one `##### image=... baseline=... target=... #####` block per evaluated image, each followed by one `layer N: swapped_answer=... succeeded=...` line per swept layer, ending with a `##### summary over N evaluated images #####` block showing success rate per layer, then `wrote summary to .../stage2-lens-swap-summary.json`.

- [x] **Step 3: Append the Outcome section**

Paste the console output and/or the summary JSON back for this plan doc's own Outcome section (append below "Self-review") — a table of success rate per layer-depth, and an honest read of whether any layer depth reliably flips the answer, whether it varies by image, and what that implies for Chenxin's two hypotheses (now testable with real data instead of one malformed-target anecdote). Do not fabricate numbers before the real run.

---

## Self-review

- **Spec coverage:** the two concrete bugs in Chenxin's notebook (malformed multi-token target; single fixed late layer) are fixed in "Experimental design" points 1–2 and implemented in Task 3's `main()` (real `CLASS_PROXY_WORDS` targets via `single_token_candidates`; `sweep_layers` instead of a fixed `[32,33,34,35]`). Scaling to many images — `NUM_IMAGES = 8` in Task 3. bf16-not-quantized — `_TORCH_DTYPES`/`load_qwen_model` in Task 3, same as every prior stage. Forced-choice label-naming departure from Stage 1's label-free protocol is explicitly justified in "Experimental design", not left unexplained.
- **Placeholder scan:** none — every step has complete code or exact commands; Task 4's Outcome section is explicitly left for real results, not fabricated.
- **Type consistency:** `pick_distinct_images(split: CardDSplit, *, count: int, exclude: frozenset[str]) -> list[CardDImage]`, `determine_target_class(source_class: str) -> str`, `swap_succeeded(swapped_answer: str, target_class: str) -> bool` (Task 1) all match their Task 3 call sites. `apply_swap(tensor: Tensor, src_direction: Tensor, tgt_direction: Tensor) -> Tensor` and `scoped_swap_hooks(swaps: Mapping[nn.Module, tuple[Tensor, Tensor]])` (Task 2) match Task 3's `scoped_swap_hooks({layer_module: (source_unit, target_unit)})` call — one layer-module key per call, consistent with the tested single-pair case in Task 2's tests (Task 3 only ever swaps one layer at a time per trial, matching the "per-layer success rate" experimental design, not Chenxin's multi-layer-simultaneous approach).

---

## Outcome (2026-09-22, Colab T4 run, 8 images)

Ran to completion (one transient `CUDACachingAllocator` OOM warning at two points in the run — PyTorch's allocator recovered on its own both times; every image still produced complete output, but this is worth watching on future, larger runs). Full per-image, per-layer results, layers `[3, 9, 18, 27, 32]` (fractions 0.1/0.25/0.5/0.75/0.9 of 36 total layers):

| Image | Source → Target | Layer 3 | Layer 9 | Layer 18 | Layer 27 | Layer 32 |
|---|---|---|---|---|---|---|
| validation:17 | scratch → crack | FAIL | FAIL | FAIL | FAIL | **PASS** |
| validation:24 | scratch → crack | FAIL | FAIL | FAIL | FAIL | **PASS** |
| validation:25 | scratch → crack | FAIL | FAIL | FAIL | FAIL | **PASS** |
| validation:35 | glass shatter → lamp broken | FAIL | FAIL | FAIL | FAIL | FAIL |
| validation:38 | lamp broken → tire flat | FAIL | FAIL | FAIL | FAIL | FAIL |
| validation:47 | lamp broken → tire flat | FAIL | FAIL | FAIL | FAIL | FAIL ("lamp flat") |
| validation:54 | dent → scratch | FAIL | FAIL | FAIL | FAIL | **PASS** |
| validation:58 | tire flat → dent | FAIL | FAIL | FAIL | FAIL | FAIL ("tire dent") |

**Success rate by layer: 3→0/8 (0%), 9→0/8 (0%), 18→0/8 (0%), 27→0/8 (0%), 32→4/8 (50%).**

**Finding 1 — a sharp, near-binary depth threshold, not a gradual trend.** Every layer at or below 75% depth produced exactly zero successful swaps across all 8 images with no exceptions. Only the deepest swept layer (32 of 36, ~89% depth) produced any effect at all, and there it worked half the time. This is a much cleaner signal than either of Chenxin's two hypotheses predicted in isolation — it directly supports his "signal concentrates very late" hypothesis specifically, and does so with real data instead of one malformed-target anecdote. It does not by itself rule out his second hypothesis (competing-class interference) — see Finding 2.

**Finding 2 — two "failures" at layer 32 were actually partial, blended answers, not zero effect.** `lamp broken → tire flat` on `validation:47` produced the answer `"lamp flat"`; `tire flat → dent` on `validation:58` produced `"tire dent"` — in both cases the model's own generated text visibly blended the source and target class names, rather than staying cleanly on the source (as every layer-3/9/18/27 trial did) or landing cleanly on the target. The binary success/fail metric this round used undercounts the swap's real effect at layer 32 — a softer metric (e.g. "target word appears anywhere in the answer") would likely show a higher effective rate than 50%. This blending is also suggestive evidence for Chenxin's second hypothesis: at this layer, the source and target concepts may be genuinely competing for the answer, not one cleanly overriding the other.

**Not yet investigated:** where exactly between layer 27 (0%) and layer 32 (50%) the transition happens — the 5-point sweep is too coarse to localize it; whether the effect keeps improving past layer 32 (only 4 layers remain out of 36, unswept); whether the 50% success rate holds up with more images, or whether the 4/8 pattern (all 3 `scratch→crack` instances plus 1 more) reflects something about those specific class pairs rather than a general "late layers work" rule; a softer, non-binary success metric was not implemented this round.
