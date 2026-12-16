# Alex Wu — Stage 1 J-Lens Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A personal, small-scale first look at Research Question 1 — "Do CarDD damage concepts become readable in Qwen2.5-VL's J-space before the model verbalizes its answer?" — on a single real CarDD image, using only primitives the team has already built and validated. Not the team's official M2 deliverable (fitted lens over a 25/50/100-prompt corpus via the `jlens` library's `LensModel` protocol, which nothing in the repo wraps around Qwen yet); this is Alex's own exploratory pilot, scoped to run on one Colab GPU session.

**Architecture:** Two independent steps, cheapest/safest first.
- **Step A — logit-lens sweep** (no gradients, one forward pass): at several decoder layers, project the captured hidden state straight through the model's own final norm + LM head (this is the `J = I` case the contract in `docs/methods/jlens-contract.md` explicitly names as the ordinary logit lens) and read off scores for a small set of single-token damage-word candidates. Reuses only existing forward-pass infra (`vlm_jspace.models.qwen_vl`, `vlm_jspace.models.hooks` in `mode="observe"`).
- **Step B — one real Jacobian-VJP probe** (one backward pass): reuse `vlm_jspace.lens.reference.explicit_autograd_jacobian`'s reduction logic is *not* reused directly here (it expects a toy `[seq,hidden]→[seq,hidden]` transform and is expensive at `hidden_size=2048`); instead, follow the same mathematical pattern the reference contract describes — a VJP row — via `vlm_jspace.models.hooks.scoped_decoder_residual_hooks(mode="gradient")` + `vlm_jspace.models.qwen_vl.gradient_logits`, computing `∂(one candidate token's final-layer logit)/∂(an earlier layer's hidden state)` in a single backward pass. This *is* a genuine local linearization (one row of what the paper calls `J`), just computed directly rather than through the `jlens` library's fitted-lens machinery.

**Tech Stack:** Same as Stage 0 — Python 3.11, `uv`, PyTorch/Transformers via the team's `qwen` dependency group, Colab T4 for the GPU-dependent parts, pytest for the pure-logic pieces.

**Spec:** `docs/methods/jlens-contract.md` (the team's pinned math contract — J=I is the ordinary logit lens; readout is `softmax(W_U · norm(J·h))`); the referenced paper's "layer-wise emergence" pattern (sensory → workspace → motor layer bands, concepts becoming verbalize-able mid-network before the final layers); `docs/milestones.md` RQ1 and the label-free protocol (no damage-class name in the prompt).

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All new files live under `members/alex_wu/`.
- Reuse, don't reinvent: model loading/inference (`qwen_vl.py`), hook mechanics (`hooks.py`), and Jacobian reduction math (`lens/reference.py`) are the team's validated contracts — this plan only composes them, exactly the same posture as Stage 0.
- Label-free protocol: the prompt must not name any of the six CarDD damage classes (reuse Stage 0's `LABEL_FREE_PROMPT`).
- Single-token restriction (paper's own stated limitation): only damage words that tokenize to exactly one token ID are usable as J-lens readout targets — multi-token words are explicitly out of scope for this pilot, not silently approximated.
- This is a pilot on one image, not a corpus fit — findings are illustrative for Alex's own exploration, not a claim toward the pre-registered evidence thresholds in `docs/milestones.md`. Don't report results from this script as if they were the M3 discovery pipeline's output.
- GPU-dependent code is a documented manual run (same split as `scripts/verify_qwen_adapter.py` and Stage 0) — pure-logic pieces get real pytest coverage.

---

### Task 1: Single-token candidate selection (pure logic, TDD)

**Files:**
- Create: `members/alex_wu/experiments/stage1_jlens_pilot.py`
- Create: `members/alex_wu/tests/test_stage1_jlens_pilot.py`

**Interfaces:**
- Produces: `single_token_candidates(tokenizer: object, words: Sequence[str]) -> dict[str, int]` — for later tasks and for the gradient probe to pick a target token.

- [x] **Step 1: Write the failing tests**

```python
"""Unit tests for the Stage 1 J-Lens pilot's pure-logic pieces."""

from __future__ import annotations

import pytest

from members.alex_wu.experiments.stage1_jlens_pilot import single_token_candidates


class _FakeTokenizer:
    """Encodes each word by its position in a fixed vocabulary, for deterministic tests."""

    def __init__(self, single_token_words: dict[str, int], multi_token_words: set[str]):
        self._single = single_token_words
        self._multi = multi_token_words

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._single:
            return [self._single[text]]
        if text in self._multi:
            return [999, 998]
        raise KeyError(f"unexpected probe text: {text!r}")


def test_single_token_candidates_keeps_only_single_token_words() -> None:
    tokenizer = _FakeTokenizer(
        single_token_words={" crack": 101, " dent": 102},
        multi_token_words={" glass shatter"},
    )
    result = single_token_candidates(tokenizer, [" crack", " dent", " glass shatter"])
    assert result == {" crack": 101, " dent": 102}


def test_single_token_candidates_raises_when_none_survive() -> None:
    tokenizer = _FakeTokenizer(single_token_words={}, multi_token_words={" glass shatter"})
    with pytest.raises(ValueError, match="no single-token candidates"):
        single_token_candidates(tokenizer, [" glass shatter"])


def test_single_token_candidates_preserves_input_order() -> None:
    tokenizer = _FakeTokenizer(
        single_token_words={" crack": 101, " dent": 102, " scratch": 103}, multi_token_words=set()
    )
    result = single_token_candidates(tokenizer, [" scratch", " crack", " dent"])
    assert list(result.keys()) == [" scratch", " crack", " dent"]
```

- [x] **Step 2: Run to verify it fails**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: FAIL/ERROR — module does not exist yet.

- [x] **Step 3: Write the implementation**

Create `members/alex_wu/experiments/stage1_jlens_pilot.py` with (for now) just this piece:

```python
"""Stage 1 pilot: single-image, single-prompt look at RQ1 (does a damage concept
become readable in J-space before the final layer?), built entirely from the
team's existing validated primitives — no new model-loading or Jacobian-math
logic, only composition.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast


def single_token_candidates(tokenizer: object, words: Sequence[str]) -> dict[str, int]:
    """Keep only words that the tokenizer maps to exactly one token ID.

    The J-Lens readout is a per-token-ID vocabulary score; a multi-token word
    has no single logit to read (see the paper's own stated limitation).
    """
    encode = cast(
        "object",
        getattr(tokenizer, "encode"),
    )
    kept: dict[str, int] = {}
    for word in words:
        token_ids = encode(word, add_special_tokens=False)  # type: ignore[operator]
        if len(token_ids) == 1:
            kept[word] = token_ids[0]
    if not kept:
        raise ValueError("no single-token candidates among the given words")
    return kept
```

- [x] **Step 4: Run to verify it passes**

```bash
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: PASS — 3 passed.

- [x] **Step 5: Lint and type-check**

```bash
uv run ruff format members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_jlens_pilot.py
```
Expected: no findings. (If mypy complains about the `encode` cast, simplify to a plain `Callable[[str, bool], list[int]]` Protocol instead — the cast above is deliberately conservative since `tokenizer` is `object`-typed the same way `qwen_vl.py` treats the processor/tokenizer.)

- [x] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
git commit -m "feat(alex-wu): stage 1 pilot - single-token candidate selection"
```

---

### Task 2: Logit-lens readout helper (pure logic, TDD)

**Interfaces:**
- Consumes: nothing external (plain tensors + `nn.Module`s).
- Produces: `readout_logits(hidden: Tensor, final_norm: nn.Module, lm_head: nn.Module) -> Tensor` for Task 3 to call once per captured layer.

- [x] **Step 1: Write the failing test**

Add to `test_stage1_jlens_pilot.py`:

```python
import torch
from torch import nn

from members.alex_wu.experiments.stage1_jlens_pilot import readout_logits


def test_readout_logits_applies_norm_then_head() -> None:
    final_norm = nn.LayerNorm(4, elementwise_affine=False)
    lm_head = nn.Linear(4, 6, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(torch.arange(24, dtype=torch.float32).reshape(6, 4))
    hidden = torch.tensor([1.0, 2.0, 3.0, 4.0])

    result = readout_logits(hidden, final_norm, lm_head)

    expected = lm_head(final_norm(hidden))
    assert torch.allclose(result, expected)
    assert result.shape == (6,)
```

- [x] **Step 2: Run to verify it fails**

```bash
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: FAIL — `readout_logits` not defined.

- [x] **Step 3: Add the implementation**

Append to `stage1_jlens_pilot.py`:

```python
import torch  # add to the existing imports
from torch import Tensor, nn


@torch.no_grad()
def readout_logits(hidden: Tensor, final_norm: nn.Module, lm_head: nn.Module) -> Tensor:
    """Apply the model's own final norm + LM head to one hidden vector.

    This is exactly the J=I case named in docs/methods/jlens-contract.md's
    "Unembedding and readout" section: an ordinary logit lens.
    """
    if hidden.ndim != 1:
        raise ValueError("hidden must be a single [hidden_dim] vector")
    return cast(Tensor, lm_head(final_norm(hidden)))
```

(Add `from typing import cast` to the top-level imports alongside the existing `Sequence` import.)

- [x] **Step 4: Run to verify it passes**

```bash
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: PASS — 4 passed.

- [x] **Step 5: Lint, type-check, commit**

```bash
uv run ruff format members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_jlens_pilot.py
git add members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
git commit -m "feat(alex-wu): stage 1 pilot - logit-lens readout helper"
```

---

### Task 3: Step A — logit-lens sweep across layers (manual GPU run)

**Interfaces:**
- Consumes: `single_token_candidates`, `readout_logits` (Tasks 1–2); `vlm_jspace.config.load_config`; `vlm_jspace.data.cardd.load_cardd_split`; `vlm_jspace.models.qwen_vl.{PINNED_QWEN_3B, load_qwen_processor, load_qwen_model, inspect_qwen_architecture, prepare_qwen_input}`; `vlm_jspace.models.hooks.{ResidualHookSpec, scoped_decoder_residual_hooks}`; `stage0_cardd_baseline.{pick_sample_image, resolve_device, LABEL_FREE_PROMPT}` (reuse Stage 0's exact image-selection and device-resolution logic — don't duplicate it).
- Produces: `main() -> int`, the script's manual-run entry point.

**Context:** `QwenArchitecture` (from `inspect_qwen_architecture`) doesn't expose an LM head — that's outside what the adapter needed for inference-only use. Reach into the loaded model directly for it (`model.lm_head`, the standard Hugging Face causal-LM attribute name). If that attribute name turns out to be wrong on the real `Qwen2_5_VLForConditionalGeneration` instance, the manual run will fail loudly with `AttributeError: 'Qwen2_5_VLForConditionalGeneration' object has no attribute 'lm_head'` — check `dir(model)` at that point and adjust; don't guess further in this plan.

- [x] **Step 1: Append the sweep entry point to `stage1_jlens_pilot.py`**

```python
from pathlib import Path

from PIL import Image

from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

from members.alex_wu.experiments.stage0_cardd_baseline import (
    LABEL_FREE_PROMPT,
    pick_sample_image,
    resolve_device,
)

DAMAGE_WORD_CANDIDATES = (" crack", " dent", " scratch", " shattered", " flat", " broken")


def sweep_layers(
    num_layers: int, *, fractions: Sequence[float] = (0.25, 0.5, 0.75, 0.9)
) -> list[int]:
    """Pick layer indices at the given fractions through the decoder stack."""
    if num_layers < 2:
        raise ValueError("model must have at least two decoder layers")
    seen: dict[int, None] = {}
    for fraction in fractions:
        if not 0.0 < fraction < 1.0:
            raise ValueError("fractions must be strictly between 0 and 1")
        layer = min(int(num_layers * fraction), num_layers - 2)
        seen[layer] = None
    return sorted(seen)


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the Stage 1 pilot")

    split = load_cardd_split(config.paths.cardd_root, "validation")
    image = pick_sample_image(split)
    pil_image = Image.open(Path(config.paths.cardd_root) / image.relative_path).convert("RGB")

    device = resolve_device(config.model.device)
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=torch.bfloat16)
    architecture = inspect_qwen_architecture(model)
    lm_head = model.lm_head  # type: ignore[attr-defined]

    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    candidates = single_token_candidates(tokenizer, DAMAGE_WORD_CANDIDATES)
    print(f"image={image.identity} labels={image.labels}")
    print(f"single-token candidates: {candidates}")

    prepared = prepare_qwen_input(processor, model.config, LABEL_FREE_PROMPT, image=pil_image)
    final_position = int(prepared.positions.final_user[0].item())

    layers = sweep_layers(architecture.num_layers)
    specs = [ResidualHookSpec(name=f"layer_{layer}", layer=layer) for layer in layers]
    with scoped_decoder_residual_hooks(architecture.decoder_blocks, specs) as trace:
        model(**prepared.on(device), use_cache=False, return_dict=True)  # type: ignore[operator]

    for layer in layers:
        hidden = trace.activations[f"layer_{layer}"][0, final_position].float()
        logits = readout_logits(hidden, architecture.final_norm, lm_head)
        scores = {word: float(logits[token_id]) for word, token_id in candidates.items()}
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        print(f"layer {layer}: {ranked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [x] **Step 2: Lint and type-check**

```bash
uv run ruff format members/alex_wu/experiments/stage1_jlens_pilot.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_jlens_pilot.py
```
Fix any `type: ignore` comments that turn out to be unnecessary once mypy actually runs against this file — don't leave speculative ignores that aren't needed.

- [x] **Step 3: Run it on Colab (manual GPU step)**

Add a cell to `colab_runner.ipynb` (after the existing Stage 0 cell), or run directly in a fresh cell once `alex-wu` is pulled:

```bash
!uv run python -m members.alex_wu.experiments.stage1_jlens_pilot
```

Run as a module (`-m`), not a script path — this file imports from `members.alex_wu.experiments.stage0_cardd_baseline`, and `python path/to/file.py` only puts that file's own directory on `sys.path`, not the repo root, so the `members` package wouldn't resolve. `-m` uses the current working directory instead. (Discovered the hard way on Colab: `ModuleNotFoundError: No module named 'members'`.)

Expected: prints the candidate single-token words, then one ranked-score line per layer. Read it as: do damage-word scores rise and stabilize before the final layer, or do they only appear at the very last layer (i.e., is there no early "readable" signal at all)? Either answer is a legitimate, reportable pilot finding — a flat/negative result here is real information, not a failure.

- [x] **Step 4: Commit**

```bash
git add members/alex_wu/experiments/stage1_jlens_pilot.py
git commit -m "feat(alex-wu): stage 1 pilot - logit-lens layer sweep"
```

---

### Task 4: Step B — one real Jacobian-VJP probe (manual GPU run, stretch goal)

**Context:** Only start this once Task 3's sweep runs and its output makes sense — it picks the most promising layer from Task 3's results as the gradient root, so it's a dead end without Task 3's output to look at first.

- [x] **Step 1: Append to `stage1_jlens_pilot.py`**

```python
from vlm_jspace.models.qwen_vl import gradient_logits


def jacobian_vjp_sensitivity(
    model: object,
    prepared: object,
    architecture: object,
    *,
    source_layer: int,
    target_token_id: int,
    final_position: int,
    device: torch.device,
) -> Tensor:
    """One VJP row: d(target token's final logit)/d(source layer's hidden state).

    This is a single local linearization, computed directly via autograd on
    the model's real forward pass -- not the team's fitted-corpus JacobianLens
    (nothing wraps Qwen2.5-VL in the jlens LensModel protocol yet).
    """
    spec = ResidualHookSpec(name="source", layer=source_layer)
    with scoped_decoder_residual_hooks(
        architecture.decoder_blocks,  # type: ignore[attr-defined]
        [spec],
        mode="gradient",
        gradient_root_layer=source_layer,
    ) as trace:
        logits = gradient_logits(model, prepared, device=device)  # type: ignore[arg-type]
        target_logit = logits[0, final_position, target_token_id]
        (gradient,) = torch.autograd.grad(target_logit, trace.activations["source"])
    return gradient[0, final_position].detach().float().cpu()
```

- [x] **Step 2: Wire it into `main()`**

After the Task 3 sweep loop, pick the layer with the strongest signal from the printed ranking (a manual judgment call from Task 3's output — record which layer and why in `notes.md`), then:

```python
best_layer = layers[
    len(layers) // 2
]  # placeholder: replace with the layer Task 3's output points to
best_word, best_token_id = next(
    iter(candidates.items())
)  # placeholder: replace with the chosen word

with torch.enable_grad():
    sensitivity = jacobian_vjp_sensitivity(
        model,
        prepared,
        architecture,
        source_layer=best_layer,
        target_token_id=best_token_id,
        final_position=final_position,
        device=device,
    )
print(f"VJP sensitivity norm at layer {best_layer} for {best_word!r}: {float(sensitivity.norm())}")
```

Replace both placeholder lines with the actual choices once Task 3's real output is in hand — don't leave them as placeholders in the committed version.

- [x] **Step 3: Lint, type-check, run manually on Colab, commit**

Same pattern as Task 3 Steps 2–4.

---

## Self-review

- **Spec coverage:** RQ1 (early-layer readability) — Task 3 directly probes this; label-free protocol — reused verbatim from Stage 0; single-token restriction — enforced by `single_token_candidates`, not silently worked around; "don't touch shared code" — every task only adds files under `members/alex_wu/`; "don't duplicate the M2 fitted-lens work" — explicitly named as out of scope in Architecture and Global Constraints, Task 4 is a direct VJP, not a `JacobianLens`/`LensModel` integration.
- **Placeholder scan:** Task 4 Step 2 contains two intentional placeholders — flagged explicitly as "replace before committing," not silent TODOs, and gated behind Task 3's actual output existing first.
- **Type consistency:** `single_token_candidates(tokenizer: object, words: Sequence[str]) -> dict[str, int]` and `readout_logits(hidden: Tensor, final_norm: nn.Module, lm_head: nn.Module) -> Tensor` are used identically across tasks and tests.

---

## Outcome (2026-09-15, closed out)

All four tasks ran end-to-end on Colab (T4) against `validation:13` (labels:
`crack`, `glass shatter`, `tire flat`). Two real bugs surfaced only at actual
GPU runtime, fixed and documented in commit messages: `mode="observe"` hooks
hand back CPU tensors while `final_norm`/`lm_head` stay on `device`
(device mismatch); the model loads in `bfloat16` but the fix above forced
`float32` (dtype mismatch). Both are now handled by matching `device`+`dtype`
explicitly before readout — see `main()`.

Task 4's probe set grew from the plan's `(" crack", " scratch")` to
`(" crack", " scratch", " broken", " shattered")`, run across all four swept
layers (16 VJP calls, not 2) — the original 2-word/1-layer version only
checked whether layer 9's crack signal beat scratch; it never asked whether
the correction changed the *rank drop* Step A showed at 18/27/32, or whether
crack ever beat the words that actually led Step A's ranking there
(`broken` at 18/27, `shattered` at 32).

**Actual finding:** crack leads clearly at layer 9 under both Step A and
Step B. Step A's big swings at layers 18/27/32 (scratch/broken beating crack
by 2–3×) mostly collapse under Step B's correction (down to single-digit
percent gaps) — consistent with representational drift, not a real reversal.
But correction does *not* restore crack's lead everywhere: `" broken"` has
the highest Step B sensitivity at layers 9, 18, and 27 (edging out crack even
at layer 9, 1.133 vs 1.069) — not just a Step A artifact. Read as: the pilot
supports early readability at layer 9 specifically, and shows the naive
logit-lens swings were partly artifactual, but does not show crack cleanly
dominating the whole network — a single-image, single-run pilot signal, not
evidence toward the project's pre-registered thresholds.

**Known unresolved limitation, not chased further on this one image:**
comparing raw VJP-gradient norms *across different target tokens* (crack vs.
broken vs. scratch vs. shattered) is confounded by each token's own
`lm_head` row norm — a token could show a larger gradient simply because its
unembedding row is larger, independent of image content. Comparing the *same*
token's VJP norm across layers (e.g. crack at layer 9 vs. crack at layer 18)
avoids this confound; cross-token comparisons at a fixed layer do not.
Decided not to normalize for this on a single-image pilot — the fix belongs
naturally to a proper multi-image, controlled comparison (norm-matched
controls are already part of the project's M4 causal-intervention design in
`docs/milestones.md`), not to a deeper pass on this one image.

**Deliberately stopped here.** The pilot's job — prove the pipeline runs
end-to-end on real data and get one illustrative signal — is done. Further
depth on this single image (chasing the token-norm confound, adding more
candidate words) would cost more than it would teach; the next move is
scaling out (more images, real controls) or checking in with the team on
M2/M3 status and CloudLab, not scaling deeper on this one result.
