# Alex Wu — Lamp Broken Scale-Up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine whether lamp broken's near-tie with `" weather"` (validation:35 lost by only 0.8%, validation:38 by only 0.2% — see `2026-09-17-stage1-remaining-classes.md`'s check-4 confound update) is a real, reproducible signal or a 2-image coincidence, by running 6 additional, genuinely new lamp-broken images through the same four-condition pipeline — bringing the total lamp-broken sample from 2 to 8 images.

**Architecture:** A new, focused entrypoint (`stage1_lamp_broken_scaleup.py`) that reuses every already-tested piece of `stage1_jlens_pilot.py` (`pick_distinct_labeled_images`, `run_image`, `evaluate_decision_rule`, `CLASS_PROXY_WORDS`, `DECISION_RULE_LAYER`) unchanged — only the target class and image count differ from the four-class run. Deliberately does **not** re-run lamp broken's original two images (`validation:35`, `validation:38`) — those results are already collected and locally saved; this run's exclusion set adds them on top of `ALREADY_USED_IMAGES` so the 6 new images are guaranteed distinct from every image used anywhere in the pilot so far. The two rounds' JSON results combine into one 8-image sample for analysis after this run, via the same kind of pure re-analysis script used for the check-4 confound investigation — not built into the pipeline itself, since it's specific to this investigation, not reusable pipeline logic.

**Tech Stack:** Same as every prior Alex-Wu stage — Python 3.11, `uv`, PyTorch/Transformers via `qwen`, Colab T4, pytest for pure-logic pieces (none new this round — see Task 1).

**Spec:** `members/alex_wu/plans/2026-09-17-stage1-remaining-classes.md`'s check-4 confound Outcome update — this plan directly extends its "not yet done" line about testing whether more samples change the picture, focused specifically on the one candidate (lamp broken) actually worth the added GPU cost.

## Experimental design

**Not a new methodology** — same four conditions, same decision rule, same fixed `DECISION_RULE_LAYER=9`, same candidate word panel. Only the sample size for one class changes (2 → 8 images).

**Why lamp broken specifically, not a bigger multi-class round:** of all six CarDD classes tested so far, lamp broken is the only one whose failure is entirely concentrated in the one check (check 4) already suspected of being unreliable (see the check-4 confound investigation). Spending additional GPU budget on the other five classes wouldn't test anything new; spending it on lamp broken directly tests the two live questions — is the near-tie real, and does `" weather"`'s edge shrink with more same-class samples (a cleaner, single-class version of the pooled-across-classes check already run).

**Runtime:** 6 new images × 4 conditions × 5 layers × 9 words = up to ~1080 backward passes — comparable to roughly 3 of the previous round's classes combined. Expect a long single Colab session; same guidance as before about keeping the tab active.

**Recording:** each new image writes its own `results/discovery-controls-<id>.json` (same as every prior round — already git-excluded). The combined 8-image analysis (old 2 + new 6) happens after download, as a follow-up script — not fabricated or assumed here.

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- No underscore-prefixed cross-module imports (matches the codebase's existing convention — see `_TORCH_DTYPES`'s "Mirrors X" comment pattern in `stage1_jlens_pilot.py`/`stage1_class_scan.py`): `_TORCH_DTYPES`, `_require_module`, `_require_tensor` are redefined locally in the new file, not imported.
- Label-free protocol: unchanged, reuses `LABEL_FREE_PROMPT`/`LABEL_FREE_PROMPT_PARAPHRASE` via `run_image`.
- GPU-dependent code (`main`) is a documented manual Colab run.
- Git commit messages on this branch must never include a "Co-Authored-By: Claude" trailer.

---

### Task 1: `stage1_lamp_broken_scaleup.py` (manual GPU run, no new pure logic)

**Files:**
- Create: `members/alex_wu/experiments/stage1_lamp_broken_scaleup.py`

**Interfaces:**
- Consumes (public names only, no underscore-prefixed imports): `pick_distinct_labeled_images`, `run_image`, `evaluate_decision_rule`, `CLASS_PROXY_WORDS`, `DECISION_RULE_LAYER`, `ALREADY_USED_IMAGES`, `DAMAGE_WORD_CANDIDATES`, `RANDOM_LABEL_CANDIDATES`, `single_token_candidates`, `sweep_layers` from `stage1_jlens_pilot.py`; `resolve_device` from `stage0_cardd_baseline.py`.

- [x] **Step 1: Write the file**

```python
"""Stage 1 scale-up: does lamp broken's near-tie with weather (see
plans/2026-09-17-stage1-remaining-classes.md's check-4 confound update --
validation:35 lost by 0.8%, validation:38 by 0.2%) hold up with more images,
or was it a 2-image coincidence? Reuses every piece of stage1_jlens_pilot.py
unchanged -- only the target class and sample count differ from the
original 4-class run.
"""

from __future__ import annotations

from pathlib import Path

import torch

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    ALREADY_USED_IMAGES,
    CLASS_PROXY_WORDS,
    DAMAGE_WORD_CANDIDATES,
    DECISION_RULE_LAYER,
    RANDOM_LABEL_CANDIDATES,
    evaluate_decision_rule,
    pick_distinct_labeled_images,
    run_image,
    single_token_candidates,
    sweep_layers,
)
from torch import nn
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
)

TARGET_CLASS = "lamp broken"
PROXY_WORD = CLASS_PROXY_WORDS[TARGET_CLASS]

# lamp broken's own two images from the remaining-classes round (validation:35,
# validation:38) are already collected and scored -- excluded here so this
# run picks genuinely new images to add to that sample, not repeats.
ALREADY_USED_FOR_LAMP_BROKEN: frozenset[str] = ALREADY_USED_IMAGES | {
    "validation:35",
    "validation:38",
}

# Brings the total lamp-broken sample from 2 to 8 images.
NEW_SAMPLE_COUNT = 6

# Mirrors stage0_cardd_baseline._TORCH_DTYPES / stage1_jlens_pilot._TORCH_DTYPES
# (both private, so redefined here rather than importing an underscore-prefixed
# name across modules -- same reasoning as those two files use for each other).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _require_module(value: object, label: str) -> nn.Module:
    """Narrow a dynamically-fetched attribute to a Module, mirroring
    stage1_jlens_pilot._require_module."""
    if not isinstance(value, nn.Module):
        raise TypeError(f"{label} must be a torch module")
    return value


def _require_tensor(value: object, label: str) -> torch.Tensor:
    """Narrow a dynamically-fetched attribute to a Tensor, mirroring
    stage1_jlens_pilot._require_tensor."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must be a tensor")
    return value


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the lamp-broken scale-up")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    images = pick_distinct_labeled_images(
        split,
        TARGET_CLASS,
        count=NEW_SAMPLE_COUNT,
        exclude=frozenset(ALREADY_USED_FOR_LAMP_BROKEN),
    )

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    lm_head = _require_module(model.lm_head, "model.lm_head")
    lm_head_weight = _require_tensor(lm_head.weight, "lm_head.weight")

    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    all_words = DAMAGE_WORD_CANDIDATES + RANDOM_LABEL_CANDIDATES
    candidates = single_token_candidates(tokenizer, all_words)
    print(f"single-token candidates: {candidates}")

    layers = sweep_layers(architecture.num_layers, fractions=(0.1, 0.25, 0.5, 0.75, 0.9))
    print(
        f"##### class={TARGET_CLASS!r} proxy={PROXY_WORD!r} "
        f"images={[i.identity for i in images]} #####"
    )

    for image in images:
        record = run_image(
            image,
            cardd_root,
            model=model,
            processor=processor,
            architecture=architecture,
            lm_head=lm_head,
            lm_head_weight=lm_head_weight,
            layers=layers,
            candidates=candidates,
            device=device,
            dtype=dtype,
        )
        outcome = evaluate_decision_rule(record, PROXY_WORD, layer=DECISION_RULE_LAYER)
        print(f"  decision rule for {image.identity}: passed={outcome.passed_count}/4 {outcome}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [x] **Step 2: Lint, type-check, structural verification**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv run ruff format members/alex_wu/experiments/stage1_lamp_broken_scaleup.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_lamp_broken_scaleup.py
uv run pytest members/alex_wu/tests -q
uv run python -m members.alex_wu.experiments.stage1_lamp_broken_scaleup
```
No new tests: this file introduces no new pure-logic function, only a thin `main()` composed entirely of already-tested pieces (mirrors `stage1_class_scan.py`'s precedent where the only new pure function got its own tests — here there is none). Expect the last command to fail only on the local `set CARDD_ROOT`/missing-torchvision wall, same as every prior stage's local check.

- [x] **Step 3: Commit**

```bash
git add members/alex_wu/experiments/stage1_lamp_broken_scaleup.py members/alex_wu/plans/2026-09-17-lamp-broken-scaleup.md
git commit -m "feat(alex-wu): lamp broken scale-up - 6 more images, testing the near-tie with weather"
```

---

### Task 2: Colab run and combined-sample analysis (manual)

- [x] **Step 1: Add a Colab cell and run**

Add a new cell to `colab_runner.ipynb` running:
```
!uv run python -m members.alex_wu.experiments.stage1_lamp_broken_scaleup
```

- [x] **Step 2: Download and merge with the existing 2 images**

Download the 6 new `discovery-controls-validation-*.json` files the same way as the remaining-classes round (zip + `files.download`), drop them into the local `members/alex_wu/experiments/results/` alongside the already-present `validation-35`/`validation-38` files from the prior round.

- [x] **Step 3: Re-run the check-4 confound analysis on the full 8-image lamp-broken sample**

Same style of pure re-analysis as `2026-09-17-stage1-remaining-classes.md`'s check-4 confound update (word stability, running cumulative average) — restricted to lamp broken's now-8 images instead of the prior pooled-across-classes 9. Append results as a new Outcome section on this plan doc; do not fabricate numbers before the real run.

---

## Outcome (2026-09-17, Colab T4 run, 6 new images + 2 already-collected)

Ran to completion. All 6 new images confirmed distinct from every image used anywhere else in the pilot (Task 1's exclusion held). Full 8-image lamp-broken sample, decision rule at `DECISION_RULE_LAYER=9`:

| Image | Passed | Check 1 (blank) | Check 2 (shuffled) | Check 3 (paraphrase) | Check 4 (random labels) | Weather margin |
|---|---|---|---|---|---|---|
| validation:35 (prior round) | 3/4 | PASS | PASS | PASS | FAIL | weather +0.8% |
| validation:38 (prior round) | 3/4 | PASS | PASS | PASS | FAIL | weather +0.2% |
| validation:47 | 3/4 | PASS | PASS | PASS | FAIL | weather +2.7% |
| validation:54 | 2/4 | PASS | PASS | **FAIL** | FAIL | weather +16.8% |
| validation:80 | 3/4 | PASS | PASS | PASS | FAIL | weather +10.8% |
| validation:83 | 3/4 | PASS | PASS | PASS | FAIL | weather +11.4% |
| **validation:102** | **4/4** | PASS | PASS | PASS | **PASS** | **target beats weather by 0.02%** |
| validation:136 | 3/4 | PASS | PASS | PASS | FAIL | weather +7.4% |

**Three findings, one of which corrects the prior round's framing:**

1. **The 2-image "near-tie" was partly a lucky draw, not a stable near-zero gap.** The mean weather margin across all 8 images is **6.25%** (validation:35/38's 0.2–0.8% margins were the two smallest of the eight, not representative of the average — the 6 new images range from 0.02% ahead of weather up to 16.8% behind it). Scaling the sample changed the picture exactly the way it was supposed to: it replaced two favorable data points with a fuller, more honest distribution.

2. **Despite that correction, lamp broken remains the strongest candidate found in this pilot by a wide margin.** A 6.25% average gap to weather is still an order of magnitude smaller than every other class's average (crack/dent/scratch/glass-shatter/tire-flat all averaged 50–100%+ in the remaining-classes round). Checks 1–2 (destructive controls) passed on all 8/8 images with no exceptions, and check 3 (paraphrase robustness) passed on 7/8 — both far more consistent than any other candidate tested.

3. **validation:102 is the first fully-passing result (4/4) anywhere in this entire pilot** — the target word `" broken"` genuinely outscored `" weather"` on this one image, by a small but real margin (0.02%, not a rounding artifact of the printed precision). One win out of 8 does not establish that lamp broken "passes" check 4 in general, but it is the first direct evidence that a real candidate concept *can* beat the check-4 confound under the right image, not just theoretically.

**Reading, matching the honest-negative-result standard used throughout this pilot:** lamp broken has not "passed" discovery-controls in the clean, unqualified sense — check 4 still fails on 7 of 8 images, and this pilot has separately established (see the remaining-classes plan's check-4 confound update) that check 4 is itself confounded by a content-independent property of certain words. What this round adds is a properly-sized, not-cherry-picked estimate of *how close* lamp broken gets (≈6% short on average, versus 50%+ for every other class) and one concrete existence proof that the gap can be crossed. Whether that is enough to call lamp broken "found" depends on whether check 4 gets fixed or dropped from the decision rule — a call this plan does not make on its own.

---

## Self-review

- **Spec coverage:** scale-up target (lamp broken specifically, 2→8 images) and rationale (only candidate whose sole failure is the suspect check) — "Experimental design"; reuse of existing tested pipeline pieces with no re-implementation — Task 1; no underscore-prefixed cross-module imports — Global Constraints and Task 1's local redefinitions; combined-sample analysis deferred to real data, not fabricated — Task 2.
- **Placeholder scan:** none in Task 1 (complete file given). Task 2 is explicitly a manual/Outcome-pending task, consistent with every prior GPU-run task in this project.
- **Type consistency:** `main()`'s call to `pick_distinct_labeled_images(split, TARGET_CLASS, count=NEW_SAMPLE_COUNT, exclude=frozenset(ALREADY_USED_FOR_LAMP_BROKEN))` matches the tested signature from `2026-09-17-stage1-remaining-classes.md` Task 1. `evaluate_decision_rule(record, PROXY_WORD, layer=DECISION_RULE_LAYER)` matches Task 2 of that same plan.
