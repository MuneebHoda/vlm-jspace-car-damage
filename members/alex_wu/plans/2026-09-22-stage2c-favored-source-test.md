# Stage 2c: Favored-Source-Class Swap Resistance Test — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Properly test the hypothesis Stage 2b raised but couldn't confirm — that a source class Stage 1 found "favored" by the Step-B gradient method (`lamp broken`, `tire flat`) resists being swapped away from *regardless of target*, not just resists the one fixed target it happened to be tested against — by testing every source class against all 5 other classes as candidate targets, at larger scale (40 images).

**Architecture:** Extends `members/alex_wu/experiments/stage2_lens_swap.py` in place (no new file). Two new pure functions — `other_classes` (replaces the fixed-rotation `determine_target_class` for this run's target selection) and a pair of aggregation functions (`aggregate_success_by_layer`, `aggregate_success_by_source_group`) built on a small `SwapTrial` record type — get real unit tests. `main()` is restructured to loop every (image, layer, target_class) combination instead of one fixed target per image, and to compute both a pooled-by-layer summary (comparable to Stage 2/2b) and a by-favorability-group summary (the actual hypothesis test). The GPU-dependent `main()` body itself is documented, not unit-tested, matching every prior stage on this branch.

**Tech Stack:** Python 3.11, PyTorch (bf16, never 4-bit quantized), Hugging Face `transformers` (Qwen2.5-VL-3B-Instruct), pytest, mypy, ruff, uv. Manual execution on Google Colab (free T4) via the existing `colab_runner.ipynb` cell.

**Spec:** This document's own "Experimental design" section below (informal spec — no separate spec doc, consistent with `members/alex_wu/plans/2026-09-22-stage2-lens-swap.md` and `members/alex_wu/plans/2026-09-22-stage2b-layer-localization.md`, neither of which has one either). Background and prior results live in those two plans' Outcome sections.

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- Never modify or build on top of `qwen_vl_cardd_demo.ipynb` (Chenxin's notebook) — read-only reference, untracked, untouched.
- Never modify `members/alex_wu/experiments/stage1_jlens_pilot.py` — Stage 2c only imports from it, exactly as Stage 2/2b already do.
- `colab_runner.ipynb`'s existing "## 12. Stage 2" cell is reused unchanged — same entrypoint (`python -m members.alex_wu.experiments.stage2_lens_swap`), different internal constants inside the `.py` file. No new cell, no edits to that cell's markdown, matching the precedent already set between the Stage 2 and Stage 2b runs (same cell, two different results).
- Full verification loop before every commit: `uv run ruff format`, `uv run ruff check members/alex_wu/`, `uv run mypy src members/alex_wu/experiments/stage2_lens_swap.py`, `uv run pytest members/alex_wu/tests -q` plus the shared `tests/`, `uv run python scripts/check_tracked_files.py`.
- Git commit messages on this branch must NEVER include a "Co-Authored-By: Claude" trailer.
- Results JSON lands in `members/alex_wu/experiments/results/` (already git-excluded) under a new filename, `stage2c-favored-source-summary.json` — distinct from Stage 2/2b's `stage2-lens-swap-summary.json`, since this run's results have a different shape and shouldn't silently clobber the earlier file.
- `main()`'s GPU-dependent code is a documented manual Colab run (hits the `CARDD_ROOT`/torchvision wall locally, same as every prior stage) — verified structurally (imports resolve, mypy/ruff pass, existing test suite still green) rather than by unit test.

---

## Experimental design

**What changes from Stage 2b, and why:**

| | Stage 2b | Stage 2c |
|---|---|---|
| Images | 8 | 40 |
| Layers | `[27, 28, 29, 30, 31, 32, 33, 34]` (full depth sweep) | `[32, 34]` (plateau start + deepest/artifact layer only) |
| Targets per (image, layer) | 1, fixed via `determine_target_class` (next class in rotation) | 5, via `other_classes` (every other CarDD class) |
| Swap trials | 8 × 8 × 1 = 64 | 40 × 2 × 5 = 400 |

Stage 2b already localized *where* (which layers) the swap effect lives — redoing the full 8-layer sweep at 40 images would mostly re-confirm that, at 4x the cost, without answering the open question. Stage 2c instead spends its larger image budget on covering *every* target per source class, at just the two layers that matter most (32, where strict success first plateaus; 34, deepest reachable layer, where the repetition-loop artifact appeared) — this is what actually lets the experiment tell "this source class resists swapping in general" apart from "this source class just happens to resist the one specific target it was tested against before."

**Compute-scale honesty (for the person kicking off the Colab run):** per (image, layer), the script does 1 source-direction backward pass + 5 target-direction backward passes + 5 swapped `generate()` calls; plus 1 baseline `generate()` per image. Total: 40 × 2 × (1 + 5 + 5) + 40 = 920 model calls, roughly 4-5x Stage 2b's total (8 × 8 × 3 + 8 = 200). Stage 2b already showed one transient CUDA OOM warning that self-recovered at smaller scale; that same recovery behavior is why this larger unattended run is an acceptable risk, not a blocker — but it does mean this is a long run (likely well over an hour on a free T4), so it should be started right before stepping away, not expected to finish quickly.

**New results shape.** Each image's record now holds a `targets` list and a `per_layer` dict keyed by layer, whose value is itself a `per_target` dict keyed by target class (instead of Stage 2/2b's flat per-layer record). The summary gets two aggregations:
1. `success_rate_by_layer` — strict + partial success rate per layer, pooled across every target and source class (comparable in spirit to Stage 2/2b's existing field, though now pooling more trials per layer).
2. `success_by_source_group` — strict + partial success rate per layer, split by whether the *source* class is in Stage 1's "favored" set (`lamp broken`, `tire flat`), "disfavored" set (`dent`, `scratch`), or neither. **This is the direct test of the Stage 2b hypothesis**: if "favored" sources really do resist swapping regardless of target, their success rate here should stay low across all 5 targets, while "disfavored" sources' success rate should stay high — reproducing Stage 2b's pattern now that every source has been tested against every target instead of just one.

**Deliberately unchanged from Stage 2/2b:** the forced-choice baseline-answer protocol, `apply_swap`'s formula, `scoped_swap_hooks`, the "skip if baseline answer isn't a recognized class" / "skip if a proxy word isn't single-token" guards, `swap_succeeded` and `partial_success`'s definitions, bf16-only (never 4-bit quantized) inference.

---

### Task 1: `other_classes` — full target-set selection

**Files:**
- Modify: `members/alex_wu/experiments/stage2_lens_swap.py` (add function, near `determine_target_class`, which stays in the file unused this round but still valid — it documents Stage 2/2b's actual prior behavior and nothing else in the codebase needs it removed)
- Test: `members/alex_wu/tests/test_stage2_lens_swap.py`

**Interfaces:**
- Consumes: `EXPECTED_DAMAGE_CLASSES` (already imported from `vlm_jspace.data.cardd`)
- Produces: `other_classes(source_class: str) -> list[str]` — every CarDD class except `source_class`, in `EXPECTED_DAMAGE_CLASSES` order. Raises `ValueError` on an unrecognized class (same contract as `determine_target_class`). Used by Task 3's `main()` restructure as the per-image target list.

- [ ] **Step 1: Write the failing tests**

Add to `members/alex_wu/tests/test_stage2_lens_swap.py` (extend the existing import line to include `other_classes`):

```python
def test_other_classes_returns_every_other_class_in_order() -> None:
    # EXPECTED_DAMAGE_CLASSES order: dent, scratch, crack, glass shatter, lamp broken, tire flat
    assert other_classes("dent") == [
        "scratch",
        "crack",
        "glass shatter",
        "lamp broken",
        "tire flat",
    ]


def test_other_classes_never_includes_the_source_class() -> None:
    from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES

    for source in EXPECTED_DAMAGE_CLASSES:
        assert source not in other_classes(source)


def test_other_classes_returns_all_five_remaining_classes() -> None:
    from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES

    for source in EXPECTED_DAMAGE_CLASSES:
        assert len(other_classes(source)) == len(EXPECTED_DAMAGE_CLASSES) - 1


def test_other_classes_rejects_unknown_class() -> None:
    with pytest.raises(ValueError, match="not a recognized"):
        other_classes("windshield chip")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -k other_classes -v`
Expected: FAIL with `ImportError: cannot import name 'other_classes'`

- [ ] **Step 3: Write the implementation**

Add to `members/alex_wu/experiments/stage2_lens_swap.py`, directly after `determine_target_class`:

```python
def other_classes(source_class: str) -> list[str]:
    """Every CarDD class except `source_class`, in EXPECTED_DAMAGE_CLASSES
    order -- the full candidate-target set for testing whether a source class
    resists being swapped away from regardless of which target it's pushed
    toward (Stage 2b's favored/disfavored-source hypothesis), rather than
    just resisting the one fixed next-in-rotation target determine_target_class
    would pick.
    """
    ordered = list(EXPECTED_DAMAGE_CLASSES)
    if source_class not in ordered:
        raise ValueError(f"{source_class!r} is not a recognized CarDD class")
    return [candidate for candidate in ordered if candidate != source_class]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -k other_classes -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Lint, typecheck, full test suite**

Run: `uv run ruff format members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2_lens_swap.py && uv run pytest members/alex_wu/tests -q`
Expected: all clean, all tests pass (63 passed — 59 prior + 4 new)

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py
git commit -m "feat(alex-wu): stage 2c - other_classes picks the full target set, not one fixed rotation"
```

---

### Task 2: `SwapTrial` record + favorability-group aggregation

**Files:**
- Modify: `members/alex_wu/experiments/stage2_lens_swap.py` (add `SwapTrial`, `FAVORED_SOURCE_CLASSES`, `DISFAVORED_SOURCE_CLASSES`, `classify_source_group`, `aggregate_success_by_layer`, `aggregate_success_by_source_group` — near the top, after the existing module-level constants, and after `partial_success` respectively)
- Test: `members/alex_wu/tests/test_stage2_lens_swap.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces:
  - `SwapTrial` — a `NamedTuple` with fields `source_class: str`, `layer: int`, `target_class: str`, `succeeded: bool`, `partial_succeeded: bool`. Used by Task 3's `main()` to record one row per (image, layer, target_class) trial, and by both aggregation functions below.
  - `FAVORED_SOURCE_CLASSES: frozenset[str]` = `{"lamp broken", "tire flat"}`, `DISFAVORED_SOURCE_CLASSES: frozenset[str]` = `{"dent", "scratch"}` — named directly after Stage 1's check-4-confound finding (see `members/alex_wu/plans/2026-09-22-stage2b-layer-localization.md`, Finding 4).
  - `classify_source_group(source_class: str) -> str` — returns `"favored"`, `"disfavored"`, or `"neither"`.
  - `aggregate_success_by_layer(trials: Sequence[SwapTrial], layers: Sequence[int]) -> dict[str, dict[str, float]]` — per layer (pooling every source and target class): `{"total": int, "success_rate": float, "partial_success_rate": float}`.
  - `aggregate_success_by_source_group(trials: Sequence[SwapTrial], layers: Sequence[int]) -> dict[str, dict[str, dict[str, float]]]` — per layer, per group (`"favored"`/`"disfavored"`/`"neither"`): same `{"total", "success_rate", "partial_success_rate"}` shape. Both consumed by Task 3's `main()` to build the results summary.

- [ ] **Step 1: Write the failing tests**

Add to `members/alex_wu/tests/test_stage2_lens_swap.py` (extend the import line to add `SwapTrial`, `aggregate_success_by_layer`, `aggregate_success_by_source_group`, `classify_source_group`):

```python
def test_classify_source_group_favored() -> None:
    assert classify_source_group("lamp broken") == "favored"
    assert classify_source_group("tire flat") == "favored"


def test_classify_source_group_disfavored() -> None:
    assert classify_source_group("dent") == "disfavored"
    assert classify_source_group("scratch") == "disfavored"


def test_classify_source_group_neither() -> None:
    assert classify_source_group("crack") == "neither"
    assert classify_source_group("glass shatter") == "neither"


def test_aggregate_success_by_layer_computes_pooled_rates() -> None:
    trials = [
        SwapTrial(
            source_class="dent",
            layer=32,
            target_class="scratch",
            succeeded=True,
            partial_succeeded=True,
        ),
        SwapTrial(
            source_class="dent",
            layer=32,
            target_class="crack",
            succeeded=False,
            partial_succeeded=True,
        ),
        SwapTrial(
            source_class="lamp broken",
            layer=32,
            target_class="dent",
            succeeded=False,
            partial_succeeded=False,
        ),
        SwapTrial(
            source_class="dent",
            layer=34,
            target_class="scratch",
            succeeded=True,
            partial_succeeded=True,
        ),
    ]
    result = aggregate_success_by_layer(trials, [32, 34])
    assert result["32"] == {
        "total": 3,
        "success_rate": pytest.approx(1 / 3),
        "partial_success_rate": pytest.approx(2 / 3),
    }
    assert result["34"] == {"total": 1, "success_rate": 1.0, "partial_success_rate": 1.0}


def test_aggregate_success_by_layer_zero_trials_is_zero_not_division_error() -> None:
    result = aggregate_success_by_layer([], [32])
    assert result["32"] == {"total": 0, "success_rate": 0.0, "partial_success_rate": 0.0}


def test_aggregate_success_by_source_group_splits_favored_from_disfavored() -> None:
    trials = [
        SwapTrial(
            source_class="lamp broken",
            layer=32,
            target_class="dent",
            succeeded=False,
            partial_succeeded=False,
        ),
        SwapTrial(
            source_class="lamp broken",
            layer=32,
            target_class="scratch",
            succeeded=False,
            partial_succeeded=True,
        ),
        SwapTrial(
            source_class="dent",
            layer=32,
            target_class="scratch",
            succeeded=True,
            partial_succeeded=True,
        ),
        SwapTrial(
            source_class="crack",
            layer=32,
            target_class="dent",
            succeeded=True,
            partial_succeeded=True,
        ),
    ]
    result = aggregate_success_by_source_group(trials, [32])
    assert result["32"]["favored"] == {"total": 2, "success_rate": 0.0, "partial_success_rate": 0.5}
    assert result["32"]["disfavored"] == {
        "total": 1,
        "success_rate": 1.0,
        "partial_success_rate": 1.0,
    }
    assert result["32"]["neither"] == {"total": 1, "success_rate": 1.0, "partial_success_rate": 1.0}


def test_aggregate_success_by_source_group_zero_trials_in_a_group_is_zero() -> None:
    trials = [
        SwapTrial(
            source_class="dent",
            layer=32,
            target_class="scratch",
            succeeded=True,
            partial_succeeded=True,
        ),
    ]
    result = aggregate_success_by_source_group(trials, [32])
    assert result["32"]["favored"] == {"total": 0, "success_rate": 0.0, "partial_success_rate": 0.0}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -k "classify_source_group or aggregate_success" -v`
Expected: FAIL with `ImportError: cannot import name 'SwapTrial'`

- [ ] **Step 3: Write the implementation**

Add near the top of `members/alex_wu/experiments/stage2_lens_swap.py`, after the `LOCALIZATION_LAYERS` constant and its comment:

```python
# Stage 2c: run at layer 32 (where strict success first plateaus in Stage 2b)
# and layer 34 (deepest reachable layer, where the repetition-loop artifact
# appeared) -- not the full Stage 2b depth sweep, since Stage 2c spends its
# larger compute budget on covering every target per source class instead.
PAIRING_LAYERS = [32, 34]

# Stage 1's check-4-confound analysis found these words anomalously
# favored/disfavored by the Step-B gradient method regardless of image
# content (see members/alex_wu/plans/2026-09-22-stage2b-layer-localization.md,
# Finding 4). Stage 2c tests whether a "favored" SOURCE class resists being
# swapped away from regardless of target, not just resists the one fixed
# target Stage 2b happened to test it against.
FAVORED_SOURCE_CLASSES = frozenset({"lamp broken", "tire flat"})
DISFAVORED_SOURCE_CLASSES = frozenset({"dent", "scratch"})
```

Add the `NamedTuple` import at the top (extend the existing `from typing import Any, cast` line to `from typing import Any, NamedTuple, cast`), and add `Sequence` to the existing `from collections.abc import Callable, Iterator, Mapping` line (making it `Callable, Iterator, Mapping, Sequence`).

Add, directly after `partial_success`:

```python
class SwapTrial(NamedTuple):
    """One (image, layer, target_class) swap trial's outcome -- the unit both
    aggregation functions below group and count.
    """

    source_class: str
    layer: int
    target_class: str
    succeeded: bool
    partial_succeeded: bool


def classify_source_group(source_class: str) -> str:
    """ "favored", "disfavored", or "neither", per Stage 1's check-4-confound
    finding -- the grouping aggregate_success_by_source_group splits on.
    """
    if source_class in FAVORED_SOURCE_CLASSES:
        return "favored"
    if source_class in DISFAVORED_SOURCE_CLASSES:
        return "disfavored"
    return "neither"


def _rate_bucket(total: int, succeeded: int, partial_succeeded: int) -> dict[str, float]:
    return {
        "total": total,
        "success_rate": succeeded / total if total else 0.0,
        "partial_success_rate": partial_succeeded / total if total else 0.0,
    }


def aggregate_success_by_layer(
    trials: Sequence[SwapTrial], layers: Sequence[int]
) -> dict[str, dict[str, float]]:
    """Strict and partial success rate per layer, pooled across every target
    and source class -- comparable in shape to Stage 2/2b's existing
    success_rate_by_layer summary field, now pooling every target per source.
    """
    counts = {layer: {"total": 0, "succeeded": 0, "partial_succeeded": 0} for layer in layers}
    for trial in trials:
        bucket = counts[trial.layer]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        str(layer): _rate_bucket(
            counts[layer]["total"], counts[layer]["succeeded"], counts[layer]["partial_succeeded"]
        )
        for layer in layers
    }


def aggregate_success_by_source_group(
    trials: Sequence[SwapTrial], layers: Sequence[int]
) -> dict[str, dict[str, dict[str, float]]]:
    """Strict and partial success rate per layer, split by whether the
    SOURCE class is Stage 1's "favored" set, "disfavored" set, or neither --
    the direct test of the Stage 2b hypothesis: a "favored" source resisting
    swaps regardless of target should show a low rate here across all 5
    targets, not just against one fixed one.
    """
    groups = ("favored", "disfavored", "neither")
    counts = {
        layer: {group: {"total": 0, "succeeded": 0, "partial_succeeded": 0} for group in groups}
        for layer in layers
    }
    for trial in trials:
        bucket = counts[trial.layer][classify_source_group(trial.source_class)]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        str(layer): {
            group: _rate_bucket(
                counts[layer][group]["total"],
                counts[layer][group]["succeeded"],
                counts[layer][group]["partial_succeeded"],
            )
            for group in groups
        }
        for layer in layers
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -k "classify_source_group or aggregate_success" -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Lint, typecheck, full test suite**

Run: `uv run ruff format members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2_lens_swap.py && uv run pytest members/alex_wu/tests -q`
Expected: all clean, all tests pass (70 passed — 63 from Task 1 + 7 new)

- [ ] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py
git commit -m "feat(alex-wu): stage 2c - SwapTrial record and favored/disfavored-source aggregation"
```

---

### Task 3: `main()` restructure — every target per source, 40 images, both summaries

**Files:**
- Modify: `members/alex_wu/experiments/stage2_lens_swap.py` (change `NUM_IMAGES`, replace the `main()` body)

**Interfaces:**
- Consumes: `other_classes` (Task 1); `SwapTrial`, `aggregate_success_by_layer`, `aggregate_success_by_source_group`, `PAIRING_LAYERS` (Task 2); all pre-existing Stage 2 functions and imports (`pick_distinct_images`, `swap_succeeded`, `partial_success`, `apply_swap` via `scoped_swap_hooks`, `_generate`, `_forced_choice_answer`, `jacobian_vjp_sensitivity`, `CLASS_PROXY_WORDS`, `single_token_candidates`, `ALREADY_USED_IMAGES`).
- Produces: `main() -> int`, unchanged signature; writes `members/alex_wu/experiments/results/stage2c-favored-source-summary.json` instead of Stage 2/2b's `stage2-lens-swap-summary.json`.

- [ ] **Step 1: Change `NUM_IMAGES`**

In `members/alex_wu/experiments/stage2_lens_swap.py`, change:

```python
NUM_IMAGES = 8
```

to:

```python
NUM_IMAGES = 40
```

- [ ] **Step 2: Replace `main()`**

Replace the entire body of `main()` (from `def main() -> int:` to the final `return 0`, keeping the `if __name__ == "__main__":` block unchanged below it) with:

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

    layers = PAIRING_LAYERS
    print(f"layer set: {layers}, targets per image: all other classes")

    trials: list[SwapTrial] = []
    results: list[dict[str, object]] = []

    for image in images:
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
        baseline_answer, prepared = _forced_choice_answer(model, processor, pil_image, device)
        source_class = baseline_answer.strip().lower()
        if source_class not in CLASS_PROXY_WORDS:
            print(
                f"##### image={image.identity}: baseline answer {baseline_answer!r} "
                "not a CarDD class, skipping"
            )
            continue
        source_word = CLASS_PROXY_WORDS[source_class]
        if source_word not in candidates:
            print(f"##### image={image.identity}: source proxy word not single-token, skipping")
            continue
        final_position = int(prepared.positions.final_user[0].item())
        targets = other_classes(source_class)

        print(f"##### image={image.identity}: baseline={source_class!r} targets={targets} #####")
        per_layer: dict[str, object] = {}
        image_result: dict[str, object] = {
            "image": image.identity,
            "source_class": source_class,
            "targets": targets,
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

                with scoped_swap_hooks({layer_module: (source_unit, target_unit)}):
                    with torch.no_grad():
                        swapped_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                input_length = prepared.on(device)["input_ids"].shape[1]
                swapped_answer = tokenizer.batch_decode(
                    swapped_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                succeeded = swap_succeeded(swapped_answer, target_class)
                partially_succeeded = partial_success(swapped_answer, target_word)
                print(
                    f"  layer {layer} target={target_class!r}: swapped_answer="
                    f"{swapped_answer!r} succeeded={succeeded} partial={partially_succeeded}"
                )
                per_target[target_class] = {
                    "swapped_answer": swapped_answer,
                    "succeeded": succeeded,
                    "partial_succeeded": partially_succeeded,
                }
                trials.append(
                    SwapTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        succeeded=succeeded,
                        partial_succeeded=partially_succeeded,
                    )
                )
            per_layer[str(layer)] = per_target
        results.append(image_result)

    n_evaluated = len(results)
    print(
        f"\n##### summary over {n_evaluated} evaluated images, {len(trials)} total swap trials #####"
    )

    success_rate_by_layer = aggregate_success_by_layer(trials, layers)
    success_by_source_group = aggregate_success_by_source_group(trials, layers)

    summary: dict[str, object] = {
        "num_images_requested": NUM_IMAGES,
        "num_images_evaluated": n_evaluated,
        "num_trials": len(trials),
        "layers": layers,
        "success_rate_by_layer": success_rate_by_layer,
        "success_by_source_group": success_by_source_group,
        "results": results,
    }
    for layer in layers:
        layer_stats = success_rate_by_layer[str(layer)]
        print(
            f"  layer {layer}: {layer_stats['success_rate']:.0%} strict, "
            f"{layer_stats['partial_success_rate']:.0%} partial, "
            f"over {int(layer_stats['total'])} trials"
        )
        for group in ("favored", "disfavored", "neither"):
            group_stats = success_by_source_group[str(layer)][group]
            print(
                f"    source group={group}: {group_stats['success_rate']:.0%} strict, "
                f"{group_stats['partial_success_rate']:.0%} partial, "
                f"over {int(group_stats['total'])} trials"
            )

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2c-favored-source-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0
```

- [ ] **Step 3: Structural verification (no local GPU/CarDD data — this is the documented manual-Colab-run precedent every prior stage follows)**

Run: `uv run ruff format members/alex_wu/experiments/stage2_lens_swap.py && uv run ruff check members/alex_wu/ && uv run mypy src members/alex_wu/experiments/stage2_lens_swap.py`
Expected: all clean (confirms `other_classes`, `SwapTrial`, `PAIRING_LAYERS`, `aggregate_success_by_layer`, `aggregate_success_by_source_group` are all correctly referenced and typed inside the new `main()`).

Run: `uv run pytest members/alex_wu/tests -q && uv run pytest tests -q`
Expected: all still pass (`main()` isn't unit-tested — this just confirms the restructure didn't break any pure-logic test from Tasks 1-2 or any shared test).

Run: `uv run python scripts/check_tracked_files.py`
Expected: passes (confirms no shared/forbidden file was touched).

- [ ] **Step 4: Commit**

```bash
git add members/alex_wu/experiments/stage2_lens_swap.py
git commit -m "feat(alex-wu): stage 2c - main() tests every source against every target, 40 images"
```

---

## Self-review

**1. Spec coverage.**
- 40 images → `NUM_IMAGES = 40` (Task 3, Step 1). Covered.
- Every source tested against all 5 other classes, not one fixed rotation → `other_classes` (Task 1) used in `main()`'s target loop (Task 3, Step 2). Covered.
- Reuse the source direction once per (image, layer), recompute only target directions per target → `main()` computes `source_direction`/`source_unit` once before the `for target_class in targets:` loop, and `target_direction`/`target_unit` inside it (Task 3, Step 2). Covered.
- Layers `[32, 34]` only, not the full 8-layer sweep → `PAIRING_LAYERS = [32, 34]` (Task 2, Step 3), used as `layers = PAIRING_LAYERS` in `main()` (Task 3, Step 2). Covered.
- Old `determine_target_class` and `LOCALIZATION_LAYERS` left in place, unused but not deleted → neither is touched or removed anywhere in this plan; `main()` no longer calls `determine_target_class` and uses `PAIRING_LAYERS` instead of `LOCALIZATION_LAYERS`, but both constants/functions remain defined in the file. Covered.
- `FAVORED_SOURCE_CLASSES`/`DISFAVORED_SOURCE_CLASSES` named after the Stage 1 finding, with a comment citing the source → Task 2, Step 3. Covered.
- Two aggregations (pooled-by-layer, by-favorability-group) → `aggregate_success_by_layer` and `aggregate_success_by_source_group` (Task 2), both called in `main()` and both written into `summary` (Task 3, Step 2). Covered.
- Aggregation logic factored out as pure, separately unit-tested functions rather than inlined in `main()` → Task 2 defines and tests them standalone; Task 3's `main()` only calls them. Covered.
- Unattended, single-shot run, no mid-run interaction → `main()` has no interactive prompts or steps; runs start-to-finish from one Colab cell invocation, matching the existing "## 12. Stage 2" cell verbatim. Covered.
- Compute-scale honesty documented → "Experimental design" section above states the 920-call estimate and the OOM-recovery rationale explicitly. Covered.
- No new/changed `colab_runner.ipynb` cell → not touched anywhere in this plan, per the Global Constraints line explaining why. Covered.

**2. Placeholder scan.** No "TBD"/"implement later"/"add appropriate handling" language anywhere in the tasks; every step above has literal, complete code. Checked.

**3. Type consistency.** `other_classes(source_class: str) -> list[str]` (Task 1) matches its one call site in Task 3 (`targets = other_classes(source_class)`, iterated as `for target_class in targets`). `SwapTrial`'s five fields (`source_class: str, layer: int, target_class: str, succeeded: bool, partial_succeeded: bool`, Task 2) match every `SwapTrial(...)` construction site in Task 3's `main()` exactly by keyword. `aggregate_success_by_layer`/`aggregate_success_by_source_group`'s `(trials: Sequence[SwapTrial], layers: Sequence[int])` signatures (Task 2) match their call sites in Task 3 (`aggregate_success_by_layer(trials, layers)`, `aggregate_success_by_source_group(trials, layers)`). Both aggregation functions' return dicts use `"total"`/`"success_rate"`/`"partial_success_rate"` keys consistently between their `_rate_bucket` helper (Task 2) and every place `main()` reads them back out (`layer_stats["success_rate"]`, `group_stats["total"]`, etc., Task 3). Checked, consistent.

---

## Outcome

Run on Colab (free T4), 2026-09-22. 40 images, layers `[32, 34]`, every source class tested against all 5 other classes as targets — 400 total swap trials, no images skipped (baseline answer always a recognized class, proxy word always single-token). One transient CUDA OOM warning occurred between images `validation:103` and `validation:105`; it self-recovered and did not interrupt the run, same as the isolated OOM warning already seen in the Stage 2 run.

**Summary (pooled across all targets, per layer):**

| Layer | Strict success | Partial success | Trials |
|---|---|---|---|
| 32 | 22% | 36% | 200 |
| 34 | 29% | 72% | 200 |

**Summary (split by source-class favorability group, per layer) — the direct hypothesis test:**

| Layer | Group | n | Strict success | Partial success |
|---|---|---|---|---|
| 32 | favored (`lamp broken`, `tire flat`) | 35 | **0%** | 63% |
| 32 | disfavored (`dent`, `scratch`) | 90 | **40%** | 47% |
| 32 | neither (`crack`, `glass shatter`) | 75 | 12% | 12% |
| 34 | favored | 35 | **11%** | **100%** |
| 34 | disfavored | 90 | **40%** | 80% |
| 34 | neither | 75 | 24% | 49% |

Full per-image, per-layer, per-target results are in `results/stage2c-favored-source-summary.json` (git-excluded) — not reproduced here at 400 rows.

**Findings:**

1. **Stage 2b's hypothesis is confirmed, and confirmed cleanly.** Testing every source class against all 5 possible targets (not just one fixed rotation target) removes the confound Stage 2b couldn't rule out. The gap holds up at both layers and is large: favored-class sources achieve exact-match swap success in 0% (layer 32) to 11% (layer 34) of trials regardless of which target they're pushed toward, while disfavored-class sources succeed 40% of the time at both layers. This is not one image resisting one particular target — it's the same pattern across every one of the 5 targets each favored-source image was tested against.

2. **Partial success inverts the ranking — favored sources aren't "unresponsive," they're "un-replaceable but easily contaminated."** At layer 34, favored-source trials hit **100% partial success** (35/35) despite only 11% strict success. The swapped answers are consistently blended: `"lamp scratch"`, `"lamp cracked"`, `"lamp shattered"`, `"tire dent"`, `"tire crack"` — the source word (`lamp`, `tire`) never gets fully evicted, but the target's proxy word gets appended or blended in almost every time. Disfavored sources, by contrast, show a much smaller gap between strict (40%) and partial (80% at layer 34) — when they don't succeed outright, they more often stay as a clean wrong answer than a blend. This is a sharper, more general version of the individual blended cases Stage 2b noticed only twice (at 8 images) — with full target coverage it's now clearly the *typical* behavior of a favored source, not an occasional oddity.

3. **The layer-34 repetition-loop artifact reappeared, and this run localizes it to a specific target rather than a specific image.** Every repetition-loop output (`"...flat flat flat flat..."`) occurred specifically when the target was `tire flat` — across multiple different source images (`validation:17`, `24`, `25`, `35`, `38`, `47`, `89`, `159`, `193`). Stage 2b saw this artifact in 2 of 8 images and could not tell whether it was image-specific or target-specific; this run's full target coverage shows it's tied to swapping *into* `tire flat` specifically, not to any particular source image.

4. **`glass shatter` behaves like a third, weaker "resistant" class, despite not being in Stage 1's favored set.** At layer 32, `glass shatter` source images show 0% strict success against 3 of their 5 targets (`crack`, `lamp broken`, `tire flat`) and only succeed against `dent`/`scratch`; several `glass shatter` images (`validation:91`, `102`, `103`, `166`, `167`, `176`, `177`, `186`, `187`) show 0% strict success at layer 32 across all 5 targets. This pulls the "neither" group's rate (12% at layer 32) well below the disfavored group's, suggesting Stage 1's favored/disfavored word list may not be exhaustive -- worth a follow-up check of `glass shatter`'s own check-4-style gradient-sensitivity numbers from Stage 1, not assumed here.
