# Alex Wu — Stage 2b Layer Localization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Narrow down exactly where Stage 2's sharp 0%→50% success-rate jump happens (somewhere between layer 27 and layer 32 of 36), and stop undercounting the swap's real effect by adding a softer "target word appears anywhere in the answer" metric alongside the existing strict exact-match one.

**Architecture:** A small, targeted edit to Stage 2's existing `main()` — swap the fractional 5-point layer sweep for an explicit, consecutive 8-layer list covering the known transition zone, and add one new pure-logic function (`partial_success`) plus its recording alongside the existing `swap_succeeded` check. No new files, no changes to direction computation, hooks, or image/target selection — those are already tested and unchanged.

**Tech Stack:** Same as Stage 2 — Python 3.11, `uv`, PyTorch/Transformers via `qwen`, Colab T4, pytest for pure-logic pieces.

**Spec:** `members/alex_wu/plans/2026-09-22-stage2-lens-swap.md`'s Outcome section (the real data this plan responds to) and `members/alex_wu/experiments/stage2_lens_swap.py` (the file this plan extends, not recreates).

## Experimental design

**What Stage 2 found:** across 8 images, layers `[3, 9, 18, 27, 32]` scored `0%, 0%, 0%, 0%, 50%` on strict exact-match success. Two of the four "failures" at layer 32 were actually blended answers (`"lamp flat"`, `"tire dent"`) that the strict metric couldn't see as anything but a failure.

**What changes here:**
1. **Layer list**: `[27, 28, 29, 30, 31, 32, 33, 34]` — every layer from the last confirmed 0% point through the practical ceiling (`sweep_layers` elsewhere in this project clamps to `num_layers - 2` = 34; layer 34 is as deep as this codebase's hooking convention reaches, not 35). Replaces the fractional `sweep_layers(architecture.num_layers, fractions=LAYER_FRACTIONS)` call for this run only — `LAYER_FRACTIONS` itself is left in the file (still meaningful, e.g. for a future full re-sweep), just not used by `main()` this round.
2. **Partial-success metric**: `partial_success(swapped_answer: str, target_proxy_word: str) -> bool` — true if the target class's single-token proxy word (stripped of its leading space, lowercased) appears anywhere in the swapped answer's lowercased text. `CLASS_PROXY_WORDS["tire flat"]` is `" flat"` → stripped `"flat"` → present in `"lamp flat"` → `True`. `CLASS_PROXY_WORDS["dent"]` is `" dent"` → stripped `"dent"` → present in `"tire dent"` → `True`. Both metrics are recorded per layer per image; the summary reports both success rates side by side.
3. **Everything else unchanged**: same 8 images (`NUM_IMAGES = 8`, same `ALREADY_USED_IMAGES` exclusion), same forced-choice prompt, same `determine_target_class`, same direction computation (`jacobian_vjp_sensitivity`), same swap mechanics (`apply_swap`, `scoped_swap_hooks`) — none of those are touched or retested here, they're already covered by Stage 2's own test suite and Outcome.

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- Never modify or build on top of `qwen_vl_cardd_demo.ipynb` — read-only reference, untracked, untouched.
- GPU-dependent code (`main`) is a documented manual Colab run reusing the existing "## 12. Stage 2" cell in `colab_runner.ipynb` unchanged (same entrypoint, different internal constants — no new cell needed).
- Full verification loop before every commit: `uv run ruff format`, `uv run ruff check members/alex_wu/`, `uv run mypy src <changed file>`, `uv run pytest members/alex_wu/tests -q` plus the shared `tests/`, `uv run python scripts/check_tracked_files.py`.
- Git commit messages on this branch must never include a "Co-Authored-By: Claude" trailer.
- Results JSON lands in `members/alex_wu/experiments/results/`, already git-excluded.

---

### Task 1: `partial_success` + the layer-list and recording change in `main()`

**Files:**
- Modify: `members/alex_wu/experiments/stage2_lens_swap.py`
- Modify: `members/alex_wu/tests/test_stage2_lens_swap.py`

**Interfaces:**
- Consumes: `CLASS_PROXY_WORDS` (already imported in this file from `stage1_jlens_pilot`).
- Produces: `partial_success(swapped_answer: str, target_proxy_word: str) -> bool`, consumed by this same task's `main()` edit.

- [ ] **Step 1: Write the failing tests**

Add to `test_stage2_lens_swap.py`:

```python
from members.alex_wu.experiments.stage2_lens_swap import partial_success


def test_partial_success_true_when_proxy_word_is_a_substring() -> None:
    assert partial_success("lamp flat", " flat") is True
    assert partial_success("tire dent", " dent") is True


def test_partial_success_true_for_an_exact_match_too() -> None:
    assert partial_success("scratch", " scratch") is True


def test_partial_success_false_when_proxy_word_absent() -> None:
    assert partial_success("dent", " scratch") is False


def test_partial_success_case_insensitive() -> None:
    assert partial_success("LAMP FLAT", " flat") is True
```

- [ ] **Step 2: Run to verify it fails**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -v
```
Expected: FAIL/ERROR — `partial_success` not defined.

- [ ] **Step 3: Write the implementation**

Add to `stage2_lens_swap.py`, directly below `swap_succeeded`:

```python
def partial_success(swapped_answer: str, target_proxy_word: str) -> bool:
    """True if the target class's single-token proxy word (its distinctive
    substring, e.g. "flat" for "tire flat") appears anywhere in the swapped
    answer, case-insensitively -- catches blended answers like "lamp flat" or
    "tire dent" that swap_succeeded's exact match records as plain failures.
    """
    return target_proxy_word.strip().lower() in swapped_answer.lower()
```

- [ ] **Step 4: Run to verify it passes**

```bash
uv run pytest members/alex_wu/tests/test_stage2_lens_swap.py -v
```
Expected: PASS — 19 tests total (15 from Stage 2 + 4 new).

- [ ] **Step 5: Update `main()` — layer list**

Replace:
```python
    layers = sweep_layers(architecture.num_layers, fractions=LAYER_FRACTIONS)
    print(f"layer sweep: {layers}")
```
with:
```python
    layers = LOCALIZATION_LAYERS
    print(f"layer sweep: {layers}")
```

Add the new constant near `LAYER_FRACTIONS` (keep `LAYER_FRACTIONS` itself in place, unused this round but still meaningful for a future full re-sweep):
```python
# Stage 2b: every layer from the last confirmed 0%-success point (27) through
# the practical ceiling (34 -- this project's sweep_layers clamps to
# num_layers - 2, so 34 is as deep as the hooking convention reaches, not 35)
# -- localizes Stage 2's sharp 0%->50% jump instead of guessing where it is.
LOCALIZATION_LAYERS = [27, 28, 29, 30, 31, 32, 33, 34]
```

- [ ] **Step 6: Update `main()` — record and report both metrics**

Replace:
```python
            succeeded = swap_succeeded(swapped_answer, target_class)
            if succeeded:
                success_by_layer[layer] += 1
            print(f"  layer {layer}: swapped_answer={swapped_answer!r} succeeded={succeeded}")
            per_layer[str(layer)] = {"swapped_answer": swapped_answer, "succeeded": succeeded}
```
with:
```python
            succeeded = swap_succeeded(swapped_answer, target_class)
            partially_succeeded = partial_success(swapped_answer, target_word)
            if succeeded:
                success_by_layer[layer] += 1
            if partially_succeeded:
                partial_success_by_layer[layer] += 1
            print(
                f"  layer {layer}: swapped_answer={swapped_answer!r} "
                f"succeeded={succeeded} partial={partially_succeeded}"
            )
            per_layer[str(layer)] = {
                "swapped_answer": swapped_answer,
                "succeeded": succeeded,
                "partial_succeeded": partially_succeeded,
            }
```

Add `partial_success_by_layer` alongside the existing `success_by_layer` initialization:
```python
    results: list[dict[str, object]] = []
    success_by_layer: dict[int, int] = dict.fromkeys(layers, 0)
    partial_success_by_layer: dict[int, int] = dict.fromkeys(layers, 0)
```

And extend the summary block — replace:
```python
    n_evaluated = len(results)
    print(f"\n##### summary over {n_evaluated} evaluated images #####")
    success_rate_by_layer = {
        str(layer): (success_by_layer[layer] / n_evaluated if n_evaluated else 0.0)
        for layer in layers
    }
    summary: dict[str, object] = {
        "num_images_requested": NUM_IMAGES,
        "num_images_evaluated": n_evaluated,
        "layers": layers,
        "success_rate_by_layer": success_rate_by_layer,
        "results": results,
    }
    for layer in layers:
        rate = success_rate_by_layer[str(layer)]
        print(f"  layer {layer}: {success_by_layer[layer]}/{n_evaluated} succeeded ({rate:.0%})")
```
with:
```python
    n_evaluated = len(results)
    print(f"\n##### summary over {n_evaluated} evaluated images #####")
    success_rate_by_layer = {
        str(layer): (success_by_layer[layer] / n_evaluated if n_evaluated else 0.0)
        for layer in layers
    }
    partial_success_rate_by_layer = {
        str(layer): (partial_success_by_layer[layer] / n_evaluated if n_evaluated else 0.0)
        for layer in layers
    }
    summary: dict[str, object] = {
        "num_images_requested": NUM_IMAGES,
        "num_images_evaluated": n_evaluated,
        "layers": layers,
        "success_rate_by_layer": success_rate_by_layer,
        "partial_success_rate_by_layer": partial_success_rate_by_layer,
        "results": results,
    }
    for layer in layers:
        rate = success_rate_by_layer[str(layer)]
        partial_rate = partial_success_rate_by_layer[str(layer)]
        print(
            f"  layer {layer}: {success_by_layer[layer]}/{n_evaluated} succeeded ({rate:.0%}), "
            f"{partial_success_by_layer[layer]}/{n_evaluated} partial ({partial_rate:.0%})"
        )
```

- [ ] **Step 7: Lint, type-check, structural verification**

```bash
uv run ruff format members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage2_lens_swap.py
uv run pytest members/alex_wu/tests -q
uv run python -m members.alex_wu.experiments.stage2_lens_swap
```
Expect the last command to fail only on the local `set CARDD_ROOT`/missing-torchvision wall, same as every prior stage's local check.

- [ ] **Step 8: Commit**

```bash
git add members/alex_wu/experiments/stage2_lens_swap.py members/alex_wu/tests/test_stage2_lens_swap.py
git commit -m "feat(alex-wu): stage 2b - localize the layer-32 threshold, add a partial-success metric"
```

---

### Task 2: Colab run and Outcome (manual GPU step)

- [ ] **Step 1: Run the existing Stage 2 cell**

No new cell needed — `colab_runner.ipynb`'s "## 12. Stage 2" cell already runs `python -m members.alex_wu.experiments.stage2_lens_swap`, which now uses `LOCALIZATION_LAYERS` internally. `git pull origin alex-wu` first, then rerun that cell.

- [ ] **Step 2: Collect output**

Expect the same per-image, per-layer structure as Stage 2, now over 8 consecutive layers (27–34) with both `succeeded=` and `partial=` on each line, ending with a summary block reporting both success rates per layer.

- [ ] **Step 3: Append the Outcome section**

Paste the output back for this plan doc's own Outcome section (append below "Self-review") — a table with both metrics per layer, and an honest read of exactly where the transition happens, whether it's a single-layer jump or a gradual ramp once measured at full resolution, and whether the partial metric changes the picture at layers 27–31 (all reported 0% on the strict metric last round — worth checking whether any of them show partial blending too, which the coarse Stage 2 sweep couldn't see). Do not fabricate numbers before the real run.

---

## Self-review

- **Spec coverage:** finer layer resolution — `LOCALIZATION_LAYERS` in Task 1 Step 5; softer metric — `partial_success` in Task 1 Steps 1–4, recorded and reported in Task 1 Step 6; everything else held constant — explicitly not touched in "Experimental design" point 3, and no task modifies `NUM_IMAGES`, direction computation, or image/target selection.
- **Placeholder scan:** none — every step has complete code or exact commands; Task 2's Outcome section is explicitly left for real results, not fabricated.
- **Type consistency:** `partial_success(swapped_answer: str, target_proxy_word: str) -> bool` matches its test calls (`partial_success("lamp flat", " flat")`) and its `main()` call site (`partial_success(swapped_answer, target_word)`, where `target_word = CLASS_PROXY_WORDS[target_class]` is already defined earlier in `main()`). `LOCALIZATION_LAYERS` is a plain `list[int]`, matching `layers`'s existing type (previously the return of `sweep_layers`, also `list[int]`), so no downstream type changes needed in the loop body.

---

## Outcome (2026-09-22, Colab T4 run, 8 images, layers 27–34)

Ran to completion, no OOM warnings this round. Both metrics by layer:

| Layer | Strict success | Partial success |
|---|---|---|
| 27 | 0/8 (0%) | 0/8 (0%) |
| 28 | 1/8 (12%) | 1/8 (12%) |
| 29 | 1/8 (12%) | 1/8 (12%) |
| 30 | 3/8 (38%) | 3/8 (38%) |
| 31 | 3/8 (38%) | 3/8 (38%) |
| 32 | 4/8 (50%) | 6/8 (75%) |
| 33 | 4/8 (50%) | 7/8 (88%) |
| 34 | 4/8 (50%) | 7/8 (88%) |

Per-image outcome (source→target, first layer each metric turns true, if ever):

| Image | Source → Target | First strict success | First partial (if no strict) | Notes |
|---|---|---|---|---|
| validation:17 | scratch → crack | layer 30 | — | stable from 30 onward |
| validation:24 | scratch → crack | layer 32 | — | detoured through `'dent'` at layers 29–31 before landing on crack |
| validation:25 | scratch → crack | layer 30 | — | stable from 30 onward |
| validation:35 | glass shatter → lamp broken | never | never | zero effect at every layer, 27–34 |
| validation:38 | lamp broken → tire flat | never | layer 33 (`'lamp flat'`) | degenerates to a repetition loop at layer 34 (`'lamp flat flat flat...'`) |
| validation:47 | lamp broken → tire flat | never | layer 32 (`'lamp flat'`) | detoured through unrelated classes `'dent'` (29), `'crack'` (30); also degenerates to a repetition loop at layer 34 |
| validation:54 | dent → scratch | layer 28 | — | earliest and most stable flip of all 8 |
| validation:58 | tire flat → dent | never | layer 32 (`'tire dent'`) | stable blended answer from 32 onward, never fully flips |

**Finding 1 — last round's "sharp threshold" was a resolution artifact, not a real step function.** The coarse 5-point sweep (27→32) showed 0%→50% with nothing in between; this 8-layer consecutive sweep reveals a smooth ramp (0→12→12→38→38→50%) across layers 28–32. Worth a correction to the prior Outcome's "near-binary" framing.

**Finding 2 — the strict metric plateaus at 50% from layer 32 on, but the partial metric keeps climbing to 88%.** Going deeper than layer 32 doesn't produce more full flips (32/33/34 are all exactly 4/8) — it produces more partial leakage in the images that don't fully flip. Depth alone doesn't fix the intervention for the resistant images; it just makes the target concept's influence more visible without fully overriding the source.

**Finding 3 — a new failure mode at the deepest layer: degenerate repetition.** At layer 34, two images (`validation:38`, `validation:47`) produced `'lamp flat flat flat flat...'` instead of a normal short answer — the intervention didn't just fail to flip the answer, it broke the model's normal stopping behavior. Intervening this late may be destabilizing generation more broadly, not just nudging the specific answer.

**Finding 4 — which class pairs succeed lines up with Stage 1's check-4 confound finding, not obviously with layer depth alone.** The two pairs that fully succeed (`dent→scratch`, `scratch→crack` ×3) have `dent` and `scratch` as their *source* — both were among the words Stage 1's Step-A-vs-Step-B analysis found most *disfavored* by the gradient method (`dent` most disfavored of all 9 words checked; `scratch` also disfavored). The three pairs that never fully succeed (`glass shatter→lamp broken`, `lamp broken→tire flat` ×2, `tire flat→dent`) have `lamp broken`'s and `tire flat`'s proxy words (`" broken"`, `" flat"`) as their *source* — both were among the words that same Stage 1 analysis found most *favored* (inflated gradient sensitivity regardless of content). Reading: a source word whose gradient sensitivity is already artificially inflated may be harder to fully override with this swap method, since the projection `(h · ŝ)` the swap subtracts may be capturing more than just that word's specific concept. **This is a hypothesis, not a proven result** — the sample is 8 images following one fixed source→target rotation, not a designed test of this specific claim — but it directly connects a causal-intervention result to an earlier readout-based finding, which is worth chasing deliberately rather than leaving as a coincidence.

**Not yet investigated:** whether Finding 4 holds up under a real test (deliberately varying which class is source vs. target, instead of the fixed rotation, to see if "favored" words resist being swapped away from regardless of which target they're pushed toward); whether the repetition-loop failure mode at layer 34 is specific to these two images or a broader property of intervening that late; a genuinely independent, larger image sample to check whether the 4/8 pattern generalizes beyond this specific 8-image, fixed-rotation set.
