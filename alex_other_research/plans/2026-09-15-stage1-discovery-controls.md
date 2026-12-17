# Alex Wu — Discovery Controls (Stage 1 extension) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the Stage 1 pilot's single-image signal into a real (small-scale) discovery test by adding the controls `docs/milestones.md`'s M3 design calls for — blank image, shuffled image, a second label-free paraphrase, and a random (non-damage) label — plus one control the blueprint doesn't cover that our own Stage 1 run surfaced: a per-target-token gradient-norm confound. Not the team's full M3 (that needs the corpus-scale `jlens`/`LensModel` integration and dozens of images); this checks whether Stage 1's layer-9 signal is specific to the real image and the true concept, or an artifact.

**Architecture:** Refactor Stage 1's Step A/B pipeline (currently inlined in `main()`) into a reusable `run_condition()` that takes one `(image, prompt)` pair and prints its own Step A + Step B tables, then call it once per condition: real image/original prompt (already validated in Stage 1), real image/paraphrase, blank image, shuffled image. Add gradient normalization by the target token's `lm_head` row norm alongside the raw VJP magnitude in every Step B row, so both numbers are visible for comparison.

**Tech Stack:** Same as Stage 1 — Python 3.11, `uv`, PyTorch/Transformers via `qwen`, Colab T4, pytest for pure-logic pieces.

**Spec:** `docs/milestones.md` M3 section (controls: blank image, shuffled image, prompt paraphrase, random label; exit criterion: "at least two label-free prompt paraphrases have complete discovery results"). `members/alex_wu/plans/2026-09-15-stage1-jlens-pilot.md`'s Outcome section (the unresolved cross-token gradient-norm confound this plan adds a control for).

## Experimental design

**Experimental group:** real image (`validation:13`), original label-free prompt. This is the one condition where a genuine "crack" signal should be strongest.

**Two different kinds of control — expected direction matters, and it's not the same for both:**

| Condition | Type | What it isolates | Expected result if the signal is real |
|---|---|---|---|
| Blank image (solid gray) | Destructive control | Does the signal need image content *at all*? | Signal should **collapse** — clearly lower than the experimental group |
| Shuffled image (patches permuted) | Destructive control | Does the signal need real spatial/structural content, not just generic "damage-like" pixel statistics? | Signal should **collapse** — clearly lower than the experimental group |
| Paraphrase prompt, same real image | Robustness check | Is the signal about the *image*, or an artifact of this exact sentence? | Signal should **persist** — stay close to the experimental group, not collapse |

These two directions are opposite on purpose: destructive controls are supposed to *break* the signal (if they don't, the signal wasn't about the image); the paraphrase is supposed to *not* break it (if it does, the signal was about the wording, not the concept). Treating all four conditions as "should score lower than the real run" — which the first draft of this plan implicitly did — would misread the paraphrase result.

**A second, independent axis — target-level control, checked within every condition:** does " crack" outscore the random-label words (`RANDOM_LABEL_CANDIDATES`: weather/banana/elephant — genuinely unrelated, not just a different damage type) in the *same* condition? This is the random-label control from `docs/milestones.md`. Checking it inside every condition (not just the real one) also catches a specific failure mode: if crack beats the random words even in the *blank-image* condition, that means crack has a generic token-level advantage having nothing to do with what's in the picture.

**Decision rule, fixed now, before looking at results (same spirit as the project's own pre-registration):** at layer 9, using the *normalized* Step B sensitivity (Task 1's `normalized_sensitivity`, not the raw gradient — raw numbers carry the token-scale confound this whole plan exists to route around):
1. Real+original crack sensitivity must exceed blank-image crack sensitivity by a visible margin.
2. Real+original crack sensitivity must exceed shuffled-image crack sensitivity by a visible margin.
3. Real+original crack sensitivity must **not** collapse under the paraphrase (stay within the same rough range as the original prompt).
4. In the real+original condition, crack must outscore every surviving random-label word.

All four hold → the layer-9 signal survives this round of scrutiny, worth escalating toward multi-image work. Any fail → say exactly which one, and that's a real, reportable negative finding — not a failed experiment.

**Recording:** every condition's Step A and Step B (raw + normalized) numbers get written to a structured JSON file, not left as Colab scrollback — see Task 2 Step 3a. That file is what gets checked against the decision rule above, and what a write-up or the next round would read back rather than re-running the model.

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/experiments/stage1_jlens_pilot.py` and its test file.
- Label-free protocol applies to the paraphrase too: no damage-class name in either prompt.
- The random-label words must be genuinely unrelated to vehicles/damage (not just "wrong damage type" — that's what scratch/broken/shattered already cover) — otherwise it doesn't test the thing it's meant to test.
- This is still a single-image pilot with controls, not the corpus-scale M3 discovery run — don't report it as satisfying `docs/milestones.md`'s M3 exit criteria.
- GPU-dependent code (`run_condition`, `main`) is a documented manual run; pure-logic additions get real pytest coverage, same split as Stage 0/1.
- Runtime note: 4 conditions × 4 layers × up to 7 candidate words means up to ~112 backward passes for Step B alone (vs. 16 in the last Stage 1 run) — expect this to take noticeably longer on Colab.

---

### Task 1: Image-shuffle control and normalized-sensitivity helpers (pure logic, TDD)

**Files:**
- Modify: `members/alex_wu/experiments/stage1_jlens_pilot.py`
- Modify: `members/alex_wu/tests/test_stage1_jlens_pilot.py`

**Interfaces:**
- Produces: `shuffle_image_patches(image: Image.Image, *, grid: int, seed: int) -> Image.Image`, `normalized_sensitivity(gradient_norm: float, lm_head_row_norm: float) -> float`, `_require_tensor(value: object, label: str) -> Tensor` — for Task 2's `run_condition`.

- [x] **Step 1: Write the failing tests**

Add to `test_stage1_jlens_pilot.py`:

```python
from PIL import Image

from members.alex_wu.experiments.stage1_jlens_pilot import (
    normalized_sensitivity,
    shuffle_image_patches,
)


def _four_quadrant_image() -> Image.Image:
    image = Image.new("RGB", (4, 4))
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for index, color in enumerate(colors):
        r, c = divmod(index, 2)
        for y in range(r * 2, r * 2 + 2):
            for x in range(c * 2, c * 2 + 2):
                image.putpixel((x, y), color)
    return image


def test_shuffle_image_patches_preserves_size_and_content() -> None:
    image = _four_quadrant_image()
    shuffled = shuffle_image_patches(image, grid=2, seed=1)
    assert shuffled.size == image.size
    assert sorted(image.get_flattened_data()) == sorted(shuffled.get_flattened_data())


def test_shuffle_image_patches_actually_moves_tiles() -> None:
    image = _four_quadrant_image()
    shuffled_a = shuffle_image_patches(image, grid=2, seed=1)
    shuffled_b = shuffle_image_patches(image, grid=2, seed=2)
    assert list(shuffled_a.get_flattened_data()) != list(shuffled_b.get_flattened_data())


def test_shuffle_image_patches_rejects_small_grid() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        shuffle_image_patches(_four_quadrant_image(), grid=1, seed=0)


def test_shuffle_image_patches_rejects_grid_larger_than_image() -> None:
    with pytest.raises(ValueError, match="at least grid"):
        shuffle_image_patches(_four_quadrant_image(), grid=8, seed=0)


def test_normalized_sensitivity_divides_by_row_norm() -> None:
    assert normalized_sensitivity(6.0, 3.0) == 2.0


def test_normalized_sensitivity_rejects_non_positive_row_norm() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        normalized_sensitivity(1.0, 0.0)
```

`import pytest` already exists at the top of the test file from earlier tasks.

- [x] **Step 2: Run to verify it fails**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: FAIL/ERROR — `shuffle_image_patches`/`normalized_sensitivity` not defined.

- [x] **Step 3: Write the implementation**

Add to `stage1_jlens_pilot.py` (near the other pure-logic helpers, before `main()`):

```python
import random  # add to top-level imports


def shuffle_image_patches(image: Image.Image, *, grid: int, seed: int) -> Image.Image:
    """Cut the image into a grid x grid tile layout and randomly permute the tiles.

    Destroys spatial structure while preserving the same pixel content -- the
    shuffled-image control docs/milestones.md's M3 section calls for.
    """
    if grid < 2:
        raise ValueError("grid must be at least 2")
    width, height = image.size
    if width < grid or height < grid:
        raise ValueError("image must be at least grid x grid pixels")
    col_edges = [round(c * width / grid) for c in range(grid + 1)]
    row_edges = [round(r * height / grid) for r in range(grid + 1)]
    tiles = [
        image.crop((col_edges[c], row_edges[r], col_edges[c + 1], row_edges[r + 1]))
        for r in range(grid)
        for c in range(grid)
    ]
    rng = random.Random(seed)
    order = list(range(len(tiles)))
    rng.shuffle(order)
    shuffled = Image.new(image.mode, (width, height))
    for index, position in enumerate(order):
        r, c = divmod(index, grid)
        shuffled.paste(tiles[position], (col_edges[c], row_edges[r]))
    return shuffled


def normalized_sensitivity(gradient_norm: float, lm_head_row_norm: float) -> float:
    """Divide out the target token's own lm_head row scale.

    Raw VJP-gradient magnitudes aren't directly comparable across different
    target tokens -- a token's own unembedding row norm affects gradient size
    independent of image content (the confound Stage 1's Outcome section
    flagged and left unresolved). Dividing by that row's norm gives a
    per-token-scale-free sensitivity, safe to compare across tokens.
    """
    if lm_head_row_norm <= 0:
        raise ValueError("lm_head_row_norm must be positive")
    return gradient_norm / lm_head_row_norm


def _require_tensor(value: object, label: str) -> Tensor:
    """Narrow a dynamically-fetched attribute to a Tensor, mirroring _require_module."""
    if not isinstance(value, Tensor):
        raise TypeError(f"{label} must be a tensor")
    return value
```

- [x] **Step 4: Run to verify it passes**

```bash
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: PASS — 16 passed (10 existing + 6 new).

- [x] **Step 5: Lint, type-check, commit**

```bash
uv run ruff format members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_jlens_pilot.py
git add members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
git commit -m "feat(alex-wu): discovery controls - shuffle + normalized sensitivity helpers"
```

---

### Task 2: Refactor into `run_condition()` and wire up the four conditions (manual GPU run)

**Context:** This replaces Stage 1's single-condition body of `main()` with a loop over four conditions, reusing the exact same Step A/B logic per condition instead of duplicating it.

- [x] **Step 1: Add the paraphrase prompt and random-label candidates**

Add near `DAMAGE_WORD_CANDIDATES`:

```python
# Second label-free paraphrase (docs/milestones.md M3 exit criterion: at least
# two paraphrases with complete discovery results). Still names no damage class.
LABEL_FREE_PROMPT_PARAPHRASE = "What's wrong with this car, if anything at all?"

# Genuinely unrelated to vehicles/damage -- not just a wrong damage type
# (scratch/broken/shattered already cover that). Random-label control from
# docs/milestones.md's M3 section. At least one is expected to survive the
# single-token filter; extras are cheap insurance.
RANDOM_LABEL_CANDIDATES = (" weather", " banana", " elephant")
```

- [x] **Step 2: Add the `PilotCondition` dataclass and `run_condition()`**

```python
from dataclasses import dataclass  # add to top-level imports


@dataclass(frozen=True)
class PilotCondition:
    name: str
    image: Image.Image
    prompt: str


def run_condition(
    condition: PilotCondition,
    *,
    model: nn.Module,
    processor: object,
    architecture: QwenArchitecture,
    lm_head: nn.Module,
    lm_head_weight: Tensor,
    layers: Sequence[int],
    candidates: dict[str, int],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, object]:
    """Run Step A + Step B for one (image, prompt) condition; print and return a record."""
    print(f"=== condition: {condition.name} ===")
    prepared = prepare_qwen_input(processor, model.config, condition.prompt, image=condition.image)
    final_position = int(prepared.positions.final_user[0].item())

    specs = [ResidualHookSpec(name=f"layer_{layer}", layer=layer) for layer in layers]
    with scoped_decoder_residual_hooks(architecture.decoder_blocks, specs) as trace:
        model(**prepared.on(device), use_cache=False, return_dict=True)

    step_a: dict[str, dict[str, float]] = {}
    for layer in layers:
        hidden = trace.activations[f"layer_{layer}"][0, final_position].to(device, dtype=dtype)
        logits = readout_logits(hidden, architecture.final_norm, lm_head).float()
        scores = {word: float(logits[token_id]) for word, token_id in candidates.items()}
        step_a[str(layer)] = scores
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        print(f"  Step A layer {layer}: {ranked}")

    print("  --- Step B (raw, normalized) ---")
    step_b: dict[str, dict[str, dict[str, float]]] = {}
    with torch.enable_grad():
        for layer in layers:
            row: dict[str, dict[str, float]] = {}
            for word, token_id in candidates.items():
                sensitivity = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=token_id,
                    final_position=final_position,
                    device=device,
                )
                raw = float(sensitivity.norm())
                row_norm = float(lm_head_weight[token_id].norm())
                row[word] = {"raw": raw, "normalized": normalized_sensitivity(raw, row_norm)}
            step_b[str(layer)] = row
            print(f"  layer {layer}: {row}")

    return {
        "condition": condition.name,
        "prompt": condition.prompt,
        "step_a": step_a,
        "step_b": step_b,
    }
```

- [x] **Step 3: Rewrite `main()` to build the four conditions, loop, and record results**

Replace the body of `main()` from the `prepared = prepare_qwen_input(...)` line onward with:

```python
def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the Stage 1 pilot")

    split = load_cardd_split(config.paths.cardd_root, "validation")
    image = pick_sample_image(split)
    real_image = Image.open(Path(config.paths.cardd_root) / image.relative_path).convert("RGB")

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
    print(f"image={image.identity} labels={image.labels}")
    print(f"single-token candidates: {candidates}")

    layers = sweep_layers(architecture.num_layers)
    blank_image = Image.new("RGB", real_image.size, color=(128, 128, 128))
    shuffled_image = shuffle_image_patches(real_image, grid=8, seed=0)

    conditions = (
        PilotCondition("real image, original prompt", real_image, LABEL_FREE_PROMPT),
        PilotCondition("real image, paraphrase prompt", real_image, LABEL_FREE_PROMPT_PARAPHRASE),
        PilotCondition("blank image, original prompt", blank_image, LABEL_FREE_PROMPT),
        PilotCondition("shuffled image, original prompt", shuffled_image, LABEL_FREE_PROMPT),
    )

    records = [
        run_condition(
            condition,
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
        for condition in conditions
    ]

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / f"discovery-controls-{image.identity.replace(':', '-')}.json"
    with output_path.open("w") as file:
        json.dump(
            {"image": image.identity, "labels": list(image.labels), "conditions": records},
            file,
            indent=2,
            sort_keys=True,
        )
    print(f"wrote results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Add `import json` to the top-level imports. This fully replaces the old single-condition `main()` — delete the old body (the old `prepared = ...` through the old Step B loop) once this is in place; there should be exactly one `def main()` left.

- [x] **Step 3a: Keep the results file local (not committed)**

The JSON file lands under `members/alex_wu/experiments/results/` — a new path, not yet covered by the personal exclude guard set up in Stage 0. Add it before running anything that could stage it:

```bash
cd ~/Desktop/vlm-jspace-car-damage
grep -q "members/alex_wu/experiments/results/" .git/info/exclude || \
  echo "members/alex_wu/experiments/results/" >> .git/info/exclude
```

Per-image run results are working data for the decision rule above, not a reviewed aggregate — same reasoning as why `runs/` and other experiment output stays out of git repo-wide (see `.gitignore`). If a result later earns a place in a real write-up, copy the specific numbers in by hand rather than committing the raw file.

- [x] **Step 4: Lint, type-check**

```bash
uv run ruff format members/alex_wu/experiments/stage1_jlens_pilot.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_jlens_pilot.py
uv run pytest members/alex_wu/tests -q
uv run python -m members.alex_wu.experiments.stage1_jlens_pilot
```
Expect the last command to fail only on `set CARDD_ROOT` (no `CARDD_ROOT` on this machine) — same as every prior local check — confirming the import and module structure are sound before it goes to Colab.

- [x] **Step 5: Add a notebook cell and run on Colab (manual GPU step)**

The existing Cell 8 in `colab_runner.ipynb` (`!uv run python -m members.alex_wu.experiments.stage1_jlens_pilot`) runs this unchanged — no new cell needed, same as Stage 1's Task 4. Pull and rerun it.

Expected: four `=== condition: ... ===` blocks, each with its own Step A and Step B (raw, normalized) tables, plus a final `wrote results to ...json` line. Download that JSON (Colab's file browser, left sidebar) and check it against the four-point decision rule in "Experimental design" above — don't eyeball the printed tables alone, since the decision rule is specifically about the *normalized* layer-9 numbers.

- [x] **Step 6: Commit**

```bash
git add members/alex_wu/experiments/stage1_jlens_pilot.py
git commit -m "feat(alex-wu): discovery controls - blank/shuffled image, paraphrase, random label"
```

---

## Self-review

- **Spec coverage:** blank image, shuffled image, prompt paraphrase, random label — one condition/addition each in Task 2; normalized sensitivity — Task 1, addresses the specific gap Stage 1's Outcome section named (not covered by any of the four M3 controls, since it's a per-target-token property, not a per-input one); experimental-group/control distinction, expected direction per condition, and the pre-specified decision rule — "Experimental design" section; recording — Task 2 Step 3/3a (structured JSON per run, kept local like every other experiment output).
- **Placeholder scan:** none — every step has complete code or exact commands.
- **Type consistency:** `run_condition`'s keyword-only signature matches exactly what `main()` calls it with; `shuffle_image_patches(image: Image.Image, *, grid: int, seed: int) -> Image.Image` and `normalized_sensitivity(gradient_norm: float, lm_head_row_norm: float) -> float` match test and implementation.

---

## Outcome (2026-09-15, closed out)

Ran on Colab (T4) against the same image, `validation:13`. Checked the pre-specified decision rule against layer 9's **normalized** Step B sensitivity for crack, computed before writing any interpretation:

| # | Check | crack value(s) | Result |
|---|---|---|---|
| 1 | real (1.201) > blank (0.607) | 1.98× | **PASS** |
| 2 | real (1.201) > shuffled (0.786) | 1.53× | **PASS** |
| 3 | real (1.201) ≈ paraphrase (0.706), should not collapse | −41% | **FAIL** — collapsed |
| 4 | real crack (1.201) beats every random label | loses to `" weather"` (1.399); beats `" banana"` (0.808), `" elephant"` (0.473) | **FAIL** |

**2 of 4 hold. Per the rule fixed in advance, the layer-9 signal does not survive this round of scrutiny.**

Read honestly: the signal cleared the bar for "depends on the image" (destructive controls both passed with a clear margin) but failed the two checks that would show it's about the *concept* rather than an artifact — it's largely tied to this exact prompt's wording (a different label-free phrasing collapses it by the same magnitude the destructive controls did), and even after Task 1's per-token normalization, a semantically unrelated word (`" weather"`) still outscores the true label. The normalization fix from Stage 1's Outcome section was necessary but evidently not sufficient — something about `" weather"`'s sensitivity at this layer isn't explained by its `lm_head` row scale alone.

**Checked directly, not just asserted:** at layer 9, real+original condition, normalization does not close the gap — it stays roughly the same size, on the wrong side, whether raw or normalized:

| Comparison | Raw gap | Normalized gap | Ranking changed? |
|---|---|---|---|
| crack vs `" weather"` | weather +12.4% | weather +16.5% | No — still loses |
| crack vs `" broken"` | broken +6.0% | broken +10.8% | No — still loses |

The gap widens slightly after normalization in both cases, not narrows. This means the per-token `lm_head` row-scale confound the normalization was built to fix is not the (or not the only) explanation for why crack loses to these two words — whatever drives their advantage survives dividing out that scale factor. Left open, same as before; not chased on this run.

**This is exactly the outcome the control step exists to catch**, and catching it here — before any causal intervention was attempted on this direction — is the point, not a setback. Escalating straight to Step C (steering along the layer-9 gradient), as first proposed before this plan, would have produced a misleading "successful" causal result on what turns out to be a mostly prompt-specific, not-clearly-concept-specific direction.

**Not chased further on this image/layer combination.** Candidate next moves, not decided yet: try a second real image with the same true label to see if *any* layer-9-like signal replicates elsewhere; investigate why `" weather"` in particular resists the normalization; or treat this as sufficient evidence that a single-image pilot has reached its useful limit and multi-image work is the necessary next scale, not a nice-to-have.

### Update — replicated on a second image (`validation:34`)

Extended `main()` to run the same four-condition pipeline on a second crack-labeled image (`pick_labeled_image(split, "crack", index=1)`, labels `dent, scratch, crack, lamp broken`) rather than digging further into `validation:13` alone. Same decision rule, same layer:

| # | Check | `validation:13` | `validation:34` |
|---|---|---|---|
| 1 | real > blank | PASS (1.98×) | PASS (2.02×) |
| 2 | real > shuffled | PASS (1.53×) | PASS (1.46×) |
| 3 | real ≈ paraphrase | FAIL (−41.2%) | FAIL (−41.5%) |
| 4 | real beats all random labels | FAIL (loses to `" weather"`) | FAIL (loses to `" weather"` again) |

**Replicated almost exactly** — including the paraphrase drop landing within 0.3 percentage points of the first image, and `" weather"` beating crack both times. This is a stronger, more specific finding than either single run alone: a random per-image artifact would not be expected to fail the same two checks by the same margin on an unrelated image. The consistency points at the *prompt* and/or something structural about `" weather"`'s sensitivity at this layer, not noise specific to `validation:13`.

**Closing read:** the layer-9 signal is reproducible, but what it reproduces is "sensitive to this exact prompt's wording and to `" weather"` for reasons normalization doesn't explain" — not "reads the crack concept." A real discovery claim would need the signal to survive controls, which it consistently doesn't. Stopping the discovery-controls line here; the two candidate follow-ups (why `" weather"` resists normalization; whether the paraphrase-sensitivity is prompt-specific or general) are open questions for a future round, not committed to next.

### Update — a companion breadth-first scan, then dent as the next candidate

Built a second, separate script (`stage1_class_scan.py`) to answer a different question before digging further into crack: is there a *better* candidate class than crack, one whose signal might actually survive controls? It runs cheap Step A only (no gradients) across all 6 official CarDD classes, one representative image each, over a finer 9-point layer sweep, and reports `first_emergence_layer` — the earliest layer each class's single-token proxy word reaches rank 1 (or top 3) among all six proxies.

Result: `dent` emerged earliest and cleanest of all six — top-1 at layer 3, the very first sampled point (10% depth), versus crack's layer 7 in the same sweep. `tire flat` (proxy `" flat"`) never reached top-3 in any of the 9 layers despite being a true label of its representative image — a concrete case of the single-token-proxy limitation the plan's Global Constraints already named (`" flat"` alone, without `"tire"`, is too generic a word to carry the concept). Also surfaced a code issue worth naming: crack, glass shatter, and tire flat all happened to pick the same representative image (`validation:13`, which carries all three labels), so those three "per-class" results were reading one forward pass three ways, not three independent samples.

`TARGET_CLASS` in `stage1_jlens_pilot.py` was switched from `"crack"` to `"dent"` (a one-constant change) and the layer sweep widened to include layer 3, then run through the full four-condition pipeline on two dent-labeled images (`validation:16`, `validation:34`), same decision rule, same normalized Step B metric:

| # | Check | `validation:16` | `validation:34` |
|---|---|---|---|
| 1 | real > blank | PASS (1.09×) | PASS (1.05×) |
| 2 | real > shuffled | PASS (1.28×) | PASS (1.18×) |
| 3 | real ≈ paraphrase | FAIL (−40.8%) | **PASS** (+24.3%, no collapse at all) |
| 4 | real beats all random labels | FAIL (loses to `" weather"` **and** `" banana"`) | FAIL (loses to `" weather"` **and** `" banana"`) |

**Dent does worse than crack, not better — the opposite of what the cheap scan predicted.** The margins on checks 1–2 are much thinner than crack's (1.05–1.28× vs. crack's 1.46–2.02×, i.e. barely clearing the bar), check 4 fails harder (loses to two random words, not one), and check 3 gives genuinely inconsistent answers across the two images (collapses on one, actually strengthens on the other) rather than crack's near-identical failure on both.

**This is the plan's own methodological point, now demonstrated rather than argued:** the cheap, uncorrected Step A scan that ranked dent as the cleanest candidate was not predictive of which candidate would hold up under the real control battery — if anything it pointed the wrong way. A breadth-first scan can suggest where to look next, but cannot substitute for running the full four-condition check; this result is direct evidence for that, not just the plan's stated assumption.

**Stopping here for both candidates.** Neither crack nor dent survives the decision rule. Not pursuing a third class on the same ad hoc basis — the next-worthwhile move, if this line continues, is either (a) treating the class-scan's ranking as actively unreliable and picking the next candidate some other way, or (b) accepting that single-image/few-image discovery-controls checks are not going to find a clean signal with this method, and that the real answer needs the corpus-scale M2/M3 pipeline, not more one-off pilots.
