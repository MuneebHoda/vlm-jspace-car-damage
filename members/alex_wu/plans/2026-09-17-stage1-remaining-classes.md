# Alex Wu — Stage 1 Discovery Controls: Remaining Four Classes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the same rigorous four-condition discovery-controls decision rule already applied to crack and dent (both failed) against the four remaining CarDD classes — scratch, glass shatter, lamp broken, tire flat — so the breadth-first class scan's candidate list gets a complete 6/6 verdict instead of 2/6, while fixing the image-reuse bug the class scan already hit once and replacing hand-computed decision-rule arithmetic with a tested pure-logic function.

**Architecture:** Generalize `stage1_jlens_pilot.py`'s `main()` to loop over all four remaining classes (instead of one `TARGET_CLASS`) after a single model load, using a new `pick_distinct_labeled_images()` helper that excludes every image identity already used by crack, dent, or an earlier class in the same run. Reuse `run_condition()`/`run_image()` unchanged except `run_image()` now returns its result dict (not just writes it) so a new `evaluate_decision_rule()` can score it immediately without a Colab round-trip. `evaluate_decision_rule()` is a pure function over the same JSON shape `run_image()` already writes — mechanically reproduces the by-hand PASS/FAIL table from the crack/dent runs, with thresholds fixed from those runs' own numbers (see Task 2), not invented fresh.

**Tech Stack:** Python 3.11, `uv`, PyTorch/Transformers via the `qwen` dependency group, Colab T4, pytest for pure-logic pieces — same as every prior Alex-Wu stage.

**Spec:** `docs/milestones.md` M3 section (controls: blank image, shuffled image, prompt paraphrase, random label). `members/alex_wu/plans/2026-09-15-stage1-discovery-controls.md` — the established methodology, decision rule, and full crack/dent Outcome history this plan extends without redesigning.

## Experimental design

**Unchanged from the reference plan:** four conditions per image (real+original, real+paraphrase, blank, shuffled), random-label check within every condition, decision rule checked at a **fixed layer** (never re-picked per candidate — avoids cherry-picking), normalized Step B sensitivity only.

**What's new in this round:**

1. **Four classes, not one.** `REMAINING_CLASSES = ("scratch", "glass shatter", "lamp broken", "tire flat")` — crack and dent are done. Same 2-images-per-class replication pattern as before.

2. **Cross-run image exclusion.** The class scan's first run picked the same image (`validation:13`) for three different "per-class" results because nothing tracked which images were already spoken for. This plan fixes that at the source: `ALREADY_USED_IMAGES = frozenset({"validation:13", "validation:34", "validation:16"})` (crack used 13 and 34; dent used 16 and 34) seeds an exclusion set that grows as each class in this run claims its two images, so all 8 new image-runs read genuinely unexamined forward passes — never a repeat of each other or of crack/dent.

3. **A pre-specified, numeric decision rule instead of eyeballed ratios.** The reference plan's rule used qualitative language ("a visible margin", "should not collapse") checked by hand from printed numbers. This round fixes exact thresholds, chosen so they reproduce every crack/dent verdict already on record (not tuned to make this round pass or fail):
   - **Destructive controls (checks 1–2):** real condition's normalized sensitivity must be at least **5% above** the control (`DESTRUCTIVE_CONTROL_MARGIN = 1.05`) — the smallest margin already accepted as a pass (dent's validation:16 check 1 was 1.05×).
   - **Paraphrase robustness (check 3):** "survives" means the paraphrase condition retains at least **80%** of the real condition's value (`PARAPHRASE_COLLAPSE_THRESHOLD = 0.80`). This cleanly separates the two outcomes already on record: dent's validation:34 paraphrase *rose* 24.3% (ratio 1.243, clearly a pass) vs. crack's paraphrase on both images *dropped* ~41% (ratio ~0.59, clearly a fail). 0.80 sits between them without being tuned to either.
   - **Random-label check (check 4):** unchanged — real condition's target word must strictly beat every random-label word's value in the same condition; a tie counts as losing.
   - Task 2 includes a regression test that feeds crack's actual recorded validation:13 numbers through `evaluate_decision_rule()` and asserts it reproduces the exact 2-of-4 PASS/FAIL verdict already written down by hand — proof the formula matches prior judgment, not a new standard.

4. **Known limitation flagged in advance, not discovered mid-run:** the class scan already found tire flat's proxy word (`" flat"`) never reached top-3 rank in Step A across any sampled layer — too generic a word without "tire" attached (the single-token constraint's acknowledged failure mode). Expect tire flat's numbers to be weak or noisy for this reason; that is not a new bug if it happens.

5. **Runtime:** 4 classes × 2 images × 4 conditions × 5 layers × 9 candidate words = up to ~1440 backward passes this round (vs. ~720 for crack+dent combined) — expect a noticeably longer single Colab session. If it risks a Colab timeout mid-run, `REMAINING_CLASSES` can be temporarily narrowed to 2 classes and the other 2 run separately; not needed unless the first attempt actually times out.

## Global Constraints

- Never modify shared files: `src/vlm_jspace/**`, `pyproject.toml`, `docs/**`, `tests/**`. All changes live in `members/alex_wu/**`.
- Label-free protocol: neither prompt names a damage class.
- GPU-dependent code (`run_image`, `main`) is a documented manual Colab run; pure-logic additions get real pytest coverage in `members/alex_wu/tests/`, following the same TDD step pattern as every prior Alex-Wu task (failing test → verify fails → implement → verify passes → lint/typecheck/commit).
- Full verification loop before every commit: `uv run ruff format`, `uv run ruff check members/alex_wu/`, `uv run mypy src <changed file>` (mypy needs `src` alongside the target — `vlm_jspace` has no `py.typed` marker), `uv run pytest members/alex_wu/tests -q` plus the shared `tests/`, `uv run python scripts/check_tracked_files.py`.
- Git commit messages on this branch must **never** include a "Co-Authored-By: Claude" trailer — a hard standing constraint (the branch history was rewritten once already to strip this).
- Results JSON lands in `members/alex_wu/experiments/results/`, already git-excluded via `.git/info/exclude`.

---

### Task 1: `pick_distinct_labeled_images()` — cross-run image exclusion (pure logic, TDD)

**Files:**
- Modify: `members/alex_wu/experiments/stage1_jlens_pilot.py`
- Modify: `members/alex_wu/tests/test_stage1_jlens_pilot.py`

**Interfaces:**
- Produces: `pick_distinct_labeled_images(split: CardDSplit, label: str, *, count: int, exclude: frozenset[str]) -> list[CardDImage]` — for Task 3's `main()`.

- [ ] **Step 1: Write the failing tests**

Add near the top of `test_stage1_jlens_pilot.py` (new imports plus new fixtures and tests — the file currently has no CarDD fixtures, unlike `test_stage0_cardd_baseline.py`, so these are new):

```python
from pathlib import Path

from vlm_jspace.data.cardd import CardDImage, CardDSplit

from members.alex_wu.experiments.stage1_jlens_pilot import (
    pick_distinct_labeled_images,
    # ... existing imports stay
)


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


def test_pick_distinct_labeled_images_returns_requested_count() -> None:
    split = _split(
        (
            _image(1, labels=("scratch",)),
            _image(2, labels=("scratch",)),
            _image(3, labels=("scratch",)),
        )
    )
    picked = pick_distinct_labeled_images(split, "scratch", count=2, exclude=frozenset())
    assert [image.image_id for image in picked] == [1, 2]


def test_pick_distinct_labeled_images_skips_excluded_identities() -> None:
    split = _split(
        (
            _image(1, labels=("scratch",)),
            _image(2, labels=("scratch",)),
            _image(3, labels=("scratch",)),
        )
    )
    picked = pick_distinct_labeled_images(
        split, "scratch", count=2, exclude=frozenset({"validation:1"})
    )
    assert [image.image_id for image in picked] == [2, 3]


def test_pick_distinct_labeled_images_skips_ineligible() -> None:
    split = _split(
        (
            _image(1, labels=("scratch",), eligible=False),
            _image(2, labels=("scratch",)),
        )
    )
    picked = pick_distinct_labeled_images(split, "scratch", count=1, exclude=frozenset())
    assert [image.image_id for image in picked] == [2]


def test_pick_distinct_labeled_images_raises_when_not_enough_left() -> None:
    split = _split((_image(1, labels=("scratch",)), _image(2, labels=("scratch",))))
    with pytest.raises(ValueError, match="only 1 eligible unused images"):
        pick_distinct_labeled_images(split, "scratch", count=2, exclude=frozenset({"validation:1"}))
```

- [ ] **Step 2: Run to verify it fails**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: FAIL/ERROR — `pick_distinct_labeled_images` not defined.

- [ ] **Step 3: Write the implementation**

Add to `stage1_jlens_pilot.py`, near `pick_labeled_image`'s import (keep it — `pick_labeled_image` itself is not called by this file anymore after Task 3, but the new function lives beside the other pure-logic helpers, before `main()`). Also add `CardDSplit` to the existing `from vlm_jspace.data.cardd import CardDImage, load_cardd_split` import line, making it `from vlm_jspace.data.cardd import CardDImage, CardDSplit, load_cardd_split`.

```python
def pick_distinct_labeled_images(
    split: CardDSplit, label: str, *, count: int, exclude: frozenset[str]
) -> list[CardDImage]:
    """Return the first `count` eligible images with `label`, skipping any whose
    identity is in `exclude`.

    Extends stage0_cardd_baseline.pick_labeled_image with cross-run exclusion,
    so two different classes never end up reading the same forward pass as if
    it were an independent sample -- the bug stage1_class_scan.py's first run
    hit when crack, glass shatter, and tire flat all picked validation:13.
    """
    matching = [
        image
        for image in split.images
        if image.eligible and label in image.labels and image.identity not in exclude
    ]
    if len(matching) < count:
        raise ValueError(
            f"only {len(matching)} eligible unused images with label {label!r}, need {count}"
        )
    return matching[:count]
```

- [ ] **Step 4: Run to verify it passes**

```bash
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: PASS — 4 new tests pass alongside the existing 16.

- [ ] **Step 5: Lint, type-check, commit**

```bash
uv run ruff format members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_jlens_pilot.py
git add members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
git commit -m "feat(alex-wu): remaining classes - cross-run image exclusion helper"
```

---

### Task 2: `evaluate_decision_rule()` — automated 4-point checklist (pure logic, TDD)

**Files:**
- Modify: `members/alex_wu/experiments/stage1_jlens_pilot.py`
- Modify: `members/alex_wu/tests/test_stage1_jlens_pilot.py`

**Interfaces:**
- Consumes: the JSON-shaped dict `run_image()` already builds: `{"image": str, "labels": [...], "conditions": [{"condition": str, "prompt": str, "step_a": {...}, "step_b": {"<layer>": {"<word>": {"raw": float, "normalized": float}}}}]}`.
- Produces: `CONDITION_REAL_ORIGINAL`, `CONDITION_REAL_PARAPHRASE`, `CONDITION_BLANK`, `CONDITION_SHUFFLED` (str constants), `DECISION_RULE_LAYER: int`, `DESTRUCTIVE_CONTROL_MARGIN: float`, `PARAPHRASE_COLLAPSE_THRESHOLD: float`, `DecisionRuleResult` (frozen dataclass), `evaluate_decision_rule(results: dict[str, object], target_word: str, *, layer: int) -> DecisionRuleResult` — for Task 3's `main()`.

**Context:** `run_condition()`'s four call sites in `run_image()` currently build `PilotCondition` with inline string literals (`"real image, original prompt"`, etc.). This task pulls those into named constants both `run_image()` and `evaluate_decision_rule()` read, so the two can never silently drift apart (a string typo in one place currently would fail silently — `evaluate_decision_rule()` would raise `KeyError`, but only at call time, not at review time).

- [ ] **Step 1: Write the failing tests**

Add to `test_stage1_jlens_pilot.py`:

```python
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CONDITION_BLANK,
    CONDITION_REAL_ORIGINAL,
    CONDITION_REAL_PARAPHRASE,
    CONDITION_SHUFFLED,
    evaluate_decision_rule,
    # ... existing imports stay
)


def _condition(name: str, layer: int, normalized_values: dict[str, float]) -> dict[str, object]:
    return {
        "condition": name,
        "prompt": "irrelevant for this test",
        "step_a": {},
        "step_b": {
            str(layer): {
                word: {"raw": value, "normalized": value}
                for word, value in normalized_values.items()
            }
        },
    }


def test_evaluate_decision_rule_matches_recorded_crack_validation_13() -> None:
    """Regression check: reproduces the by-hand result already recorded in
    plans/2026-09-15-stage1-discovery-controls.md's Outcome section for
    crack on validation:13 (2 of 4 checks passed)."""
    results = {
        "conditions": [
            _condition(
                CONDITION_REAL_ORIGINAL,
                9,
                {" crack": 1.201, " weather": 1.399, " banana": 0.808, " elephant": 0.473},
            ),
            _condition(CONDITION_REAL_PARAPHRASE, 9, {" crack": 0.706}),
            _condition(CONDITION_BLANK, 9, {" crack": 0.607}),
            _condition(CONDITION_SHUFFLED, 9, {" crack": 0.786}),
        ]
    }
    outcome = evaluate_decision_rule(results, " crack", layer=9)
    assert outcome.check_1_beats_blank is True
    assert outcome.check_2_beats_shuffled is True
    assert outcome.check_3_survives_paraphrase is False
    assert outcome.check_4_beats_random_labels is False
    assert outcome.passed_count == 2
    assert outcome.losing_random_labels == (" weather",)


def test_evaluate_decision_rule_matches_recorded_dent_validation_34_paraphrase_survives() -> None:
    """dent on validation:34 is the one case where the paraphrase condition rose
    (+24.3%) instead of collapsing -- confirms check_3 reads a rise as a pass."""
    results = {
        "conditions": [
            _condition(CONDITION_REAL_ORIGINAL, 9, {" dent": 1.0}),
            _condition(CONDITION_REAL_PARAPHRASE, 9, {" dent": 1.243}),
            _condition(CONDITION_BLANK, 9, {" dent": 0.9}),
            _condition(CONDITION_SHUFFLED, 9, {" dent": 0.9}),
        ]
    }
    outcome = evaluate_decision_rule(results, " dent", layer=9)
    assert outcome.check_3_survives_paraphrase is True


def test_evaluate_decision_rule_boundary_margin_exactly_at_threshold_passes() -> None:
    results = {
        "conditions": [
            _condition(CONDITION_REAL_ORIGINAL, 9, {" dent": 1.05}),
            _condition(CONDITION_REAL_PARAPHRASE, 9, {" dent": 1.05}),
            _condition(CONDITION_BLANK, 9, {" dent": 1.0}),
            _condition(CONDITION_SHUFFLED, 9, {" dent": 1.0}),
        ]
    }
    outcome = evaluate_decision_rule(results, " dent", layer=9)
    assert outcome.check_1_beats_blank is True
    assert outcome.check_2_beats_shuffled is True


def test_evaluate_decision_rule_random_label_tie_counts_as_losing() -> None:
    results = {
        "conditions": [
            _condition(CONDITION_REAL_ORIGINAL, 9, {" dent": 1.0, " weather": 1.0}),
            _condition(CONDITION_REAL_PARAPHRASE, 9, {" dent": 1.0}),
            _condition(CONDITION_BLANK, 9, {" dent": 0.5}),
            _condition(CONDITION_SHUFFLED, 9, {" dent": 0.5}),
        ]
    }
    outcome = evaluate_decision_rule(results, " dent", layer=9)
    assert outcome.check_4_beats_random_labels is False
    assert outcome.losing_random_labels == (" weather",)
```

- [ ] **Step 2: Run to verify it fails**

```bash
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: FAIL/ERROR — `CONDITION_*` names and `evaluate_decision_rule` not defined.

- [ ] **Step 3: Write the implementation**

Add near `DAMAGE_WORD_CANDIDATES`/`RANDOM_LABEL_CANDIDATES` (condition name constants):

```python
CONDITION_REAL_ORIGINAL = "real image, original prompt"
CONDITION_REAL_PARAPHRASE = "real image, paraphrase prompt"
CONDITION_BLANK = "blank image, original prompt"
CONDITION_SHUFFLED = "shuffled image, original prompt"

# Fixed across every candidate class for comparability -- not re-picked per
# class's own best layer, which would be cherry-picking. 25% depth on the
# 36-layer 3B model; matches the layer crack and dent were both checked at
# (plans/2026-09-15-stage1-discovery-controls.md).
DECISION_RULE_LAYER = 9

# A destructive control (blank/shuffled) counts as "clearly beaten" if the
# real condition's normalized sensitivity is at least 5% above it -- the
# smallest margin already accepted as a pass (dent's validation:16 check 1
# was 1.05x). Below this is noise, not a visible margin.
DESTRUCTIVE_CONTROL_MARGIN = 1.05

# The paraphrase condition counts as "not collapsed" if it retains at least
# 80% of the real condition's normalized sensitivity -- chosen to sit cleanly
# between the two outcomes already on record: dent's validation:34 paraphrase
# rose 24.3% (ratio 1.243, clearly a pass) and crack's paraphrase on both
# images dropped ~41% (ratio ~0.59, clearly a fail). 0.80 separates both
# without being tuned to either.
PARAPHRASE_COLLAPSE_THRESHOLD = 0.80
```

Add the dataclass and function (near `run_condition`):

```python
@dataclass(frozen=True)
class DecisionRuleResult:
    real_value: float
    blank_value: float
    shuffled_value: float
    paraphrase_value: float
    random_label_values: dict[str, float]
    check_1_beats_blank: bool
    check_2_beats_shuffled: bool
    check_3_survives_paraphrase: bool
    check_4_beats_random_labels: bool

    @property
    def losing_random_labels(self) -> tuple[str, ...]:
        return tuple(
            word for word, value in self.random_label_values.items() if value >= self.real_value
        )

    @property
    def passed_count(self) -> int:
        return sum(
            [
                self.check_1_beats_blank,
                self.check_2_beats_shuffled,
                self.check_3_survives_paraphrase,
                self.check_4_beats_random_labels,
            ]
        )


def evaluate_decision_rule(
    results: dict[str, object], target_word: str, *, layer: int
) -> DecisionRuleResult:
    """Mechanically compute the 4-point discovery-controls decision rule
    (plans/2026-09-15-stage1-discovery-controls.md's "Experimental design"
    section) for one run_image() result, replacing hand-computed ratios.
    """
    conditions = cast(list[dict[str, object]], results["conditions"])
    by_name = {cast(str, record["condition"]): record for record in conditions}

    def normalized(condition_name: str, word: str) -> float:
        condition = by_name[condition_name]
        step_b = cast(dict[str, dict[str, dict[str, float]]], condition["step_b"])
        return step_b[str(layer)][word]["normalized"]

    real_value = normalized(CONDITION_REAL_ORIGINAL, target_word)
    blank_value = normalized(CONDITION_BLANK, target_word)
    shuffled_value = normalized(CONDITION_SHUFFLED, target_word)
    paraphrase_value = normalized(CONDITION_REAL_PARAPHRASE, target_word)

    real_step_b = cast(
        dict[str, dict[str, dict[str, float]]], by_name[CONDITION_REAL_ORIGINAL]["step_b"]
    )
    real_layer_scores = real_step_b[str(layer)]
    random_label_values = {
        word: scores["normalized"]
        for word, scores in real_layer_scores.items()
        if word in RANDOM_LABEL_CANDIDATES
    }

    return DecisionRuleResult(
        real_value=real_value,
        blank_value=blank_value,
        shuffled_value=shuffled_value,
        paraphrase_value=paraphrase_value,
        random_label_values=random_label_values,
        check_1_beats_blank=real_value >= blank_value * DESTRUCTIVE_CONTROL_MARGIN,
        check_2_beats_shuffled=real_value >= shuffled_value * DESTRUCTIVE_CONTROL_MARGIN,
        check_3_survives_paraphrase=paraphrase_value >= real_value * PARAPHRASE_COLLAPSE_THRESHOLD,
        check_4_beats_random_labels=not any(
            value >= real_value for value in random_label_values.values()
        ),
    )
```

Refactor `run_image()`'s conditions tuple to use the new constants instead of inline strings — replace:

```python
    conditions = (
        PilotCondition("real image, original prompt", real_image, LABEL_FREE_PROMPT),
        PilotCondition("real image, paraphrase prompt", real_image, LABEL_FREE_PROMPT_PARAPHRASE),
        PilotCondition("blank image, original prompt", blank_image, LABEL_FREE_PROMPT),
        PilotCondition("shuffled image, original prompt", shuffled_image, LABEL_FREE_PROMPT),
    )
```

with:

```python
    conditions = (
        PilotCondition(CONDITION_REAL_ORIGINAL, real_image, LABEL_FREE_PROMPT),
        PilotCondition(CONDITION_REAL_PARAPHRASE, real_image, LABEL_FREE_PROMPT_PARAPHRASE),
        PilotCondition(CONDITION_BLANK, blank_image, LABEL_FREE_PROMPT),
        PilotCondition(CONDITION_SHUFFLED, shuffled_image, LABEL_FREE_PROMPT),
    )
```

Also change `run_image()` to return its result dict instead of only writing it — replace the tail:

```python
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
```

with:

```python
    result = {"image": image.identity, "labels": list(image.labels), "conditions": records}
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / f"discovery-controls-{image.identity.replace(':', '-')}.json"
    with output_path.open("w") as file:
        json.dump(result, file, indent=2, sort_keys=True)
    print(f"wrote results to {output_path}")
    return result
```

And update `run_image()`'s signature line from `-> None:` to `-> dict[str, object]:`.

- [ ] **Step 4: Run to verify it passes**

```bash
uv run pytest members/alex_wu/tests/test_stage1_jlens_pilot.py -v
```
Expected: PASS — all new tests plus the existing 20 (16 + Task 1's 4).

- [ ] **Step 5: Lint, type-check, commit**

```bash
uv run ruff format members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_jlens_pilot.py
git add members/alex_wu/experiments/stage1_jlens_pilot.py members/alex_wu/tests/test_stage1_jlens_pilot.py
git commit -m "feat(alex-wu): remaining classes - automated decision-rule evaluator"
```

---

### Task 3: Rewrite `main()` to loop over the four remaining classes (manual GPU run)

**Files:**
- Modify: `members/alex_wu/experiments/stage1_jlens_pilot.py`

**Interfaces:**
- Consumes: `pick_distinct_labeled_images` (Task 1), `evaluate_decision_rule`/`DecisionRuleResult`/`DECISION_RULE_LAYER` (Task 2), `run_image` (now returning `dict[str, object]`).

- [ ] **Step 1: Remove the now-unused `TARGET_CLASS` constant and `pick_labeled_image` import**

Delete:

```python
# Which class this run's decision rule is about. Crack (checked first) failed
# 2 of 4 on two images -- the class-scan (stage1_class_scan.py) found dent
# emerges earliest and cleanest of all six classes (top-1 at layer 3, the
# very first sampled point), making it the next candidate worth the full
# control treatment. Step A/B themselves score every candidate regardless of
# this value; it only selects which images get pulled for the four conditions.
TARGET_CLASS = "dent"
```

Change the import line:

```python
from members.alex_wu.experiments.stage0_cardd_baseline import (
    LABEL_FREE_PROMPT,
    pick_labeled_image,
    resolve_device,
)
```

to:

```python
from members.alex_wu.experiments.stage0_cardd_baseline import (
    LABEL_FREE_PROMPT,
    resolve_device,
)
```

- [ ] **Step 2: Add `CLASS_PROXY_WORDS`, `REMAINING_CLASSES`, `ALREADY_USED_IMAGES`**

Add where `TARGET_CLASS` used to be:

```python
# Mirrors stage1_class_scan.CLASS_PROXY_WORDS -- that module imports FROM
# this one (readout_logits, single_token_candidates, sweep_layers), so
# importing back would create a cycle; redefined here instead, same
# reasoning as _TORCH_DTYPES below.
CLASS_PROXY_WORDS: dict[str, str] = {
    "crack": " crack",
    "dent": " dent",
    "scratch": " scratch",
    "glass shatter": " shattered",
    "tire flat": " flat",
    "lamp broken": " broken",
}

# crack and dent already ran through the full discovery-controls pipeline
# (plans/2026-09-15-stage1-discovery-controls.md) -- both failed the
# decision rule. These are the four classes that haven't been checked yet.
REMAINING_CLASSES: tuple[str, ...] = ("scratch", "glass shatter", "lamp broken", "tire flat")

# Images crack and dent's runs already used (crack: validation:13,
# validation:34; dent: validation:16, validation:34) -- excluded so these
# four classes read genuinely unexamined forward passes.
ALREADY_USED_IMAGES: frozenset[str] = frozenset({"validation:13", "validation:34", "validation:16"})
```

- [ ] **Step 3: Rewrite `main()`**

Replace the full body of `main()` with:

```python
def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the Stage 1 pilot")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")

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
    if DECISION_RULE_LAYER not in layers:
        raise SystemExit(
            f"DECISION_RULE_LAYER={DECISION_RULE_LAYER} not in swept layers {layers} -- "
            "architecture changed since this constant was fixed; update it deliberately"
        )

    used_identities = set(ALREADY_USED_IMAGES)
    summary: dict[str, list[dict[str, object]]] = {}

    for damage_class in REMAINING_CLASSES:
        images = pick_distinct_labeled_images(
            split, damage_class, count=2, exclude=frozenset(used_identities)
        )
        used_identities.update(image.identity for image in images)

        proxy_word = CLASS_PROXY_WORDS[damage_class]
        class_summary: list[dict[str, object]] = []
        print(
            f"##### class={damage_class!r} proxy={proxy_word!r} "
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
            outcome = evaluate_decision_rule(record, proxy_word, layer=DECISION_RULE_LAYER)
            print(
                f"  decision rule for {image.identity}: passed={outcome.passed_count}/4 {outcome}"
            )
            class_summary.append(
                {
                    "image": image.identity,
                    "real_value": outcome.real_value,
                    "blank_value": outcome.blank_value,
                    "shuffled_value": outcome.shuffled_value,
                    "paraphrase_value": outcome.paraphrase_value,
                    "random_label_values": outcome.random_label_values,
                    "check_1_beats_blank": outcome.check_1_beats_blank,
                    "check_2_beats_shuffled": outcome.check_2_beats_shuffled,
                    "check_3_survives_paraphrase": outcome.check_3_survives_paraphrase,
                    "check_4_beats_random_labels": outcome.check_4_beats_random_labels,
                    "losing_random_labels": list(outcome.losing_random_labels),
                    "passed_count": outcome.passed_count,
                }
            )
        summary[damage_class] = class_summary

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    summary_path = results_dir / "remaining-classes-decision-rule-summary.json"
    with summary_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote decision-rule summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

This fully replaces the old `main()` — delete the old body entirely; there should be exactly one `def main()` left in the file.

- [ ] **Step 4: Lint, type-check, structural verification**

```bash
uv run ruff format members/alex_wu/experiments/stage1_jlens_pilot.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage1_jlens_pilot.py
uv run pytest members/alex_wu/tests -q
uv run python -m members.alex_wu.experiments.stage1_jlens_pilot
```
Expect the last command to fail only on `set CARDD_ROOT` (no `CARDD_ROOT` on this machine) — same as every prior local check — confirming the import and module structure are sound before it goes to Colab.

- [ ] **Step 5: Commit**

```bash
git add members/alex_wu/experiments/stage1_jlens_pilot.py
git commit -m "feat(alex-wu): remaining classes - loop discovery-controls over scratch/glass-shatter/lamp-broken/tire-flat"
```

---

### Task 4: Run on Colab and record the Outcome (manual GPU step)

- [ ] **Step 1: Pull and rerun**

The existing cell in `colab_runner.ipynb` that runs `!uv run python -m members.alex_wu.experiments.stage1_jlens_pilot` needs no change — same entrypoint, same command. `git pull` inside the Colab checkout, then rerun that cell.

Expect a long run: up to ~1440 backward passes this round. Keep the tab active to avoid an idle disconnect; if it looks like it will exceed a single session, interrupt, narrow `REMAINING_CLASSES` to 2 classes, commit, run the remaining 2 in a second session (not expected to be necessary, but cheaper to know in advance than to discover mid-run).

- [ ] **Step 2: Collect output**

Expect four `##### class=... #####` blocks, each followed by two `decision rule for validation:N: passed=X/4 ...` lines, and a final `wrote decision-rule summary to ...json` line. Download `results/remaining-classes-decision-rule-summary.json` (and the 8 per-image `discovery-controls-*.json` files if inspecting raw numbers is needed) from Colab's file browser.

- [ ] **Step 3: Append the Outcome section**

Paste the console output and/or summary JSON back for the plan doc's own Outcome section (append below "Self-review", following the exact style of `2026-09-15-stage1-discovery-controls.md`'s Outcome — a table per class with the 4 checks and PASS/FAIL, plus an honest read of what it means, whether any class does better than crack/dent, and whether that changes the next-move judgment call already recorded at the end of that plan ((a) treat the scan ranking as unreliable, or (b) defer to the corpus-scale M2/M3 pipeline).

---

## Self-review

- **Spec coverage:** four remaining classes run through the same four-condition pipeline — Task 3; cross-run image exclusion fixing the class-scan's known bug — Task 1; numeric, regression-tested decision rule replacing hand computation — Task 2; runtime and tire-flat-proxy-weakness risks flagged in "Experimental design" rather than left to be discovered mid-run; recording — `run_image()`'s existing per-image JSON plus Task 3's new aggregate summary JSON, same "structured file, not scrollback" pattern as the reference plan.
- **Placeholder scan:** none — every step has complete code or exact commands; Task 4's Outcome section is explicitly left for real results, not fabricated.
- **Type consistency:** `pick_distinct_labeled_images(split: CardDSplit, label: str, *, count: int, exclude: frozenset[str]) -> list[CardDImage]` matches its Task 1 test calls and Task 3's `main()` call. `evaluate_decision_rule(results: dict[str, object], target_word: str, *, layer: int) -> DecisionRuleResult` matches Task 2's tests and Task 3's call (`evaluate_decision_rule(record, proxy_word, layer=DECISION_RULE_LAYER)`, `record` being `run_image()`'s now-`dict[str, object]` return value). `CONDITION_*` constants are defined once (Task 2) and consumed in two places (`run_image()`'s conditions tuple and `evaluate_decision_rule()`'s lookups) — the exact drift Task 2 is meant to eliminate.

---

## Outcome (2026-09-17, Colab T4 run)

Ran to completion: 4 classes × 2 images = 8 image-runs, all with genuinely distinct images (Task 1's exclusion held — no repeat of the class-scan's `validation:13` collision). Decision rule checked at the fixed `DECISION_RULE_LAYER=9`, from `results/remaining-classes-decision-rule-summary.json`:

| Class | Image | 1. Beats blank | 2. Beats shuffled | 3. Survives paraphrase | 4. Beats random labels | Passed |
|---|---|---|---|---|---|---|
| scratch | validation:17 | PASS | **FAIL** | PASS | FAIL (loses to weather) | 2/4 |
| scratch | validation:24 | PASS | **FAIL** | FAIL | FAIL (loses to weather) | 1/4 |
| glass shatter | validation:91 | PASS | PASS | FAIL | FAIL (loses to weather) | 2/4 |
| glass shatter | validation:103 | PASS | PASS | PASS | FAIL (loses to weather) | 3/4 |
| **lamp broken** | **validation:35** | PASS | PASS | PASS | FAIL (loses to weather) | **3/4** |
| **lamp broken** | **validation:38** | PASS | PASS | PASS | FAIL (loses to weather) | **3/4** |
| tire flat | validation:54 | FAIL | FAIL | FAIL | FAIL (loses to weather) | 0/4 |
| tire flat | validation:58 | FAIL | PASS | FAIL | FAIL (loses to weather) | 1/4 |

**Three findings from this round:**

1. **lamp broken is the strongest, most consistent candidate found across the entire pilot (crack, dent, and these four included).** Both images score 3/4, passing the *same* three checks each time (destructive controls + paraphrase robustness) — not the internally-contradictory pattern dent showed. It is the only candidate whose only failure is check 4.

2. **scratch fails a check no prior candidate had failed**: it loses to the *shuffled* image (check 2) on both images — meaning its signal doesn't clearly require real spatial structure, a shallower failure mode than crack/dent's (which both cleared checks 1–2 easily and only failed on wording/random-label sensitivity).

3. **tire flat performed worst, as flagged in advance** — consistent with the class scan's finding that its proxy word (`" flat"`) never ranks in the top 3; not a new surprise.

**A fourth, project-wide finding that supersedes the per-class table above:** across all 12 image-runs conducted so far in this pilot (crack ×2, dent ×2, and these 8), **check 4 has failed every single time, always by losing to `" weather"` specifically** — including in the blank-image and shuffled-image conditions, where there is no real content for "weather" to be legitimately relevant to. This means `" weather"`'s advantage is not about image content at all, and Stage 1's earlier normalization fix (dividing out the `lm_head` row norm) was checked and confirmed *not* to explain it either (the gap widened, not narrowed, after normalization — see the discovery-controls plan's Outcome section).

**This puts check 4 itself in question, not just the candidates that fail it.** If `" weather"` carries some layer-9-specific, content-independent advantage this pilot hasn't yet identified, then "loses to weather" cannot currently be read as "the model doesn't represent this concept here" — it may just as well mean "weather wins this particular measurement for reasons unrelated to concept representation." Read in that light, lamp broken's 3/4 — passing every check except the one now suspected of being unreliable — is the most promising result of the entire pilot, not a near-miss.

**Not yet investigated:** why `" weather"` specifically (vs. `" banana"`/`" elephant"`, which lose far less often and by smaller margins); whether the same advantage holds at layers other than 9; whether it is specific to `" weather"` or a broader property of common/generic words the current 3-word random panel doesn't reveal. This is the natural next experiment — diagnosing the check-4 confound — before trusting any further pass/fail verdict built on it.

### Update — check-4 confound investigation (2026-09-17, pure re-analysis, no new Colab run)

Two follow-up analyses, both re-reading the 9 already-collected `discovery-controls-*.json` files (crack/dent's `validation:13`/`validation:34` were not downloaded this round, so this covers the other 9 images) — no new model inference.

**1. Step A (logit lens) vs Step B (VJP) rank comparison, every word × every layer × every condition (180 data points per word):**

Average `(Step A rank − Step B rank)` per word — positive means Step B ranks the word *better* than Step A does:

| Word | Avg. rank shift | Reading |
|---|---|---|
| weather | +3.82 | strongly favored by Step B |
| banana | +3.63 | strongly favored by Step B |
| broken | +2.14 | favored by Step B |
| flat | +1.83 | favored by Step B |
| crack | −0.46 | roughly neutral |
| elephant | −1.09 | roughly neutral |
| scratch | −1.54 | disfavored |
| shattered | −2.86 | disfavored |
| **dent** | **−5.48** | **disfavored most, every layer** |

Not a clean "3 random words vs 6 real words" split — `broken` and `flat` (our own candidate proxy words) pattern with the random words `weather`/`banana`, while `elephant` (also nominally random) patterns with the disfavored group. `dent` is the single most Step-B-disfavored word at every one of the 5 sampled layers, independent of this being a random-label question — a candidate explanation for part of why dent scored worse than crack in the original discovery-controls round, on top of the already-recorded scan-ranking unreliability finding.

**2. Does averaging over more images shrink weather's edge? (testing the source paper's own explanation against our data)**

`transformer-circuits.pub/2026/workspace` (the paper this project's J-Lens method comes from) states explicitly that a single-prompt Jacobian "conflates... the model's general disposition to verbalize a given concept, and the particular use to which that concept is being put in the current context," and that they isolate the former "by averaging within and across [~1000] contexts" — not by any per-token normalization. The paper does not address token-frequency or generic-word bias, and its own baseline/control method (matched-norm perturbations) is used for a different purpose (validating causal ablations), not for cross-token readout comparison — confirming this project's random-label check is the team's own addition, not something borrowed from the paper.

If the weather effect were the kind of context-specific noise the paper describes, its score should be unstable across different images and its gap to the real candidates should shrink as more images are averaged in. Checked directly, across the 9 available images, real condition, layer 9:

- **Weather's coefficient of variation (stdev/mean) across 9 unrelated images is 0.092** — the second-lowest of all 9 words (only `dent` at 0.050 and `flat` at 0.059 are lower). A context-noise-driven score should vary more across unrelated images than this; weather's score is closer to a fixed property of the word than a per-context spike.
- **Cumulative average from n=1 to n=9 shows no convergence trend**: weather's running average moves from 1.431 (n=1) to 1.338 (n=9) while crack's moves from 0.988 to 0.995 and dent's from 0.606 to 0.647 — the gap between weather and the real candidates stays roughly the same size throughout, not narrowing as the sample grows.
- Per-image margins (target word vs. weather, real condition, layer 9): dent loses by up to +109%, scratch/tire-flat/glass-shatter lose by 51–75%, but **lamp broken loses by only +0.8% (validation:35) and +0.2% (validation:38)** — essentially tied with weather on both of its images, distinct from every other class.

**Reading, with an honest caveat:** within the n=1–9 range this pilot can test, there is no visible trend toward the paper's predicted convergence — weather's advantage looks stable rather than noisy, which points more toward a structural, token-level property (consistent with the general "rogue/outlier dimension" and outlier-dimensions-driven-by-frequency literature — Timkey & van Schijndel 2021 EMNLP; Puccetti et al. 2022/2023 on frequency-driven outlier dimensions) than toward the paper's own "just needs more averaging" explanation. This is **not proven** — n=9 is two orders of magnitude short of the paper's n=1000, so convergence at much larger scale cannot be ruled out — but nothing in the data collected so far supports it either.

**Not yet done:** isolating which hidden dimensions drive the effect (would require inspecting raw hidden-state vectors, not just the scalar VJP norms currently recorded); testing a per-dimension standardization (z-score) readout instead of the current scalar-norm normalization, which is the correction the outlier-dimension literature actually proposes (our existing `normalized_sensitivity` divides by a single scalar — the target token's `lm_head` row norm — not a per-dimension correction, which may be why it didn't close the gap); expanding the random-word panel beyond 3 words to see how many other words share weather/banana/broken/flat's pattern.
