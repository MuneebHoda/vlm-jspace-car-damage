# Neuron Set Library + Batch Accuracy Tab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second tool tab, `batch_validation`, that runs a chosen set of neurons against a sample of all 6 damage classes and reports per-class and overall accuracy before/after closure plus a random-neuron control — backed by a shared, git-committed library of named neuron sets any teammate can add to.

**Architecture:** Three layers, matching the existing `tool/` split: a shared persistence module (`tool/neuron_sets.py`) for reading/writing `tool/neuron_sets/*.json`; a shared random-control helper hoisted into `tool/model_backend.py` so both tabs use one definition instead of two; and the new tab itself (`tool/tabs/batch_validation/`) wired the same way `neuron_explorer` already is.

**Tech Stack:** Python 3.11, FastAPI, vanilla HTML/CSS/JS (no build step, matching every other tab), git-committed JSON files for storage (no new database or service).

**Spec:** `docs/superpowers/specs/2026-11-19-neuron-set-library-and-batch-accuracy-tab-design.md`

## Global Constraints

- Ablation stays 100% (hard zero) — no partial/percentage closure.
- Only `DEFAULT_LAYER` (34) is runnable. Both new POST endpoints reject any other `layer` value with 400 rather than silently ablating nothing.
- No automatic `git add`/`commit`/`push` from the backend. `POST /api/neuron-sets` writes a file to disk and says so; committing stays manual.
- No cross-tab imports. Shared logic lives in `tool/` itself (`model_backend.py`, `neuron_sets.py`), never copied between `tool/tabs/*` packages.
- `N_RANDOM_DRAWS = 3`, `BATCH_RANDOM_SEED = 0` (values already established by `neuron_explorer`'s existing `/api/batch`; this plan moves them, doesn't change them).
- Default `sample_size` for the new tab's batch run is **10** per class (not tab 1's 15 — this endpoint covers 6 classes per run, not 1).
- `/api/batch-accuracy` runs closure + random draws on **every** sampled image regardless of whether baseline already predicts the class correctly. It must NOT copy tab 1's `/api/batch` baseline-correct-only gating — that would make the tool structurally unable to show a baseline-wrong-becomes-right fix, which is the exact case that motivated building it.
- **Test discipline deviation, stated explicitly:** `docs/neuron-tool-architecture.md` already documents that `tool/` does not follow `src/vlm_jspace`'s test-required module discipline, and no file under `tool/` has a test today (`testpaths = ["tests"]` in `pyproject.toml`; `tool/` isn't in it). This plan follows that existing, documented convention rather than introducing pytest tests only for the new code. Every step's correctness is instead proven by a `python -c` / `TestClient` verification command with a stated expected output, run and read by the implementer — same verification style already used to build `neuron_explorer`. This is a deliberate call, not an oversight; flag it if you disagree before executing.

## Review Focus

- A `layer` value other than 34 submitted to `POST /api/neuron-sets` or `POST /api/batch-accuracy` must be rejected with 400, not silently treated as "no neurons closed." (Task 3)
- An empty `neuron_ids` list submitted to either POST endpoint must be rejected with 400, matching tab 1's existing `/api/batch` validation. (Task 3)
- Two uploaded sets with the same display name must not overwrite each other — the second gets a de-duplicated slug (`-2`, `-3`, ...). (Task 2)
- A class whose eligible pool is smaller than the requested `sample_size` (crack and lamp broken are already known to be the smallest classes in this dataset) must report its *actual* achieved sample count, not blindly echo the requested one, and `overall` accuracy must weight by actual per-class counts rather than assuming every class got the same sample size. (Task 3)
- A hand-edited or malformed JSON file dropped into `tool/neuron_sets/` by a teammate (via `git pull`) must not crash `list_neuron_sets()` for everyone else — skip it, don't raise. (Task 2)

---

### Task 1: Hoist the random-control helper into `model_backend.py`, refactor tab 1 to use it

Fixes the cross-tab-import contradiction builder-check caught: the design doc told the builder to reuse `neuron_explorer/router.py`'s random-draw logic, which the tab contract forbids. Moves it to the shared layer instead.

**Files:**
- Modify: `tool/model_backend.py`
- Modify: `tool/tabs/neuron_explorer/router.py`

**Interfaces:**
- Produces: `tool.model_backend.N_RANDOM_DRAWS: int`, `tool.model_backend.BATCH_RANDOM_SEED: int`, `tool.model_backend.sample_random_neuron_ids(rng: random.Random, exclude: set[int], count: int) -> list[int]`

- [ ] **Step 1: Add the constants and helper to `tool/model_backend.py`**

Add `import random` to the existing imports. Add, near `INTERMEDIATE_SIZE`:

```python
N_RANDOM_DRAWS = (
    3  # fewer than the validated probe scripts' 5, to keep a batch run responsive in one request
)
BATCH_RANDOM_SEED = 0


def sample_random_neuron_ids(rng: random.Random, exclude: set[int], count: int) -> list[int]:
    return rng.sample([i for i in range(INTERMEDIATE_SIZE) if i not in exclude], count)
```

This must be byte-for-byte the same selection logic `neuron_explorer/router.py` currently inlines (`rng.sample([i for i in range(INTERMEDIATE_SIZE) if i not in exclude], len(neuron_ids))`) — a pure extraction, no behavior change.

- [ ] **Step 2: Verify the helper reproduces the old inline behavior exactly**

Run:
```bash
uv run python -c "
import random
from tool.model_backend import sample_random_neuron_ids, INTERMEDIATE_SIZE
exclude = {9379, 100}
old = random.Random(0).sample([i for i in range(INTERMEDIATE_SIZE) if i not in exclude], 5)
new = sample_random_neuron_ids(random.Random(0), exclude, 5)
assert old == new, (old, new)
print('OK', new)
"
```
Expected: prints `OK [...]` with no assertion error.

- [ ] **Step 3: Refactor `tool/tabs/neuron_explorer/router.py` to import from the shared location**

Remove the local `N_RANDOM_DRAWS = 3` and `BATCH_RANDOM_SEED = 0` definitions. Add `N_RANDOM_DRAWS`, `BATCH_RANDOM_SEED`, `sample_random_neuron_ids` to the existing `from tool.model_backend import ...` line. Replace the inline list comprehension inside the `for _ in range(N_RANDOM_DRAWS):` loop:

```python
random_set = sample_random_neuron_ids(rng, exclude, len(neuron_ids))
```

- [ ] **Step 4: Verify tab 1's router still imports and wires cleanly**

Run:
```bash
uv run python -c "
from tool.tabs import discover_tabs
tabs = discover_tabs()
print(sorted(t.slug for t in tabs))
"
```
Expected: `['neuron-explorer']` (task 3 adds the second tab; this just confirms the refactor didn't break discovery or imports).

- [ ] **Step 5: Commit**

```bash
git add tool/model_backend.py tool/tabs/neuron_explorer/router.py
git commit -m "refactor(tool): hoist random-control sampling into model_backend, shared by both tabs

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 2: Shared neuron-set persistence (`tool/neuron_sets.py`)

**Files:**
- Create: `tool/neuron_sets.py`
- Create: `tool/neuron_sets/README.md`

**Interfaces:**
- Produces: `tool.neuron_sets.NEURON_SETS_DIR: Path`, `tool.neuron_sets.NeuronSet` (frozen dataclass: `slug: str, name: str, description: str, layer: int, neuron_ids: list[int], author: str, created_at: str`), `tool.neuron_sets.list_neuron_sets(directory: Path = NEURON_SETS_DIR) -> list[NeuronSet]`, `tool.neuron_sets.save_neuron_set(*, name: str, description: str, layer: int, neuron_ids: list[int], author: str, directory: Path = NEURON_SETS_DIR) -> NeuronSet`

- [ ] **Step 1: Write `tool/neuron_sets/README.md`**

Document the JSON schema inline, matching `tool/README.md`'s existing style — the fields from the design doc's data model section (`slug`, `name`, `description`, `layer`, `neuron_ids`, `author`, `created_at`), one file per set, filename `<slug>.json`. Note that only `layer: 34` is runnable today. This file also makes the directory exist in git before any set is uploaded.

- [ ] **Step 2: Write `tool/neuron_sets.py`**

```python
NEURON_SETS_DIR = Path(__file__).parent / "neuron_sets"


@dataclass(frozen=True)
class NeuronSet:
    slug: str
    name: str
    description: str
    layer: int
    neuron_ids: list[int]
    author: str
    created_at: str


def _slugify(name: str) -> str: ...
def list_neuron_sets(directory: Path = NEURON_SETS_DIR) -> list[NeuronSet]: ...
def save_neuron_set(
    *,
    name: str,
    description: str,
    layer: int,
    neuron_ids: list[int],
    author: str,
    directory: Path = NEURON_SETS_DIR,
) -> NeuronSet: ...
```

`_slugify`: lowercase `name`, collapse any run of non-`[a-z0-9]` characters to a single `-`, strip leading/trailing `-`.

`list_neuron_sets`: glob `directory.glob("*.json")`, sorted by filename for a stable order. For each file, `json.load` it and construct a `NeuronSet`; if `json.JSONDecodeError` or a `KeyError`/`TypeError` from a missing/wrong-typed field is raised, skip that file (don't let one bad file take down the whole list) — print a one-line warning naming the file to stderr so it isn't silently lost.

`save_neuron_set`: `directory.mkdir(parents=True, exist_ok=True)`, slug via `_slugify(name)`; if `directory / f"{slug}.json"` already exists, append `-2`, `-3`, ... (checking existence each time) until free. `created_at = datetime.now(timezone.utc).isoformat()`. Write the JSON with `json.dump(..., indent=2)`. Return the constructed `NeuronSet`.

- [ ] **Step 3: Verify de-duplication, round-trip, and malformed-file skipping, against a throwaway directory (not the real `tool/neuron_sets/`)**

Run:
```bash
uv run python -c "
import tempfile, json
from pathlib import Path
from tool.neuron_sets import list_neuron_sets, save_neuron_set

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    a = save_neuron_set(name='Test Set', description='first', layer=34, neuron_ids=[1, 2], author='alex', directory=d)
    b = save_neuron_set(name='Test Set', description='second', layer=34, neuron_ids=[3], author='alex', directory=d)
    assert a.slug == 'test-set', a.slug
    assert b.slug == 'test-set-2', b.slug
    (d / 'broken.json').write_text('{not valid json')
    sets = list_neuron_sets(directory=d)
    assert sorted(s.slug for s in sets) == ['test-set', 'test-set-2'], sets
    print('OK', [s.slug for s in sets])
"
```
Expected: prints `OK ['test-set', 'test-set-2']` with no assertion error (the malformed file is silently skipped, not raised).

- [ ] **Step 4: Commit**

```bash
git add tool/neuron_sets.py tool/neuron_sets/README.md
git commit -m "feat(tool): add shared neuron-set persistence layer

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 3: `batch_validation` tab backend

**Files:**
- Create: `tool/tabs/batch_validation/__init__.py`
- Create: `tool/tabs/batch_validation/router.py`

**Interfaces:**
- Consumes: `tool.model_backend.{CLASSES, DEFAULT_LAYER, N_RANDOM_DRAWS, BATCH_RANDOM_SEED, sample_random_neuron_ids, LocalQwenBackend}` (Task 1), `tool.neuron_sets.{NeuronSet, list_neuron_sets, save_neuron_set}` (Task 2), `tool.datasets.DEFAULT_DATASET.{pool_for_class, pool_size_for_class, load_image}` (existing), `tool.tabs.TabSpec` (existing)
- Produces: `router: APIRouter`, `TAB: TabSpec` with `slug="batch-validation"`, `title="Batch Validation"`

- [ ] **Step 1: Create `tool/tabs/batch_validation/__init__.py`** (empty, matching `neuron_explorer/__init__.py`)

- [ ] **Step 2: Write `tool/tabs/batch_validation/router.py` — set endpoints**

```python
router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"


@router.get("/")
def index() -> FileResponse: ...  # same pattern as neuron_explorer's index()


@router.get("/api/neuron-sets")
def get_neuron_sets() -> JSONResponse:
    return JSONResponse({"sets": [asdict(s) for s in list_neuron_sets()]})


@router.post("/api/neuron-sets")
async def create_neuron_set(request: Request) -> JSONResponse: ...
```

`create_neuron_set`: parse the JSON body (`name`, `description`, `layer`, `neuron_ids`, `author`). If `layer != DEFAULT_LAYER`, return `JSONResponse({"error": f"layer {layer} isn't runnable yet, only {DEFAULT_LAYER} is"}, status_code=400)`. If `neuron_ids` is empty, return `JSONResponse({"error": "pick at least one neuron"}, status_code=400)`. Otherwise call `save_neuron_set(...)` and return `JSONResponse({"set": asdict(created), "note": "written to disk -- commit and push tool/neuron_sets/ to share it with your team"})`.

- [ ] **Step 3: Write `POST /api/batch-accuracy`**

```python
@router.post("/api/batch-accuracy")
async def batch_accuracy(request: Request) -> JSONResponse: ...
```

Parse `{neuron_ids, layer, sample_size}`. Same `layer != DEFAULT_LAYER` and empty-`neuron_ids` 400s as above. Otherwise, for each `cls` in `CLASSES`:
- `identities = DEFAULT_DATASET.pool_for_class(cls, sample_size)` — `len(identities)` is this class's *actual* sample count (may be less than requested; see Review Focus).
- `rng = random.Random(BATCH_RANDOM_SEED)` (one `rng` per request, matching tab 1's pattern — reused across classes is fine since this is a fresh request each time).
- Per image: `prepared = backend.prepare(image)`; `before = predict_prepared(prepared)`; `after = predict_prepared(prepared, closed_neurons={DEFAULT_LAYER: neuron_ids})`; then `N_RANDOM_DRAWS` calls to `predict_prepared(prepared, closed_neurons={DEFAULT_LAYER: sample_random_neuron_ids(rng, set(neuron_ids), len(neuron_ids))})`.
- A prediction is correct when `max(logprobs, key=logprobs.get) == cls`.
- Accumulate per class: `n_before_correct`, `n_after_correct`, `n_random_correct` (summed over all `N_RANDOM_DRAWS * len(identities)` draws), `n = len(identities)`.
- `classes[cls] = {"sample_size": n, "accuracy_before": n_before_correct / n, "accuracy_after": n_after_correct / n, "random_control_accuracy": n_random_correct / (n * N_RANDOM_DRAWS)}` (guard `n == 0` -> all three `None` instead of dividing by zero, for a class whose pool is empty).

After all 6 classes, compute `overall` by summing raw counts across classes (not averaging the per-class fractions): `total_n = sum(c["sample_size"] for c in classes.values())`, `overall accuracy_before = sum(n_before_correct per class) / total_n`, same pattern for `accuracy_after` and `random_control_accuracy` (denominator `total_n * N_RANDOM_DRAWS`). Return `JSONResponse({"classes": classes, "overall": {"total_images": total_n, "accuracy_before": ..., "accuracy_after": ..., "random_control_accuracy": ...}})`.

- [ ] **Step 4: Export `TAB`**

```python
TAB = TabSpec(
    slug="batch-validation", title="Batch Validation", router=router, static_dir=STATIC_DIR
)
```

- [ ] **Step 5: Verify the neuron-set endpoints and the 400s, without loading the model — and seed the real 9379 finding**

Run (this mounts only this tab's router on a throwaway app, so it never touches `request.app.state.model_backend` and never loads the model):
```bash
uv run python -c "
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tool.tabs.batch_validation.router import router

app = FastAPI()
app.include_router(router)
client = TestClient(app)

r = client.post('/api/neuron-sets', json={
    'name': 'Neuron 9379 (crack->dent fix)',
    'description': 'Closing this one neuron alone flipped 20/23 (condition A: close dent-supportive) and 21/23 (condition B: close crack-inhibitory) wrongly-dent-classified crack images back to crack. Found 2026-11-19 via scratch_crack_dent_fix_probe.py.',
    'layer': 34, 'neuron_ids': [9379], 'author': 'alex'})
assert r.status_code == 200, r.text
print('created', r.json()['set']['slug'])

r = client.get('/api/neuron-sets')
assert any(s['slug'] == 'neuron-9379-crack-dent-fix' for s in r.json()['sets']), r.json()
print('listed OK')

r = client.post('/api/neuron-sets', json={'name': 'x', 'description': '', 'layer': 99, 'neuron_ids': [1], 'author': 'a'})
assert r.status_code == 400, r.status_code
print('layer-400 OK')

r = client.post('/api/neuron-sets', json={'name': 'x', 'description': '', 'layer': 34, 'neuron_ids': [], 'author': 'a'})
assert r.status_code == 400, r.status_code
print('empty-ids-400 OK')
"
```
Expected: `created neuron-9379-crack-dent-fix`, `listed OK`, `layer-400 OK`, `empty-ids-400 OK`, no assertion errors. This writes a real file to `tool/neuron_sets/neuron-9379-crack-dent-fix.json` — that's intentional, it's the library's first real entry, not test pollution.

- [ ] **Step 6: Verify `POST /api/batch-accuracy` end-to-end against the real app (this loads the model — expect it to take a while locally, same startup cost tab 1 already has)**

Run:
```bash
uv run python -c "
from fastapi.testclient import TestClient
from tool.app import app

with TestClient(app) as client:
    r = client.post('/tabs/batch-validation/api/batch-accuracy', json={'neuron_ids': [9379], 'layer': 34, 'sample_size': 1})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body['classes'].keys()) == {'crack', 'dent', 'glass shatter', 'lamp broken', 'scratch', 'tire flat'}, body['classes'].keys()
    assert 'overall' in body and 'accuracy_after' in body['overall'], body
    print('batch-accuracy OK', body['overall'])

    r = client.post('/tabs/batch-validation/api/batch-accuracy', json={'neuron_ids': [9379], 'layer': 12, 'sample_size': 1})
    assert r.status_code == 400, r.status_code
    print('batch-accuracy layer-400 OK')
"
```
Expected: `batch-accuracy OK {...}` (an `overall` dict with numeric fields) then `batch-accuracy layer-400 OK`.

- [ ] **Step 7: Commit**

```bash
git add tool/tabs/batch_validation/__init__.py tool/tabs/batch_validation/router.py tool/neuron_sets/neuron-9379-crack-dent-fix.json
git commit -m "feat(tool): add batch-validation tab backend, seed the neuron-9379 finding

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 4: `batch_validation` tab frontend

**Files:**
- Create: `tool/tabs/batch_validation/static/index.html`

**Interfaces:**
- Consumes: Task 3's `GET /api/neuron-sets` (`{sets: [{slug, name, description, layer, neuron_ids, author, created_at}]}`), `POST /api/neuron-sets` (body `{name, description, layer, neuron_ids, author}` -> `{set: {...}, note}` or `{error}` with 400), `POST /api/batch-accuracy` (body `{neuron_ids, layer, sample_size}` -> `{classes: {...}, overall: {...}}` or `{error}` with 400)

- [ ] **Step 1: Build the page**

Reuse `tool/static/shell.css`'s dark-theme tokens and `neuron_explorer/static/index.html`'s established bar-pair / status-pill markup conventions — no new visual language. Sections, top to bottom:

1. A `<select>` populated from `GET /api/neuron-sets` on load, each `<option>` showing `name`; selecting one shows its `description` and fills a `<textarea>`/text input with its `neuron_ids` (comma-separated) and its `layer`. The field stays editable after loading. Leaving the dropdown on a blank/placeholder option and typing IDs directly works the same way.
2. A numeric `sample_size` input, default `10`.
3. A "Run" button posting the current ID list (parsed from the text field), `layer` (34, fixed — no layer picker in the UI since only 34 is runnable), and `sample_size` to `POST /api/batch-accuracy`; while in flight, disable the button and show a status pill (reuse tab 1's pulsing `.status-pill.running` pattern). On 400, show the `error` message inline instead of a table.
4. A results table: one row per class (`accuracy_before`, `accuracy_after`, `random_control_accuracy` — render as the bar-pair pattern tab 1 already uses, or as plain percentages if a bar doesn't fit three values cleanly per row; builder's call), plus a final "Overall" row from `overall`.
5. A "Save as new set" button/form (name, description, author inputs; layer and neuron_ids come from the current edited field) posting to `POST /api/neuron-sets`; on success, refresh the dropdown and show the returned `note` so the user knows to commit and push.

- [ ] **Step 2: Verify the page is served and wired to the real endpoint names**

Run:
```bash
uv run python -c "
from fastapi.testclient import TestClient
from tool.app import app
with TestClient(app) as client:
    r = client.get('/tabs/batch-validation/')
    assert r.status_code == 200, r.status_code
    html = r.text
    for needle in ['/api/neuron-sets', '/api/batch-accuracy', 'sample_size']:
        assert needle in html, needle
    print('page OK', len(html), 'bytes')
"
```
Expected: `page OK <N> bytes` with no assertion error.

- [ ] **Step 3: Commit**

```bash
git add tool/tabs/batch_validation/static/index.html
git commit -m "feat(tool): add batch-validation tab frontend

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 5: Docs + full end-to-end walkthrough

**Files:**
- Modify: `docs/neuron-tool-architecture.md`

**Interfaces:**
- Consumes: the whole feature (Tasks 1-4)

- [ ] **Step 1: Update the Status table**

Add a row for the `batch_validation` tab (Built) and a row for the neuron-set library (Built). Correct the existing "Batch job engine (run a neuron set across a whole class)" row — it currently says "Not built," but tab 1's `/api/batch` predates this doc and already does this for one class; note that this plan's `batch_validation` tab extends it to all 6 classes plus a shared, nameable neuron-set library.

- [ ] **Step 2: Start the real app and walk through the UI by hand**

Run `uv run python -m tool.app`, open `http://localhost:8765`, confirm "Batch Validation" appears in the nav alongside "Neuron Explorer." On the new tab: confirm the "Neuron 9379 (crack->dent fix)" set (seeded in Task 3) appears in the dropdown with its description; select it, confirm the ID field fills with `9379` and stays editable; run it at a small sample size and confirm the table renders six class rows plus an overall row with plausible-looking numbers (not all zero, not all one); edit the ID field, use "Save as new set" with a new name, confirm it appears in the dropdown without touching the original `neuron-9379-crack-dent-fix.json`. This is Alex's own review pass, not an automated step — note anything that looks wrong rather than silently fixing it, since UI polish on this tab should go through the same live-feedback loop tab 1's did.

- [ ] **Step 3: Commit**

```bash
git add docs/neuron-tool-architecture.md
git commit -m "docs(tool): update architecture status table for batch-validation tab

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```
