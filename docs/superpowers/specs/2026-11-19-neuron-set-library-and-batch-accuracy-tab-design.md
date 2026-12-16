# Neuron set library + batch accuracy tab — design

## Intent and why

Tab 1 (`neuron_explorer`) is a single-image lab: rank a class's supportive/
inhibitory neurons on one photo, click to toggle closure, watch the 6-class
logprobs change. It answers "what does this neuron do on this one image,"
not "does this neuron actually help at scale."

Alex's crack->dent fix spike (`scratch_crack_dent_fix_probe.py`, run on
Colab 2026-11-18/19) found that closing a single neuron, 9379, alone fixes
20/23 and 21/23 (depending on which ranking found it) of the images that
are truly crack but the untouched model already misclassifies as dent. That
is exactly the kind of finding this tool should let her validate at scale
without writing a new one-off script each time — and the next such finding
might not be hers. She wants a second tab built as a genuinely shared,
multi-contributor capability: any teammate can upload a neuron set they
found meaningful, with a note on what it means, and anyone (including the
uploader) can run it against the whole dataset, or fork it into a new set
and run that instead.

## Goals

- A second tab that:
  - Lets a user pick a previously-saved neuron set, or type raw neuron IDs
    directly with no saved set involved.
  - Runs that closed-neuron-set across a sample of each of the 6 damage
    classes.
  - Reports, per class and overall: accuracy before closure, accuracy after
    closure, and a same-size random-neuron-set control — reusing the
    baseline-correct-pool + random-control methodology already established
    in `scratch_confusion_neuron_probe.py` and tab 1's `/api/batch`.
  - Lets the user edit the neuron IDs loaded from a saved set before
    running — "select this group" and "extend from this group" are the same
    interaction, not two separate features.
  - Lets the user save their (possibly edited) list as a new, separately
    named set. Never overwrites the set it was loaded from.
- A shared neuron-set library: one JSON file per set under
  `tool/neuron_sets/`, git-tracked, visible to every contributor once they
  pull.

## Non-goals

- No live, real-time cross-machine sync. A new set becomes visible to a
  teammate when they `git pull`, same latency as every other artifact
  already shared this way in this project (experiment result JSONs, the
  `tool/` package itself).
- No partial/percentage neuron closure. Ablation stays 100% (hard zero),
  matching `joint_ablate_neurons_logprob`'s existing forward-hook (`ablated[
  ..., index_tensor] = 0.0`) and every tool built on it so far. Alex's call
  this session: revisit only if a concrete need for scaled closure shows up.
- No automatic git commit/push from the backend. Uploading a set writes the
  JSON file to disk; committing and pushing stays a manual, reviewed step
  the uploader does themselves — consistent with how everything else in
  this repo gets shared, and avoiding a tool that silently pushes to a
  shared branch on someone's behalf.
- No access control on who can upload or edit a set. Three teammates share
  one repo; conflicting edits are an ordinary git merge conflict, not
  something this tool needs to solve.
- Not a general experiment-results browser. This tab only runs neuron-set-
  vs-accuracy comparisons. `docs/neuron-tool-architecture.md`'s "Results
  store (browse/compare past runs)" status item stays not-built.

## Anti-goals

- A batch run slow enough that nobody actually uses it. The fix-probe
  spike's own k-sweep took ~3 hours for 23 images because it tried up to 20
  candidate neurons one at a time per image. This tab applies the *given*
  set in one shot per image (baseline + after + N random draws) — never a
  k-sweep. It's still 6x tab 1's per-click workload since it covers all 6
  classes at once; see the Performance section below for how that's kept
  bounded without building chunking infrastructure this first pass doesn't
  need yet.
- A neuron-set schema that bakes in crack/dent-specific fields (e.g. a
  `dent_supportive` flag). It must hold a future "noise-related" set, or
  any other set, with zero schema changes — just `neuron_ids` + free-text
  `description`.

## Constraints

- Reuses `tool/model_backend.py`'s existing `LocalQwenBackend.prepare` /
  `predict_prepared` — same `{layer: [neuron_ids]}` closed-neurons
  convention already used by tab 1 and the fix-probe script. No new
  ablation mechanism.
- **Known limitation, builder-check caught this:** `predict_prepared`
  only ever reads the `DEFAULT_LAYER` (34) key out of `closed_neurons` —
  it takes no `layer` argument. A neuron set stored at any other layer
  would silently ablate nothing and report "no effect" instead of
  erroring. Fixing that is a shared-backend change (touches tab 1 too)
  and out of scope here — every neuron set anyone has today, including
  9379, is layer 34 anyway. Scope this doc to layer 34 only for now: both
  `POST /api/neuron-sets` and `POST /api/batch-accuracy` validate
  `layer == DEFAULT_LAYER` and return 400 on anything else, with a message
  saying other layers aren't runnable yet. `layer` stays in the data model
  as forward-looking metadata, not because it works today.
- Reuses `tool/datasets.py`'s `CarDDDataset.pool_for_class` /
  `pool_size_for_class` / `load_image` for sampling. Same no-leakage
  reasoning already established: pool images aren't used for neuron
  selection, only for measuring effect.
- Follows the existing tab contract from `docs/neuron-tool-architecture.md`
  (`tool/tabs/<slug>/router.py` exporting `TAB: TabSpec`, its own `static/`,
  no cross-tab imports).
- Stays local-only — no new backend service. Storage is git-tracked JSON
  files under `tool/neuron_sets/`.
- Pure plumbing/UI on top of already-verified model code. Not a new
  research stage; no new math.

## Approaches considered

The one real fork in this design is how neuron sets get stored and shared
across teammates' local instances:

1. **Git-committed JSON files** under `tool/neuron_sets/` (chosen). Matches
   the project's existing convention — experiment result JSONs are already
   committed, the whole `tool/` package already is. Zero new
   infrastructure. Sharing is pull-based, the same latency as everything
   else teammates already share this way.
2. **A live shared backend/database** for real-time cross-user visibility.
   Rejected: contradicts the team's explicit "stay local-only for now"
   decision already recorded in `docs/neuron-tool-architecture.md`'s
   non-goals, and stands up and maintains a new shared service for a
   benefit (instant visibility) nobody asked for.

## Decisions Alex made this session

- Closure stays 100% (hard zero), not partial/percentage, for now.
- Neuron sets store and share via git-committed JSON, not a live backend.
- Loading a saved set populates an *editable* field, not a locked read-only
  selection — supports both "use this group as-is" and "extend from this
  group" in one interaction.
- Editing a loaded set and running it does not overwrite the original;
  persisting the edit requires an explicit "save as new set" action with a
  new name.
- Overall accuracy = total correct images / total sampled images across all
  6 classes' samples combined — not a mean of six per-class accuracies.

## Data model: a neuron set file

`tool/neuron_sets/<slug>.json`:

```json
{
  "slug": "crack-dent-fix-9379",
  "name": "Neuron 9379 (crack->dent fix)",
  "description": "Closing this one neuron alone flipped 20/23 (condition A: close dent-supportive) and 21/23 (condition B: close crack-inhibitory) wrongly-dent-classified crack images back to crack. Found 2026-11-19 via scratch_crack_dent_fix_probe.py.",
  "layer": 34,
  "neuron_ids": [9379],
  "author": "alex",
  "created_at": "2026-11-19T12:00:00"
}
```

- `layer` is in the schema so a future set from a different layer needs no
  schema change later — but see the Constraints note above: only
  `DEFAULT_LAYER` (34) is actually runnable right now, and the backend
  rejects anything else rather than silently ablating zero neurons.
- `author` / `created_at` are plain strings, not validated identities —
  this is an internal tool for three teammates, not a system with real
  auth.

## New tab: `tool/tabs/batch_validation/`

(Slug and nav title are the builder's call — `batch-validation` or
`scale-check` both read fine; pick whichever is clearer once it's next to
"Neuron Explorer" in the nav.)

### Backend (`router.py`)

- `GET /api/neuron-sets` — lists every `*.json` in `tool/neuron_sets/`,
  parsed, returned as an array of the data-model objects above.
- `POST /api/neuron-sets` — body `{name, description, layer, neuron_ids,
  author}`. Derives a filesystem-safe slug from `name` (lowercase,
  non-alphanumeric runs collapsed to `-`), de-duplicates an existing slug by
  suffixing `-2`, `-3`, ... Writes `tool/neuron_sets/<slug>.json` with
  `created_at` set server-side (UTC ISO 8601). Returns the created record.
  Does **not** run `git add`/`commit`/`push` — the response tells the
  caller the file was written to disk and still needs to be committed to be
  shared, matching this project's existing non-automated git workflow.
- `POST /api/batch-accuracy` — body `{neuron_ids: list[int], layer: int,
  sample_size: int}`. For each class in `tool/model_backend.py`'s `CLASSES`:
  - Pulls `DEFAULT_DATASET.pool_for_class(cls, sample_size)`.
  - Per image: `prepare()` once, then `predict_prepared()` **on every
    sampled image, regardless of whether baseline already predicts `cls`
    correctly** — no closure (baseline), the given set closed, and
    `N_RANDOM_DRAWS` same-size random-neuron-set draws. **This
    deliberately does not copy tab 1's `/api/batch` behavior of skipping
    images where baseline is already wrong.** Alex's motivating finding
    (neuron 9379 fixing crack images the untouched model already
    misclassifies as dent) is exactly a baseline-wrong-becomes-right case;
    gating on baseline-correct the way tab 1 does would make this tool
    structurally unable to show the finding it was built to validate. This
    was already implied by the agreed "accuracy before vs after" framing
    (not a flip-rate) — stated explicitly here so a builder doesn't
    "reuse tab 1's methodology" too literally and silently break it.
  - The random-draw sampling (same-size random neuron set, excluding the
    real set) needs the same seeded logic tab 1's `/api/batch` already
    has — but that logic currently lives inside
    `neuron_explorer/router.py`, and the tab contract forbids cross-tab
    imports. **Hoist `N_RANDOM_DRAWS`, `BATCH_RANDOM_SEED`, and a
    `sample_random_neuron_ids(exclude, count, seed)` helper into
    `tool/model_backend.py`** (it already owns `INTERMEDIATE_SIZE`,
    `DEFAULT_LAYER`, and the other model-level constants both tabs share),
    and update `neuron_explorer/router.py` to import them from there
    instead of keeping its own copy. One definition, both tabs' random
    controls stay identical by construction instead of by discipline.
  - A prediction counts correct when its argmax class equals `cls` — valid
    because `pool_for_class(cls, ...)` only returns single-labeled images
    whose true label is `cls`.
  - Per-class `accuracy_before` / `accuracy_after` = correct / sample size,
    for the no-closure and given-set-closed runs respectively.
  - Per-class `random_control_accuracy` = (sum of correct predictions
    across every image's `N_RANDOM_DRAWS` random draws) / (sample size ×
    `N_RANDOM_DRAWS`) — pooled across draws and images into one number, the
    same aggregation `/api/batch` already does for its flip-rate control,
    just reframed as accuracy.
  - Response shape:
    ```json
    {
      "classes": {
        "<damage_class>": {
          "sample_size": 15,
          "accuracy_before": 0.67,
          "accuracy_after": 0.87,
          "random_control_accuracy": 0.65
        }
      },
      "overall": {
        "total_images": 90,
        "accuracy_before": 0.70,
        "accuracy_after": 0.81,
        "random_control_accuracy": 0.69
      }
    }
    ```

### Frontend (`static/index.html`)

- A dropdown populated from `GET /api/neuron-sets`, showing each set's
  `name` with its `description` as a sub-line or tooltip.
- Selecting an entry fills an editable ID field with its `neuron_ids` and
  shows its `layer` / `description` read-only above the field. The field
  stays editable after loading.
- Leaving the dropdown unset and typing IDs directly works the same as
  loading a set with no description attached.
- A "Run" button posts the current (possibly edited) ID list, layer, and
  sample size to `/api/batch-accuracy`, then renders the per-class table
  plus an overall row — before / after / random-control as three numbers or
  bars per row. Reuse tab 1's established dark-theme bar-pair and
  status-pill conventions from `shell.css` / `neuron_explorer/static/
  index.html`; no new visual language for this tab.
- A "Save as new set" button opens a small form (name, description,
  author) prefilled with nothing but the current edited ID list and layer,
  posts to `POST /api/neuron-sets`, refreshes the dropdown, and shows a
  one-line reminder that the file still needs to be committed and pushed
  before teammates can see it.

## Performance: stays one blocking request, no fan-out

`/api/batch-accuracy` runs all 6 classes in a single synchronous request.
That's roughly 6x the model-forward work of tab 1's `/api/batch` (which
handles one class per click), and tab 1's own docstring already describes
itself as sized to "finish inside one request." Builder-check flagged this
as a real risk of a multi-minute hang.

Decided: keep it a single blocking call for this first pass anyway, not a
per-class fan-out with progressive results. This matches Alex's standing
instruction earlier in this project (batch-testing work, 2026-11-xx chat):
prioritize correct wiring over local-machine performance, assume real
validation runs happen on capable hardware (the crack-dent-fix spike itself
ran on Colab, not locally, for exactly this reason) — don't build
chunking/streaming infrastructure nobody asked for yet. If real usage shows
this endpoint is too slow to use in practice, progressive per-class loading
is the natural next step, not a rewrite.

To keep a single run's total forward-pass count bounded, default
`sample_size` to **10** (not tab 1's 15) — 10 × 5 calls/image (baseline +
closed + 3 random draws) × 6 classes = 300 calls per run, vs. tab 1's
15 × 5 = 75 for one class.

## What's left to the builder

- Exact tab slug/nav title.
- Exact table/bar visual treatment on the results view (reuse tab 1's
  conventions; no new design system).
- Whether `sample_size` is user-editable in the UI (recommend yes, default
  10 as above).
- Exact UX wording when `POST /api/neuron-sets` auto-renames a duplicate
  slug.
- A short `tool/neuron_sets/README.md` documenting the JSON schema inline,
  matching `tool/README.md`'s existing pattern, so the directory isn't
  silent before the first upload.
- Update `docs/neuron-tool-architecture.md`'s Status table: add this tab,
  correct the stale "Batch job engine ... not built" line (tab 1's
  `/api/batch` already exists and predates this doc), and add a row for the
  neuron-set library.
