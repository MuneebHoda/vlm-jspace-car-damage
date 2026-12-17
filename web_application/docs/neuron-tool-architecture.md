# Neuron tool architecture

Internal diagnostic tool for exploring and testing neuron-level interventions
on the damage-classification model. This is a separate deliverable from the
`src/vlm_jspace` research package: it is a multi-person application (Alex plus
two teammates, features TBD), not a research-pipeline stage, so it does not
follow that package's issue-tracked, test-required module discipline. It lives
in its own top-level `tool/` directory, built on top of `vlm_jspace`'s
existing model-loading and ablation code rather than duplicating it.

## Goals

- One shared app, multiple tabs, each tab ownable by a different contributor.
- Works entirely on a single local machine today (no shared server). The
  model-backend boundary is designed so that constraint can lift later
  without a rewrite — point the same backend interface at a hosted service
  instead of local weights.
- The shared navigation lists six tabs. Neuron Flow explains the mechanism.
  Neuron Explorer and Batch Validation test interventions. Results shows
  saved findings. J-Space Studio replays the 7B studies and hosts the
  eight-minute capstone. Word Swap demonstrates changes to a word in the answer.

## Non-goals (for now)

- Hosting this somewhere CCC can reach without running it locally. Deferred
  until the team decides to invest in shared GPU infrastructure.
- Supporting arbitrary third-party models. The model backend only has to
  support models that share Qwen2.5-VL's architecture (the neuron hooks are
  written against `QwenArchitecture`'s decoder-block/MLP structure); swapping
  to a same-size Qwen checkpoint is in scope, swapping to an unrelated
  architecture is not.
- An automated "insight -> recommended action" engine. The tool surfaces
  ranked neuron influence and lets a person decide what to close. It only
  flags a finding as "confirmed" when there's a real evidence chain behind
  it (e.g. crack/dent: confusion-matrix finding + neuron probe + real vs.
  random control), never a generic suggestion for an untested pair.

## Layers

```text
tool/
  app.py              FastAPI app: creates the app, mounts each tab's router,
                       serves the shared shell (nav, static assets)
  model_backend.py     Abstraction: "give me a model handle, I can run a
                       forward pass, compute neuron gradients, and ablate
                       neurons on it." One backend today: LocalQwenBackend,
                       wrapping vlm_jspace.models.qwen_vl. A future
                       RemoteBackend would implement the same interface
                       against a hosted inference service.
  datasets.py          Dataset registry: "give me a dataset id, I can list
                       its images and labels." One registry entry today:
                       the existing CarDD loader (list_datasets() -- what
                       the Batch Validation tab's dataset-picker step
                       reads). A real import flow (upload a folder of
                       images + a labels file, get a dataset id back) is
                       not built yet -- see Status.
  neuron_sets.py        Shared neuron-set library: one JSON file per named
                       set under web_application/neuron_sets/, git-committed and
                       git-shared, no database.
  confirmed_findings.py Same pattern as neuron_sets.py, for findings with a
                       real evidence chain (links to files under
                       experiments/results/, not free-standing claims).
  results.py            Read-only browser over
                       alex_other_research/results/*.json -- list
                       every file with a short preview, or read one in
                       full. Never calls the model; pure disk reads.
  tabs/
    __init__.py         Tab registration: a TabSpec is (slug, title,
                       FastAPI router, nav icon). app.py discovers every
                       TabSpec under tabs/ and mounts it automatically --
                       adding a tab means adding a module here, not editing
                       app.py.
    neuron_explorer/    The first real tab (this doc's worked example).
      router.py          FastAPI routes: list images, rank neurons for a
                       class on an image, ablate a chosen neuron set, read
                       back logprobs for all 6 classes.
      static/            Plain HTML/JS/CSS for this tab only. No build step,
                       no JS framework -- matches demo_server.py's existing
                       convention, so contributors don't need a frontend
                       toolchain to add a tab.
```

## The tab contract

Each tab is a self-contained package under `web_application/tabs/<slug>/` with:

- `router.py` exporting `router: APIRouter` and `TAB = TabSpec(slug=..., title=..., router=router, icon=...)`.
- Its own `static/` directory served at `/tabs/<slug>/...`.
- No imports from another tab's package. Shared logic (model backend,
  dataset registry, shared UI chrome) lives in `tool/` itself, not copied
  between tabs.

`web_application/tabs/__init__.py`'s `discover_tabs()` walks the `tabs/` package,
imports each submodule, and collects every `TAB` it finds. A new contributor
adds a tab by adding a new directory under `tabs/`; nothing else in the app
needs to change.

## Model backend interface

```python
class ModelBackend(Protocol):
    def predict(
        self, image, *, closed_neurons: dict[int, list[int]] | None = None
    ) -> dict[str, float]:
        """6-class logprobs, same method as scratch_confusion_matrix.py."""

    def rank_neurons(
        self, image, *, target_class: str, layer: int = DEFAULT_LAYER, top_k: int = 20
    ) -> list[NeuronScore]:
        """Live gradient ranking, same as scratch_neuron_heatmap_demo.py."""

    def generate_explanation(
        self, image, *, closed_neurons=None, prompt_text=DEFAULT_DESCRIBE_PROMPT
    ) -> str:
        """Unprimed free-text generation -- a third read-out channel
        alongside the forced-choice logprobs, not derived from them."""
```

Both tabs also call `prepare(image)` / `predict_prepared(prepared, closed_neurons=...)`
directly (split out so the expensive vision-encoder pass runs once per image
and is reused across a batch run's several closed-neuron conditions) --
every backend implements these too, not just the three Protocol methods above.

`generate_explanation` is neuron_explorer's step 2a/2b/2c self-explanation
channel, ported from demo_server.py's `describe_damage`/`ablated_generate`:
`LocalQwenBackend` hooks `down_proj` to zero the closed neurons for every
generation step, not just one forward pass, then runs a real
`model.generate()`. `MockRemoteBackend` returns a synthetic, clearly-fake
sentence.

Every model-touching call in every tab -- direct endpoints and the
background job queue alike -- goes through `web_application.model_backend
.MODEL_BUSY_LOCK` (via the `model_busy_guard()` context manager). PyTorch's
MPS backend is not safe for two threads to submit work to the same model
concurrently (demo_server.py documented a real crash from exactly that), so
a second caller gets an immediate 409 "model busy" error instead of
silently queuing or racing.

Two implementations today:

- `LocalQwenBackend` calls straight into `vlm_jspace.models.qwen_vl` and the
  existing `joint_neuron_gradients` / `joint_ablate_neurons_logprob` helpers
  in `two_word_neuron_attribution.py` -- the tool does not
  reimplement the math, it wraps the already-verified functions behind
  this interface. This is the real one.
- `MockRemoteBackend` is a demo-only stub that never touches any model --
  it proves the swap mechanism actually works (every tab keeps running,
  fed by this instead) without pretending there's a real hosted service
  to point at, since there isn't one yet. Returns synthetic, deterministic
  logprobs seeded from the image + closed-neuron set.

`web_application/app.py`'s `lifespan` picks which one to load from the `MODEL_BACKEND`
environment variable (`local`, the default, or `mock-remote`) when the
process starts -- a real deployment would still pick its *default* backend
through deployment config this way, not a live toggle.

The overview and live inference tabs offer a model switcher
(`web_application/static/model-switcher.js`, a `<div id="model-switcher-root">` in
their shells plus the overview page). It calls `GET`/`POST
/api/backend-info` to read or change which already-loaded backend the
*next* request uses, without restarting the process. `app.state
.model_backends` caches each backend by id the first time it's switched to
(`LocalQwenBackend` takes 10-20s to load weights, so a round trip back to a
backend already used in this process doesn't pay that cost twice), and
the inference routes read `request.app.state.model_backend` fresh per
request, so a switch takes effect on the next inference call. J-Space Studio
reads saved evidence for the pinned 7B checkpoint from disk. This
is a single-process, single-user prototype: switching mid-request from a
second browser tab is not guarded against.

## Status (what's built vs. designed-for)

| Piece | Status |
|---|---|
| App skeleton, tab discovery, shared shell | Built |
| `LocalQwenBackend` (predict, rank_neurons, ablate) | Built |
| `neuron_explorer` tab | Built -- four steps against one image: (1) `/api/rank/start` ranks candidates (with per-neuron solo-ablation log lines as each is checked), compares them to the offline stable-neuron list (Jaccard overlap), and generates the model's own unprimed baseline self-explanation, all in one job -- plus `/api/photo` for a real thumbnail of the selected image. Picking which neurons to close (a collapsible numeric list plus a linked chip grid, under step 1's result) is pure UI state, no model call, shared by steps 2 and 3. (2) `/api/close-selected/start` measures the chosen set's real effect -- 6-class logprobs (rendered as bars), forced-choice flip, and the self-explanation regenerated with those neurons closed, compared against step 1's baseline. (3) `/api/auto-flip/start` auto-sweeps step 1's supportive neurons, biggest first, streaming one round at a time until the answer flips. (4) its own single-class batch (`/api/batch/start`): one neuron set, one class, baseline-correct images only, flip rate + random control. Steps 1/2/3 and the batch all run as background jobs (`jobs.py`, polled via `GET /api/jobs/{job_id}`) so the page streams a live log instead of blocking or touching the model on every click -- an earlier version re-ran a real forward pass on every neuron toggle, and a separate "check directions" step that only ever re-displayed step 1's already-known data; neither is how it works now. Each step also has a Cancel button (`POST /api/jobs/{job_id}/cancel`) -- cooperative, not preemptive: a job only actually stops at its next checkpoint (between neurons in step 1's rank loop, between rounds in step 3's auto-flip, between images in the batch), since an already-in-flight forward/generate call can't be interrupted mid-call from another thread. |
| `batch_validation` tab | Built -- one neuron set (saved or typed in) run across all 6 classes at once, every sampled image regardless of baseline correctness, per-class + overall accuracy before/after plus a random-neuron control. See `docs/superpowers/specs/2026-11-19-neuron-set-library-and-batch-accuracy-tab-design.md`. |
| Neuron-set library (`web_application/neuron_sets/`) | Built -- one git-committed JSON file per named set, shared by `git pull`/`git push` like everything else in this repo. `web_application/neuron_sets.py` reads/writes it. |
| Dataset registry (CarDD only) | Built -- `list_datasets()` feeds the Batch Validation tab's step-1 dataset picker (one entry today, ready for a second once import exists) |
| `results` tab | Built -- browses every file under `experiments/results/` (list + full-JSON detail view), read-only, no model calls |
| Confirmed findings (`web_application/confirmed_findings/`) | Built -- same git-committed-JSON pattern as the neuron-set library; a finding links to the evidence files in `experiments/results/` that back it, shown in the Results tab |
| Remote model backend | Prototype -- `MockRemoteBackend` proves the swap mechanism works (`MODEL_BACKEND=mock-remote` or the live switcher below), but it's a synthetic-data stub, not real hosted inference, since no hosted service exists yet |
| Model switcher (every tab's nav) | Built -- `GET`/`POST /api/backend-info` plus `web_application/static/model-switcher.js`, lets anyone flip which already-loaded backend the next request uses, no restart needed |
| Data import (register a local folder) | Prototype -- `import_local_folder()` registers a local folder (one subdirectory per class) into `list_datasets()`, shown in the Batch Validation tab's dataset picker. Registered locally only (`web_application/imported_datasets.json`, gitignored -- a machine-specific path isn't portable to teammates). Not wired into the actual prediction path yet: selecting an imported dataset still tests CarDD under the hood, the UI says so. |

## Running it locally

Set `CARDD_ROOT` to the authorized release root. See the [tool guide](../README.md)
for the Windows launcher and capstone replay.

```bash
uv sync --group webapp --group qwen --extra cpu
PYTHONPATH=src uv run --group webapp --group qwen --extra cpu python -m web_application.app
```

Opens on the same port `demo_server.py` used (8765), since this replaces
it for anyone using the tool going forward. `demo_server.py` stays in
`alex_other_research/private/` untouched for now as a reference, not deleted.

To try the demo-only mock backend instead of loading the real model
(instant startup, synthetic data, every tab still works):

```bash
PYTHONPATH=src MODEL_BACKEND=mock-remote uv run --group webapp --extra cpu python -m web_application.app
```
