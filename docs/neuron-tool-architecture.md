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
- Ships one real tab now: neuron exploration (rank supportive/inhibitory
  neurons for a class on an image, click to toggle closure, see the answer
  and its logprobs change live). Everything else (batch job engine, a real
  results store, data import, additional tabs) is designed for but not all
  built yet — see Status below.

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
                       the existing CarDD loader. A real import flow (upload
                       a folder of images + a labels file, get a dataset id
                       back) is not built yet -- see Status.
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

Each tab is a self-contained package under `tool/tabs/<slug>/` with:

- `router.py` exporting `router: APIRouter` and `TAB = TabSpec(slug=..., title=..., router=router, icon=...)`.
- Its own `static/` directory served at `/tabs/<slug>/...`.
- No imports from another tab's package. Shared logic (model backend,
  dataset registry, shared UI chrome) lives in `tool/` itself, not copied
  between tabs.

`tool/tabs/__init__.py`'s `discover_tabs()` walks the `tabs/` package,
imports each submodule, and collects every `TAB` it finds. A new contributor
adds a tab by adding a new directory under `tabs/`; nothing else in the app
needs to change.

## Model backend interface

```python
class ModelBackend(Protocol):
    def predict(self, image, prompt, *, closed_neurons: dict[int, list[int]] = {}) -> dict[str, float]:
        """6-class logprobs, same method as scratch_confusion_matrix.py."""
    def rank_neurons(self, image, prompt, *, layer: int, target_class: str, top_k: int) -> list[NeuronScore]:
        """Live gradient ranking, same as scratch_neuron_heatmap_demo.py."""
```

`LocalQwenBackend` implements this by calling straight into
`vlm_jspace.models.qwen_vl` and the existing `joint_neuron_gradients` /
`joint_ablate_neurons_logprob` helpers in `stage3e_two_word_neuron_attribution.py`
-- the tool does not reimplement the math, it wraps the already-verified
functions behind this interface.

## Status (what's built vs. designed-for)

| Piece | Status |
|---|---|
| App skeleton, tab discovery, shared shell | Built |
| `LocalQwenBackend` (predict, rank_neurons, ablate) | Built |
| `neuron_explorer` tab | Built -- one image at a time, ranked supportive/inhibitory list, click to toggle, live before/after. Also has its own single-class batch (`/api/batch`): one neuron set, one class, baseline-correct images only, flip rate + random control. |
| `batch_validation` tab | Built -- one neuron set (saved or typed in) run across all 6 classes at once, every sampled image regardless of baseline correctness, per-class + overall accuracy before/after plus a random-neuron control. See `docs/superpowers/specs/2026-11-19-neuron-set-library-and-batch-accuracy-tab-design.md`. |
| Neuron-set library (`tool/neuron_sets/`) | Built -- one git-committed JSON file per named set, shared by `git pull`/`git push` like everything else in this repo. `tool/neuron_sets.py` reads/writes it. |
| Dataset registry (CarDD only) | Built |
| Data import (upload a new dataset) | Not built -- designed for in `datasets.py`'s interface, no upload flow yet |
| Results store (browse/compare past runs) | Not built -- results still land as JSON files under `experiments/results/` |
| "Confirmed finding" flagging (crack/dent, lamp broken/glass shatter) | Not built -- will read from the results store once that exists |
| Remote model backend | Not built -- interface is designed to support it, no implementation |

## Running it locally

```bash
uv sync --group webapp --group qwen
uv run python -m tool.app
```

Opens on the same port `demo_server.py` used (8765), since this replaces
it for anyone using the tool going forward. `demo_server.py` stays in
`members/alex_wu/private/` untouched for now as a reference, not deleted.
