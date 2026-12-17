# Neuron set library

Shared, git-committed library of named neuron sets any teammate has found
meaningful enough to validate at scale. One JSON file per set, filename
`<slug>.json`, read and written by `web_application/neuron_sets.py` and surfaced in the
"Batch Validation" tab.

To share a set you add here: commit the new `.json` file and push. There is
no live sync — teammates see it after `git pull`, same as every other
artifact in this project.

## Schema

```json
{
  "slug": "crack-dent-fix-9379",
  "name": "Neuron 9379 (crack->dent fix)",
  "description": "Free text: what this set means, who found it, how, and what it did.",
  "layer": 34,
  "neuron_ids": [9379],
  "author": "alex",
  "created_at": "2026-11-19T12:00:00+00:00"
}
```

- `slug` is derived from `name` (lowercase, non-alphanumeric collapsed to
  `-`) and de-duplicated with a `-2`, `-3`, ... suffix if it collides with
  an existing file. It's also the filename, minus `.json`.
- `layer` is stored for forward-compatibility, but **only `layer: 34` is
  actually runnable today** — `web_application/model_backend.py`'s `LocalQwenBackend`
  only ever ablates that one layer. A set saved with any other layer value
  is rejected by the tab's API, not silently ignored.
- `neuron_ids` is a flat list of ints, at least one (the Batch Validation tab's API rejects an empty list). No upper limit.
- `author` / `created_at` are plain, unvalidated strings — this is an
  internal tool for a few teammates, not a system with real auth.
