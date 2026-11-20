# Confirmed findings library

Shared, git-committed list of findings with a real evidence chain behind
them (not a general notes file -- see the module docstring in
`tool/confirmed_findings.py`). One JSON file per finding, filename
`<slug>.json`, read and written by `tool/confirmed_findings.py` and shown
in the Results tab's "Confirmed findings" section.

## Schema

```json
{
  "slug": "crack-dent-confusion",
  "title": "crack -> dent confusion, fixed by neuron 9379",
  "description": "Free text: what the finding is, what evidence backs it, what still needs checking.",
  "evidence_files": ["confusion_matrix_results.json", "crack_dent_fix_probe_results.json"],
  "author": "alex",
  "created_at": "2026-11-20T12:00:00+00:00"
}
```

- `evidence_files` names files under `members/alex_wu/experiments/results/`,
  the same files the Results tab's "All results" list shows.
- `slug` / `author` / `created_at` follow the same conventions as
  `tool/neuron_sets/README.md`.
