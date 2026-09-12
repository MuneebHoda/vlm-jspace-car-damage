# Development setup

Issue #8 uses Python 3.11, matching the repository's `.python-version`. The pinned
Jacobian Lens revision and current Transformers source both support Python 3.10 or
newer, so 3.11 satisfies their declared lower bounds without claiming that the
future GPU stack has been validated.

## CPU development profile

Install `uv`, then run:

```bash
uv sync --group dev
uv run python -m vlm_jspace --help
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run python scripts/check_tracked_files.py
```

The default package has no runtime dependencies. The development group contains
only pytest, Ruff, and mypy. A model/GPU extra will be added after issue #1 fixes
tested PyTorch, Transformers, Qwen utility, CUDA, and Jacobian Lens versions; the
current metadata intentionally makes no GPU compatibility claim.

## Offline commands

Run the environment diagnostic without downloading or loading a model:

```bash
uv run python -m vlm_jspace doctor
```

Run the synthetic engineering smoke check:

```bash
uv run python -m vlm_jspace --config configs/smoke.toml data --synthetic
```

Its JSON sets `record_type` to `synthetic_smoke` and `synthetic` to `true`, then
identifies the completed run manifest beneath the ignored artifact root. It is not
a model, dataset, or scientific result. See [reproducibility and
provenance](reproducibility.md). Commands for `baseline`, `lens`, `jspace`,
`intervene`, and `evaluate` are visible but fail until their roadmap issues
implement them.

## Local paths

- `CARDD_ROOT`: authorized CarDD directory. Never commit its contents.
- `HF_HOME`: model cache outside the repository, or under ignored `.huggingface/`.
- `VLM_JSPACE_ARTIFACT_ROOT`: run output root; defaults to ignored `runs/`.

Environment variables override the matching TOML paths. Loading configuration
only validates values; it creates no directories and accesses no network.

The explicit local CarDD import and validation commands are documented in
[CarDD authorization and local import](data-access.md). They require confirmed
authorization, never download data, and refuse destinations inside a Git worktree.
