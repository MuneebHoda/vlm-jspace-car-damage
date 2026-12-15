# Development setup

Issue #8 uses Python 3.11, matching the repository's `.python-version`. The pinned
Jacobian Lens revision and current Transformers source both support Python 3.10 or
newer, so 3.11 satisfies their declared lower bounds without claiming that the
future GPU stack has been validated.

## CPU development profile

Install `uv`, then run:

```bash
uv sync --locked --extra cpu --group dev
uv run python -m vlm_jspace --help
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run python scripts/check_tracked_files.py
```

The default package remains lightweight and does not install or load a model. The
development group contains pytest, Ruff, and mypy. The opt-in `lens` group pins
the reference J-Lens dependencies; the opt-in `qwen` group pins the tested
Transformers and Accelerate versions. Mutually exclusive `cpu`, `cu126`, and `cu130` extras
select the matching locked PyTorch and torchvision index, so Linux CI cannot
silently acquire a CUDA build and a GPU node cannot silently acquire a CPU build.
`qwen-vl-utils` is unnecessary because the official Transformers 5.17 processor
handles the supported PIL-image path.

For the model-backed issue #11 engineering check:

```bash
UV_PROJECT_ENVIRONMENT=venv uv sync --locked --extra cpu --group dev --group lens --group qwen
venv/bin/python scripts/verify_qwen_adapter.py --device auto
```

This explicit command may download the pinned 7.51 GB Qwen2.5-VL-3B checkpoint.
It was validated locally with BF16 on Apple MPS, not CUDA. It uses two deterministic
project-authored images and writes only ignored run artifacts plus path-free hashes;
it does not access CarDD. The checkpoint is restricted by the Qwen Research License
to non-commercial research/evaluation. Issue #1 still owns research-checkpoint and
CUDA-host validation.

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
provenance](reproducibility.md). The real-data commands `smoke`, `benchmark`,
`baseline`, `grounding`, `perturb`, `lens`, `analyze`, `demo`, and `report` now
have implementations; each provides its own `--help`. Sparse dictionary
`jspace`, semantic `intervene`, and final held-out `evaluate` remain research
gates, rather than claims established by a vocabulary readout.

## Local paths

- `CARDD_ROOT`: authorized CarDD directory. Never commit its contents.
- `HF_HOME`: model cache outside the repository, or under ignored `.huggingface/`.
- `VLM_JSPACE_ARTIFACT_ROOT`: run output root; defaults to ignored `runs/`.

Environment variables override the matching TOML paths. Loading configuration
only validates values; it creates no directories and accesses no network.

The explicit local CarDD import and validation commands are documented in
[CarDD authorization and local import](data-access.md). They require confirmed
authorization, never download data, and refuse destinations inside a Git worktree.

The user-invoked remote GPU workflow is documented in [Manual CloudLab GPU
workflow](cloudlab.md).

## October 2 preliminary study

Use the CUDA 12.6 profile on the measured H100 driver:

```bash
uv sync --locked --extra cu126 --group lens --group qwen --group demo
python -m vlm_jspace.data.cohort --manifest "$CARDD_MANIFEST" --output-dir "$COHORT_ROOT" --seed 17
python scripts/run_research_queue.py --help
```

The queue reuses the six-image correctness check, 30-image debug pilot, 50-cell
throughput benchmark, frozen concept tokens, and one-prompt full-width lens
benchmark. It runs all 810 validation images with two frozen prompts, all 2,780
train discovery images (36 additional train images are reserved for smoke/pilot),
100 nested text fitting prompts, and all 810 original/blank/shuffled controls.
It admits each stage only when the measured forecast leaves 25% of remaining
time and at least 2 GiB disk space. Run it in tmux; the GPU cutoff is
`2026-10-02T09:00:00-05:00`. Completed run IDs go into `queue-ledger.json`.

The source layers are post-block 0/4/7/11/15/19/22/26; the target is post-block
27 before final RMSNorm. Capture stores three BF16 vectors per layer, including
pooled image tokens, final user token, and pre-generation token. Closed-set
generation captures and separate label-free prefills remain identifiable.

Analysis computes FP32 ordinary and fitted-Jacobian vocabulary readouts on
identical cells. Frozen synonym scores are vocabulary proxies, not phrase
probabilities. Readout records are compressed; paired bootstrap resamples base
images. Blank outputs report claims/abstentions rather than classification
accuracy. Shuffled classification uses displayed donor labels; replaced-label
retention is separate. Incorrect-output recoverability is evidence consistent
with failure modes, not a causal diagnosis. Eight sampled layers cannot prove
adjacent-layer emergence, and perturbations demonstrate numerical sensitivity
until semantic directions have independent validation.

The 374 test images are hash-verified during transfer but excluded from inference,
analysis, inspection, selection, and the private demo. See
[demo and offline packaging](research-demo.md) for presentable artifacts.


## 3B exploratory tools

Install the same locked CPU profile for replay and offline checks:

```bash
uv sync --locked --extra cpu --group dev --group lens --group qwen --group demo
python -m vlm_jspace.steering_demo --help
python -m vlm_jspace.jlens_view --help
python -m vlm_jspace.restoration --help
python -m vlm_jspace.steering_demo replay --artifacts runs/demo --port 7862
python -m vlm_jspace.restoration replay --artifacts runs/jspace-restoration
```

The explicit console entry points are `vlm-jspace-steering-demo`,
`vlm-jspace-jlens-view`, and `vlm-jspace-restoration`. The old module's `run`
subcommand is now:

```bash
python -m vlm_jspace.steering_demo run --config configs/demo-pilot.toml
```

It is an opt-in 3B local-gradient pilot, not validated 7B concept steering or a
multilabel benchmark. Model-backed execution requires
the authorized local dataset and a suitable separately selected device profile.
Replay loads saved records without model inference.

Keep these experimental outputs in their configured `runs/demo` and
`runs/jspace-restoration` roots. The 7B reporting/demo loader excludes their
incompatible schemas from its measurements, while its completion inventory still
lists them. Current research launch and report commands are unchanged. Restoration
can resume running, failed, or interrupted work with `--resume-run`; completed
runs remain immutable.
