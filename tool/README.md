# Neuron tool

Internal diagnostic tool for exploring and testing neuron-level
interventions on the damage-classification model.

Read `docs/neuron-tool-architecture.md` first — it covers the layers, the
tab contract (how to add your own tab), the model-backend interface, and
what's built vs. still designed-for.

```bash
uv sync --group webapp --group qwen
uv run python -m tool.app
```

Then open http://localhost:8765

## Running on a small GPU (about 8 GB)

`uv sync` installs the CPU build of PyTorch on Windows and Linux. To use an
NVIDIA GPU, install the CUDA build and bitsandbytes into the venv, then load
the model in 4-bit (PowerShell):

```powershell
uv pip install torch==2.14.0 torchvision==0.29.0 --reinstall-package torch --reinstall-package torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install bitsandbytes
$env:MODEL_4BIT = "1"
uv run --no-sync uvicorn tool.app:app --host localhost --port 8765
```

`--no-sync` matters: without it, `uv run` puts the CPU build back. 4-bit
shifts the numbers slightly, so don't compare its neuron scores or logprobs
with results recorded in bfloat16.
