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
