# Package architecture

The package will hold the canonical research logic used by the CLI, notebooks,
and a later viewer. Notebooks and interfaces orchestrate package functions rather
than reimplementing experiments.

```text
authorized or synthetic data
  -> model adapter and multimodal token map
  -> captured residual-stream activations
  -> J-Lens readout
  -> sparse J-Space decomposition
  -> controlled activation intervention
  -> behavioral and causal metrics
  -> provenance-linked artifacts
```

## Boundaries

- **Data acquisition:** `data/acquire.py` safely stages and verifies an explicitly
  authorized local CarDD archive or directory. It owns no network behavior and
  does not interpret annotations.
- **Data research layer:** issue #10 starts with strict annotation/reference,
  multi-label, and region validation in `data/cardd.py`. Expensive byte decoding,
  exact identity, and bounded visual/split diagnostics live in `data/audit.py`.
  `data/manifest.py` combines those verified boundaries into private manifests,
  fixed research roles, deterministic subsets, eligibility summaries, independent
  fit-corpus inventories, and reversible region-resize metadata.
- **Model adapter:** owns Qwen processing, token positions, hooks, and no-op logit
  parity without embedding model-specific logic throughout the project.
- **Captured states:** residual activations indexed by source layer and token
  position. Gradients are with respect to activations unless explicitly stated.
- **J-Lens:** `lens/reference.py` independently validates the pinned estimator's
  analytic, autograd, batched-VJP, finite-difference, aggregation, orientation, and
  graph-lifecycle contract before any pretrained-model adapter is introduced. Its
  scores are intermediate readouts, not model output probabilities.
- **Sparse J-Space:** decomposes a state using an eligible-vocabulary dictionary.
  A high-ranked readout token alone is not a sparse decomposition.
- **Interventions:** adds, removes, or swaps validated directions and compares the
  actual model change with norm-matched controls. Readability alone is not causal
  evidence.
- **Evaluation and artifacts:** distinguish synthetic tests, engineering smoke
  tests, exploratory experiments, and frozen confirmatory experiments.

Issue #9 adds the file-based provenance boundary in `artifacts.py`: future package
stages write separate outputs beneath a collision-safe run directory, while one
versioned manifest links them to configuration, code, dependencies, and applicable
resource identities. Other subpackages are still added only with real logic and
tests; empty placeholder modules remain intentionally absent.

Top-level modules hold cross-cutting application infrastructure (`cli`, `config`,
`doctor`, `artifacts`, and `tracked_files`). Research-domain logic is introduced
under its named package only when an issue adds working code and tests.
