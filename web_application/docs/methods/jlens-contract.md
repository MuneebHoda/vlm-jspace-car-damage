# J-Lens mathematical contract

This contract pins the estimator reproduced in issue #4. It follows Anthropic's
Apache-2.0 reference implementation at commit
[`581d398613e5602a5af361e1c34d3a92ea82ba8e`](https://github.com/anthropics/jacobian-lens/tree/581d398613e5602a5af361e1c34d3a92ea82ba8e)
and the paper's [Methods](https://transformer-circuits.pub/2026/workspace/#the-jacobian-lens).

## Mathematical target

For a prompt $p$, source residual $h_{\ell,t}\in\mathbb{R}^d$, and target
residual $z_{t'}\in\mathbb{R}^d$, the stored matrix has entries

\[
J^{(p)}_\ell[i,j]
= \frac{1}{|S_p|}\sum_{t\in S_p}
  \frac{\partial\sum_{t'\in S_p}z_{t',i}}
       {\partial h_{\ell,t,j}}.
\]

The causal graph makes terms with $t'<t$ zero, so each retained source position
sums its current and reachable future target effects. Target effects are summed,
not divided by their number. This is not an equally weighted average of all valid
source-target pairs.

The fitted matrix gives each accepted prompt one vote:

\[
J_\ell = \frac{1}{N}\sum_{p=1}^{N}J^{(p)}_\ell.
\]

Thus positions are averaged within each prompt before contexts are averaged;
unequal prompt lengths do not receive weights proportional to their position
counts. Longer prompts can still have larger per-source values because a source
can reach more future targets.

## Source hook

Layer index `l` means the output of transformer block `l`: the post-block residual
passed into block `l + 1`. The earliest requested source hook is made a gradient
root after that block. Computation before it is deliberately absent from the
retained graph.

## Target hook

The upstream default `target_layer=None` resolves to block `n_layers - 1`, the
post-final-block residual before final normalization. A penultimate experiment
uses `target_layer=n_layers - 2`; it is a separate configuration that explicitly
omits the final transformer block from the Jacobian transport. Results from those
targets are not interchangeable.

## Tensor shapes and matrix orientation

Captured activations have shape `[batch, sequence, d_model]`. A full positional
Jacobian has conceptual axes
`[target_position, target_dimension, source_position, source_dimension]`.
The reduced matrix is `[target_dimension, source_dimension]`.

For mathematical column vectors, transport is `J @ h`. PyTorch stores residuals
as row vectors, so the equivalent operation is `h @ J.T`. The asymmetric toy
test fails if this transpose convention is reversed.

## Causal target positions

One one-hot cotangent for target coordinate `i` is injected at every valid target
position simultaneously. Backpropagation sums their VJPs. Causal masking—not a
manually constructed triangular gradient mask—ensures a later source position has
zero derivative on an earlier target position.

## Position aggregation

The pinned implementation's `valid_position_mask` excludes `skip_first` leading
positions and the final prompt position, which has no within-prompt next-token
target. The same valid mask selects target cotangent positions and source positions
for the mean. The default `skip_first=16` is a reference heuristic for early
attention-sink behavior and must be recorded when changed.

## Context aggregation

`fit` computes one position-reduced matrix per prompt, skips prompts with no valid
positions, sums successful matrices, and divides by the number of successful
prompts. It does not pool all tokens across the corpus before dividing. The paper
discusses median/outlier variants, but the pinned open implementation uses an
elementwise arithmetic mean without outlier rejection.

## Padding and skipped positions

The reference fits one prompt at a time and only replicates that same tokenized
sequence across `dim_batch`, so it introduces no padding. Its protocol passes only
`input_ids`, not an attention mask. Any future genuinely padded batch adapter must
apply both the model attention mask and the explicit valid-position mask; padding
must never enter source means or target cotangents.

## `dim_batch`

For width `d`, upstream replicates the prompt `dim_batch` times. Batch element `b`
receives the one-hot cotangent for output dimension `dim_start + b`, producing that
row of `J` in the same backward pass. The cost is
`ceil(d / dim_batch)` backward passes, and the last pass uses only the remaining
dimensions. `dim_batch` changes memory and batching, not the mathematical result.

The independent verifier uses PyTorch's batched-VJP axis rather than replicating
the prompt. Tests cover `dim_batch=1`, `2`, a batch wider than the toy dimension,
and the final partial batch. Direct upstream output agrees with the independently
derived analytic matrix to absolute tolerance `1e-6`.

## Parameter freezing and activation gradients

The Hugging Face adapter calls `eval()` and sets every parameter's
`requires_grad=False`; J-Lens fitting is not parameter training. The earliest
captured source residual still gets `requires_grad=True`, and downstream captured
residuals retain its graph. A detached source or target is an error.

Upstream's context manager removes hook handles but leaves captured tensors on its
recorder object. Our thin `capture_activations` adapter additionally clears that
dictionary in `finally`, including after exceptions, so a retained recorder cannot
retain an unrelated computation graph.

## Final normalization

The Jacobian target is a pre-normalization residual. Normalization is not included
in `J`. Readout applies exactly one model final norm after transport. For the
penultimate-target variant, applying that norm and the unembedding directly is an
explicit approximation that skips the final transformer block; code must label it
as penultimate rather than silently presenting it as the final-target estimator.

## Unembedding and readout

Readout is

\[
\operatorname{softmax}(W_U\,\operatorname{norm}(J_\ell h_{\ell,t})).
\]

Upstream's HF adapter applies the model final norm, LM head, and configured final
logit soft-capping. An ordinary logit lens uses the same norm/unembedding with
`J=I`. These scores are readouts, not calibrated claims about model reasoning.

## Numerical tolerances

The toy uses float64. Analytic, explicit-autograd, and batched-VJP matrices use
PyTorch's float64 closeness defaults; causal forbidden blocks are exactly zero.
Central differences are checked at epsilon `1e-3`, `1e-5`, and `1e-7` with
`rtol=atol=1e-7`. Larger epsilon increases truncation error for nonlinear maps;
smaller epsilon increases cancellation/roundoff. The direct upstream comparison
uses its float32 output with `rtol=0`, `atol=1e-6`. Nonfinite inputs or gradients
are rejected.

## Differences from upstream

- `reference.py` is an independent contract verifier, not a fork of fitting.py.
  Its batched VJP uses `is_grads_batched=True`; upstream replicates inputs across
  the ordinary batch axis. Both produce the same toy matrix.
- Our capture adapter clears retained activation references after removing hooks.
- No upstream source was edited. No local source patch was required.
- The paper's compact expectation notation can look like an equal pair average;
  this project follows the pinned code and pseudocode: sum target VJPs, then mean
  source positions, then mean prompts.

## Small-model reproduction

The bounded integration run uses
[`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
at immutable revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. The checkpoint is
Apache-2.0, public, Llama-layout compatible with the upstream HF adapter, and has
30 blocks with residual width 576. This is engineering reproduction evidence,
not a semantic model-quality result.

Two project-authored prompts fit the layer-28 to layer-29 Jacobian, using
`dim_batch=16`, `skip_first=4`, float32, and CPU. Two different project-authored
prompts are held out for evaluation. At each held-out prompt's final input token,
our wrapper computes ordinary logit-lens, J-Lens, and final-model vocabulary
logits from the same captured state. All three full 49,152-coordinate tensors
match the pinned upstream `JacobianLens.apply` output with maximum absolute error
`0.0` (declared tolerance `1e-5`); a saved float32 lens also reloads with error
`0.0`. Identical native forwards with and without observer hooks also match at
`0.0`. The cached CPU run took 3.54 seconds total and peaked at 1,035,173,888
bytes of process RSS; GPU memory is not applicable.

The fixed corpus/settings live in `configs/jlens-text-reference.json`. Reviewed,
path-free top-five readouts and hashes are in
`web_application/experiment_results/jlens-text-reference.json`. Local manifests, checkpoints, and downloaded
weights remain ignored. No upstream patch or compatibility override was needed.

Run from the repository root with an ignored local environment:

```console
UV_PROJECT_ENVIRONMENT=venv uv sync --locked --extra cpu --group dev --group lens
venv/bin/python scripts/reproduce_jlens_text.py
```

## Reference environment and status

- Python: 3.11.15
- PyTorch: 2.14.0 locally; the lock selects the `+cpu` build on Linux/Windows
- Transformers: 5.17.0
- Installation: immutable Git dependency in the `lens` dependency group
- Upstream files audited: `jlens/fitting.py`, `hooks.py`, `protocol.py`, `hf.py`,
  `lens.py`, `tests/test_fitting.py`, and `tests/tiny.py`
- Upstream tests: 32 passed unchanged on CPU
- Project contract and readout tests: 16 passed on CPU

The upstream project declares itself unmaintained. The default package profile
does not include these research dependencies, load models, or perform network
access. The model-backed command is explicit and opt-in; imports remain offline.
