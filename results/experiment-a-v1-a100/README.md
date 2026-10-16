# Experiment A v1: A100 pilot

The user authorized a single-GPU A100 pilot on October 16, 2026. A four-hour
CHI@UC reservation succeeded; one full 80 GB A100 is assigned to the execution
queue on the reserved four-GPU host. Host boot, resource verification and the
23-cell numerical/benchmark gate precede any scientific interpretation.

Status: the real 7B **23-cell engineering gate passed** and training-only baseline
eligibility screening is running. No behavioral restoration result is claimed yet.

The [engineering artifact](engineering-2026-10-16.json) records zero no-op/zero
answer-likelihood and next-logit error, identical generated tokens in all 14
parity comparisons, and exact clean next logits after final-block replacement.
The benchmark averaged **3.45945 seconds per cell**, with peak VRAM
**16,787,061,760 bytes (15.63 GiB)**. All native replacements and model-derived
RoPE alignment passed. These are numerical checks, not label-recovery results.

The first startup stopped before model inference because the Hugging Face cache
was missing README/.gitattributes metadata after a filtered download. Its private
failure log and archive are retained. Completing the full snapshot at the same
pinned revision allowed the identical source/config run to resume; no model
weights, scientific settings or tolerances were changed.

The [hardware amendment](../../docs/experiment-a-v1-a100.md) preserves the frozen
model, data, selection, scoring and numerical checks. Private records remain
outside Git. Safe completed/partial aggregates will be added after execution;
untested conditions will remain explicit. The earlier H100 results are unchanged.
