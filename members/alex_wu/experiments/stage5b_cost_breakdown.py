"""Stage 5b: rigorous cost breakdown. Replaces stage5_real_pruning_benchmark's
unpaired, wall-clock timing with a paired, CUDA-event-timed measurement,
splits GPU memory into weight vs activation components, and derives a
GPU-rental cost estimate -- at the same layer-34/72-neuron pruning scope as
stage5, with no change to what gets pruned. Runs on Colab; nothing
GPU-bound here runs locally.
"""

from __future__ import annotations

import torch


def compute_weight_memory_bytes(num_params_removed: int, dtype: torch.dtype) -> int:
    """Theoretical weight-memory savings from removing `num_params_removed`
    parameters at `dtype`. Cross-checked in stage5b's main() against the
    actually-measured GPU memory delta between the full and pruned
    conditions -- the two numbers should be close, not identical."""
    return num_params_removed * torch.empty(0, dtype=dtype).element_size()


def estimate_cost_usd(latency_seconds: float, gpu_hourly_rate_usd: float) -> float:
    """Dollar cost of one request taking `latency_seconds` on a GPU rented
    at `gpu_hourly_rate_usd` per hour. Pure arithmetic; `gpu_hourly_rate_usd`
    is never asserted as fact by this module -- see stage5b's main() for
    how it is sourced (an environment variable Alex must set herself)."""
    return (latency_seconds / 3600.0) * gpu_hourly_rate_usd
