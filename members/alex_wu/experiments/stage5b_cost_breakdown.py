"""Stage 5b: rigorous cost breakdown. Replaces stage5_real_pruning_benchmark's
unpaired, wall-clock timing with a paired, CUDA-event-timed measurement,
splits GPU memory into weight vs activation components, and derives a
GPU-rental cost estimate -- at the same layer-34/72-neuron pruning scope as
stage5, with no change to what gets pruned. Runs on Colab; nothing
GPU-bound here runs locally.
"""

from __future__ import annotations

from collections.abc import Sequence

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


def split_weight_and_activation_memory(weight_baseline_bytes: int, peak_bytes: int) -> dict[str, int]:
    """Splits a measured GPU memory peak into the weight-only baseline
    (read before any forward pass in that condition) and the activation
    memory a forward pass added on top of it. Raises ValueError if
    `peak_bytes < weight_baseline_bytes`, since that is not a valid
    result -- it means the baseline was read at the wrong point in the
    measurement sequence (see stage5b's main() for the required
    ordering)."""
    if peak_bytes < weight_baseline_bytes:
        raise ValueError(
            f"peak_bytes ({peak_bytes}) is below weight_baseline_bytes "
            f"({weight_baseline_bytes}) -- the baseline was read at the wrong point"
        )
    return {
        "weight_bytes": weight_baseline_bytes,
        "activation_bytes": peak_bytes - weight_baseline_bytes,
    }


def paired_timing_deltas(
    full_times_ms: Sequence[float], pruned_times_ms: Sequence[float]
) -> dict[str, float]:
    """Per-index deltas (`pruned - full`) between two equal-length,
    paired timing series, summarized as the population mean/std of the
    deltas, their standard error, and `delta_over_se` (the signal, in
    units of noise). Raises ValueError if the two series have different
    lengths or are empty -- a misaligned pair would otherwise silently
    corrupt every delta."""
    if len(full_times_ms) != len(pruned_times_ms):
        raise ValueError(
            f"full_times_ms has {len(full_times_ms)} entries, "
            f"pruned_times_ms has {len(pruned_times_ms)} -- they must be paired 1:1"
        )
    n = len(full_times_ms)
    if n == 0:
        raise ValueError("full_times_ms/pruned_times_ms must not be empty")

    deltas = [pruned - full for full, pruned in zip(full_times_ms, pruned_times_ms)]
    mean_delta = sum(deltas) / n
    variance = sum((d - mean_delta) ** 2 for d in deltas) / n
    std_delta = variance**0.5
    se_delta = std_delta / (n**0.5)

    return {
        "mean_delta_ms": mean_delta,
        "std_delta_ms": std_delta,
        "se_delta_ms": se_delta,
        "delta_over_se": mean_delta / se_delta,
        "n": n,
    }
