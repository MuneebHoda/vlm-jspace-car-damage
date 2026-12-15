"""A6 block-0 to final-block transport, benchmarked before a bounded full fit."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor

from .experiments import REVISION
from .models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from .models.qwen_vl import PreparedQwenInput


@contextmanager
def _deterministic_gradients(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def transport_rows(
    runtime: Any,
    prepared: PreparedQwenInput,
    dimensions: Sequence[int],
    *,
    skip_first: int = 16,
    check: Callable[[], None] = lambda: None,
    deterministic_backward: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    """Sum target cotangents, then average valid source positions; no final norm in J."""
    if any(p.requires_grad for p in runtime.model.parameters()):
        raise ValueError("transport requires frozen model parameters")
    length = prepared.model_inputs["input_ids"].shape[1]
    if length <= skip_first + 1 or not dimensions or len(set(dimensions)) != len(dimensions):
        raise ValueError("invalid transport positions or dimensions")
    if not bool(prepared.model_inputs["attention_mask"].eq(1).all()):
        raise ValueError("unpadded single-prefix transport required")
    target_layer = len(runtime.architecture.decoder_blocks) - 1
    started = time.perf_counter()
    if runtime.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runtime.device)
    specs = [ResidualHookSpec("source", 0), ResidualHookSpec("target", target_layer)]
    with (
        _deterministic_gradients(deterministic_backward),
        torch.enable_grad(),
        scoped_decoder_residual_hooks(
            runtime.architecture.decoder_blocks, specs, mode="gradient", gradient_root_layer=0
        ) as trace,
    ):
        check()
        # The base multimodal model omits the expensive, irrelevant vocabulary head.
        runtime.model.model(**prepared.on(runtime.device), use_cache=False, return_dict=True)
        source, target = trace.activations["source"], trace.activations["target"]
        if source.shape != target.shape or source.shape[0] != 1:
            raise ValueError("transport requires matching [1, prefix, hidden] residuals")
        if min(dimensions) < 0 or max(dimensions) >= source.shape[-1]:
            raise ValueError("target dimension outside hidden width")
        rows = []
        for i, dimension in enumerate(dimensions):
            check()
            grad = torch.autograd.grad(
                target[0, skip_first:-1, dimension].sum(),
                source,
                retain_graph=i + 1 < len(dimensions),
            )[0]
            row = grad[0, skip_first:-1].double().mean(dim=0).float().cpu()
            if not bool(torch.isfinite(row).all()):
                raise ValueError("nonfinite Jacobian row")
            rows.append(row)
        if runtime.device.type == "cuda":
            torch.cuda.synchronize(runtime.device)
    elapsed = time.perf_counter() - started
    return torch.stack(rows), {
        "seconds": elapsed,
        "rows": len(dimensions),
        "valid_positions": length - skip_first - 1,
        "prefix_length": length,
        "deterministic_backward": deterministic_backward,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(runtime.device)
        if runtime.device.type == "cuda"
        else None,
    }


def compatible(metadata: dict[str, Any], width: int) -> None:
    expected = {
        "revision": REVISION,
        "source_layer": 0,
        "target_layer": 27,
        "orientation": "target_by_source",
        "position_rule": "skip16_exclude_final_same_mask_sum_targets_mean_sources",
        "context_rule": "equal_clean_prompt_mean",
        "final_norm_in_jacobian": False,
        "width": width,
        "complete": True,
    }
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible block-0 J-Space transport; late J100 is not reusable")


def fit_transport(
    runtime: Any,
    contexts: Sequence[PreparedQwenInput],
    *,
    cap_seconds: float,
    check: Callable[[], None],
    remaining: Callable[[], float],
    width: int = 3584,
    approved_cap_seconds: int = 1200,
    save_context: Callable[[int, Tensor], None] | None = None,
    deterministic_backward: bool = False,
    save_probe: Callable[[Tensor], None] | None = None,
) -> tuple[Tensor | None, dict[str, Any]]:
    """Four context probes, then all dimensions only if buffered time and memory admit."""
    if (
        len(contexts) != 4
        or width != 3584
        or approved_cap_seconds not in (1200, 2700)
        or not 0 < cap_seconds <= approved_cap_seconds
    ):
        raise ValueError("A6 requires four contexts and its separately authorized fitting cap")
    benchmarks = []
    probes = []
    replays = []
    probe_started = time.monotonic()

    def probe_check() -> None:
        check()
        if time.monotonic() - probe_started > 300:
            raise TimeoutError("five-minute feasibility probe cap")

    try:
        for context in contexts:
            probe, record = transport_rows(
                runtime,
                context,
                [0, 1, 2, 3],
                check=probe_check,
                deterministic_backward=deterministic_backward,
            )
            probes.append(probe)
            benchmarks.append(record)
            if deterministic_backward:
                replay, _ = transport_rows(
                    runtime,
                    context,
                    [0, 1, 2, 3],
                    check=probe_check,
                    deterministic_backward=True,
                )
                replays.append(replay)
    except TimeoutError:
        return None, {
            "status": "blocked",
            "reason": "feasibility_probe_time_cap",
            "benchmark": benchmarks,
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, {
            "status": "blocked",
            "reason": "block0_gradient_graph_oom",
            "benchmark": benchmarks,
        }
    if save_probe is not None:
        save_probe(torch.stack([torch.stack(probes), torch.stack(replays or probes)]))
    if replays and not torch.allclose(torch.stack(probes), torch.stack(replays), rtol=0, atol=1e-6):
        raise ValueError("deterministic gradient probes are not reproducible before full fitting")
    forecast = sum(r["seconds"] / r["rows"] * width for r in benchmarks) * 1.25
    if forecast > cap_seconds or forecast > remaining():
        return None, {
            "status": "blocked",
            "reason": "buffered_full_jacobian_forecast_exceeds_cap",
            "forecast_seconds": forecast,
            "benchmark": benchmarks,
        }
    started = time.monotonic()

    def bounded() -> None:
        check()
        if time.monotonic() - started > cap_seconds:
            raise TimeoutError("full block-0 fit reached predeclared cap")

    average = torch.zeros(width, width, dtype=torch.float32)
    full_measurements = []
    try:
        for index, context in enumerate(contexts):
            rows, measured = transport_rows(
                runtime,
                context,
                list(range(width)),
                check=bounded,
                deterministic_backward=deterministic_backward,
            )
            full_measurements.append(measured)
            average += rows / len(contexts)
            if save_context is not None:
                save_context(index, rows)
    except (TimeoutError, torch.cuda.OutOfMemoryError) as exc:
        torch.cuda.empty_cache()
        return None, {
            "status": "blocked",
            "reason": type(exc).__name__,
            "partial_transport_discarded": True,
            "benchmark": benchmarks,
        }
    probe_mean = torch.zeros_like(average[:4])
    for probe in probes:
        probe_mean += probe / len(probes)
    metadata = {
        "revision": REVISION,
        "source_layer": 0,
        "target_layer": 27,
        "orientation": "target_by_source",
        "position_rule": "skip16_exclude_final_same_mask_sum_targets_mean_sources",
        "context_rule": "equal_clean_prompt_mean",
        "final_norm_in_jacobian": False,
        "width": width,
        "complete": True,
        "fit_contexts": 4,
        "full_fit_context_measurements": full_measurements,
        "gradient_dtype": "native_BF16; positional/context accumulation_float32_or_float64",
        "seconds": time.monotonic() - started,
        "forecast_seconds": forecast,
        "benchmark": benchmarks,
        "status": "fitted",
        "fit_cap_seconds": cap_seconds,
        "deterministic_backward": deterministic_backward,
        "immediate_probe_replay_max_abs_error": float(
            (torch.stack(probes) - torch.stack(replays or probes)).abs().max()
        ),
        "probe_replay_max_abs_error": float((average[:4] - probe_mean).abs().max()),
        "limitation": "four image-prompt contexts; no J100 precision or corpus-size equivalence",
    }
    if not torch.allclose(average[:4], probe_mean, rtol=0, atol=1e-6):
        raise ValueError("full transport does not reproduce the independent probe rows")
    compatible(metadata, width)
    return average, metadata
