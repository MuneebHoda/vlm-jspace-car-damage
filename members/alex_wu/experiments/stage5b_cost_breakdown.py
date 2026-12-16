"""Stage 5b: rigorous cost breakdown. Replaces stage5_real_pruning_benchmark's
unpaired, wall-clock timing with a paired, CUDA-event-timed measurement,
splits GPU memory into weight vs activation components, and derives a
GPU-rental cost estimate -- at the same layer-34/72-neuron pruning scope as
stage5, with no change to what gets pruned. Runs on Colab; nothing
GPU-bound here runs locally.
"""

from __future__ import annotations

import gc
import json
import os
import random
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3f_corrected_neuron_attribution import (
    TARGET_TOKEN_SEQUENCES,
)
from members.alex_wu.experiments.stage5_real_pruning_benchmark import (
    HELD_OUT_PATH,
    LAYER,
    build_pruned_mlp,
    score_target_logprob,
)
from members.alex_wu.private.scratch_neuron_heatmap_demo import load_merged_neuron_lists
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)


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


def split_weight_and_activation_memory(
    weight_baseline_bytes: int, peak_bytes: int
) -> dict[str, int]:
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

    deltas = [pruned - full for full, pruned in zip(full_times_ms, pruned_times_ms, strict=True)]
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


def assign_pair_order(n: int, seed: int) -> list[bool]:
    """A seeded-random True/False per image for the paired-timing pass:
    True means "run the full condition first for this image", False means
    pruned first. A fixed A-then-B order would let any systematic
    first-vs-second-run bias (warmer host-side state, allocator reuse,
    thermal drift) masquerade as the pruning effect; randomizing per image
    cancels that out across the 90-image set instead of assuming it averages
    away on its own."""
    rng = random.Random(seed)
    return [rng.random() < 0.5 for _ in range(n)]


_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

RANDOM_SEED = 0  # seeds assign_pair_order's full-vs-pruned-first coin flip per image
REPEATED_TRIALS = (
    1  # per image, per condition, in the paired-timing pass; raise if Colab budget allows
)
WARMUP_TRIALS = 1  # throwaway full+pruned pair run before the paired-timing pass is recorded

GPU_HOURLY_RATE_USD = float(os.environ.get("STAGE5B_GPU_HOURLY_RATE_USD", "0") or 0)


def resolve_results_dir(default: Path) -> Path:
    """Mirrors stage5_real_pruning_benchmark.resolve_results_dir (redefined
    here per this project's own convention of each stage staying
    self-contained): `default`, unless the `STAGE5B_RESULTS_DIR`
    environment variable is set, in which case that path wins."""
    override = os.environ.get("STAGE5B_RESULTS_DIR")
    return Path(override) if override else default


RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage5b-cost-breakdown-summary.json"
)


def main() -> int:
    t_start = time.time()
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 5b cost breakdown")
    cardd_root = Path(config.paths.cardd_root)

    with HELD_OUT_PATH.open() as f:
        held_out: dict[str, list[str]] = json.load(f)
    pairs = [
        (true_cls, identity) for true_cls, identities in held_out.items() for identity in identities
    ]
    total_images = len(pairs)
    print(f"held-out set: {total_images} images across {len(held_out)} classes")

    split = load_cardd_split(config.paths.cardd_root, "validation")
    by_identity = {img.identity: img for img in split.images}
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    neuron_data = load_merged_neuron_lists()

    selected_union = sorted(
        {
            n
            for cls in TARGET_TOKEN_SEQUENCES
            for n in neuron_data.get(cls, {}).get(str(LAYER), {}).get("stable_neurons", [])
        }
    )
    print(f"selected union size: {len(selected_union)}")

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    cuda_available = torch.cuda.is_available()
    full_param_count = sum(p.numel() for p in model.parameters())

    def score_all_classes(prepared: object) -> None:
        for _cls, tok_ids in TARGET_TOKEN_SEQUENCES.items():
            score_target_logprob(model, prepared, tok_ids, device)

    def prepare_image(identity: str) -> object:
        image_info = by_identity[identity]
        image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
        return prepare_qwen_input(processor, model.config, prompt, image=image)

    def run_memory_pass(weight_baseline: int, label: str) -> list[int]:
        activation_bytes: list[int] = []
        for index, (_true_cls, identity) in enumerate(pairs):
            prepared = prepare_image(identity)
            if cuda_available:
                torch.cuda.reset_peak_memory_stats()
            score_all_classes(prepared)
            peak = torch.cuda.max_memory_allocated() if cuda_available else weight_baseline
            activation_bytes.append(
                split_weight_and_activation_memory(weight_baseline, peak)["activation_bytes"]
            )
            if (index + 1) % 10 == 0:
                print(f"  {label} memory pass: {index + 1}/{total_images} images done")
        return activation_bytes

    def timed_block(mlp: torch.nn.Module, prepared: object) -> float:
        architecture.decoder_blocks[LAYER].mlp = mlp
        if cuda_available:
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            score_all_classes(prepared)
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end)
        t0 = time.perf_counter()
        score_all_classes(prepared)
        return (time.perf_counter() - t0) * 1000.0

    def write_partial(stage: str, payload: dict[str, object]) -> None:
        """Accumulates progress across stages into one partial JSON, the
        same way stage5's write_partial does -- a Colab disconnect (a real
        risk given Alex's current GPU-quota situation) during a later
        stage must not erase an earlier stage's completed results."""
        partial_results[stage] = payload
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w") as f:
            json.dump({"_partial": True, "stages": partial_results}, f, indent=2, sort_keys=True)

    partial_results: dict[str, object] = {}

    # A single warmup forward pass before EITHER memory baseline is read,
    # so both weight_baseline_full and weight_baseline_pruned are read
    # after the same one-time allocator/cuBLAS-workspace initialization
    # has already happened -- otherwise weight_baseline_pruned (read after
    # hundreds of forward passes) would include that workspace while
    # weight_baseline_full (read before any forward pass) would not, biasing
    # measured_weight_bytes_saved low.
    warmup_prepared = prepare_image(pairs[0][1])
    score_all_classes(warmup_prepared)

    # Full-memory pass: weight_baseline_full is read before pruned_mlp
    # exists anywhere, so it reflects only the unpruned model's weights.
    if cuda_available:
        gc.collect()
        torch.cuda.empty_cache()
    weight_baseline_full = torch.cuda.memory_allocated() if cuda_available else 0
    print(f"weight_baseline_full = {weight_baseline_full} bytes (read before pruned_mlp exists)")
    print("##### running pass: full-memory #####")
    activation_bytes_full = run_memory_pass(weight_baseline_full, "full")
    write_partial(
        "full_memory",
        {"weight_bytes": weight_baseline_full, "n_images": len(activation_bytes_full)},
    )

    # Both MLP variants now coexist deliberately, for the paired-timing
    # pass below -- the full-memory pass above already finished using a
    # clean, single-module state, so this does not contaminate it.
    original_mlp = architecture.decoder_blocks[LAYER].mlp
    pruned_mlp = build_pruned_mlp(original_mlp, selected_union)

    print("##### running pass: paired-timing #####")
    full_times_ms: list[float] = []
    pruned_times_ms: list[float] = []
    pair_order = assign_pair_order(total_images, RANDOM_SEED)

    for _ in range(WARMUP_TRIALS):
        timed_block(original_mlp, warmup_prepared)
        timed_block(pruned_mlp, warmup_prepared)

    for index, (_true_cls, identity) in enumerate(pairs):
        prepared = prepare_image(identity)
        full_first = pair_order[index]
        for _trial in range(REPEATED_TRIALS):
            if full_first:
                full_times_ms.append(timed_block(original_mlp, prepared))
                pruned_times_ms.append(timed_block(pruned_mlp, prepared))
            else:
                pruned_times_ms.append(timed_block(pruned_mlp, prepared))
                full_times_ms.append(timed_block(original_mlp, prepared))
        if (index + 1) % 10 == 0:
            print(f"  paired-timing pass: {index + 1}/{total_images} images done")
            write_partial(
                "paired_timing_in_progress",
                {
                    "images_so_far": index + 1,
                    "full_times_ms": full_times_ms,
                    "pruned_times_ms": pruned_times_ms,
                },
            )

    paired_timing = paired_timing_deltas(full_times_ms, pruned_times_ms)
    write_partial("paired_timing", paired_timing)

    # Free original_mlp entirely before measuring the pruned condition's
    # memory baseline -- a stray live reference here would inflate
    # weight_baseline_pruned the same way a prior review caught in stage5.
    architecture.decoder_blocks[LAYER].mlp = pruned_mlp
    del original_mlp
    if cuda_available:
        gc.collect()
        torch.cuda.empty_cache()
    print("original_mlp deleted, cache emptied")
    pruned_param_count = sum(p.numel() for p in model.parameters())

    weight_baseline_pruned = torch.cuda.memory_allocated() if cuda_available else 0
    print(
        f"weight_baseline_pruned = {weight_baseline_pruned} bytes (read after original_mlp freed)"
    )
    print("##### running pass: pruned-memory #####")
    activation_bytes_pruned = run_memory_pass(weight_baseline_pruned, "pruned")
    write_partial(
        "pruned_memory",
        {"weight_bytes": weight_baseline_pruned, "n_images": len(activation_bytes_pruned)},
    )

    measured_weight_bytes_saved = weight_baseline_full - weight_baseline_pruned
    theoretical_weight_bytes_saved = compute_weight_memory_bytes(
        full_param_count - pruned_param_count, dtype
    )

    def summarize_activation(values: list[int]) -> dict[str, float]:
        return {"mean": sum(values) / len(values), "max": max(values), "n": len(values)}

    summary: dict[str, object] = {
        "memory": {
            "full": {
                "weight_bytes": weight_baseline_full,
                "activation_bytes": summarize_activation(activation_bytes_full),
            },
            "pruned": {
                "weight_bytes": weight_baseline_pruned,
                "activation_bytes": summarize_activation(activation_bytes_pruned),
            },
        },
        "weight_bytes_saved": {
            "measured": measured_weight_bytes_saved,
            "theoretical": theoretical_weight_bytes_saved,
        },
        "paired_timing_ms": paired_timing,
        "pair_order_full_first": pair_order,
    }

    if GPU_HOURLY_RATE_USD > 0:
        full_mean_seconds = (sum(full_times_ms) / len(full_times_ms)) / 1000.0
        pruned_mean_seconds = (sum(pruned_times_ms) / len(pruned_times_ms)) / 1000.0
        cost_full = estimate_cost_usd(full_mean_seconds, GPU_HOURLY_RATE_USD)
        cost_pruned = estimate_cost_usd(pruned_mean_seconds, GPU_HOURLY_RATE_USD)
        summary["cost_estimate"] = {
            "gpu_hourly_rate_usd": GPU_HOURLY_RATE_USD,
            "full_usd_per_request": cost_full,
            "pruned_usd_per_request": cost_pruned,
            "savings_usd_per_request": cost_full - cost_pruned,
        }
    else:
        print(
            "cost estimate skipped: set STAGE5B_GPU_HOURLY_RATE_USD to an actual "
            "GPU rental rate (USD/hour) before citing a cost figure"
        )

    summary["_meta"] = {
        "n_images": total_images,
        "repeated_trials": REPEATED_TRIALS,
        "random_seed": RANDOM_SEED,
        "selected_union_size": len(selected_union),
        "cuda_available": cuda_available,
        "total_wall_clock_seconds": time.time() - t_start,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
