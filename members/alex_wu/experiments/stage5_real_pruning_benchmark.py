"""Stage 5: real pruning benchmark. Replaces this project's theoretical
~1.9% parameter-savings estimate with real, measured numbers: actually
shrinks layer 34's MLP down to the 72 stage3f-selected neurons (not zeroed,
as pruning_validation_v2 does), then measures real parameter count,
inference wall-clock time, and peak GPU memory for the full model versus
this actually-pruned model, on the same 90-image held-out set
pruning_validation_v2 uses. Runs on Colab; nothing GPU-bound here runs
locally.
"""

from __future__ import annotations

import gc
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage2e_multi_token_target import extend_prepared_input
from members.alex_wu.experiments.stage3f_corrected_neuron_attribution import (
    TARGET_TOKEN_SEQUENCES,
)
from members.alex_wu.private.scratch_neuron_heatmap_demo import load_merged_neuron_lists
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inference_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

_REQUIRED_MLP_ATTRS = ("gate_proj", "up_proj", "down_proj", "act_fn")


def resize_linear_rows(linear: nn.Linear, keep_indices: Sequence[int]) -> nn.Linear:
    """A NEW nn.Linear with out_features = len(keep_indices), in_features
    unchanged -- weight (and bias, if present) rows at keep_indices, in the
    given order, cloned from `linear`. Same dtype/device as `linear`."""
    weight = linear.weight[list(keep_indices), :].clone()
    resized = nn.Linear(linear.in_features, len(keep_indices), bias=linear.bias is not None).to(
        device=linear.weight.device, dtype=linear.weight.dtype
    )
    with torch.no_grad():
        resized.weight.copy_(weight)
        if linear.bias is not None:
            resized.bias.copy_(linear.bias[list(keep_indices)].clone())
    return resized


def resize_linear_cols(linear: nn.Linear, keep_indices: Sequence[int]) -> nn.Linear:
    """A NEW nn.Linear with in_features = len(keep_indices), out_features
    unchanged -- weight columns at keep_indices, in the given order, cloned
    from `linear`. Bias copied unchanged if present (bias is per-output-row,
    unaffected by which input columns are kept)."""
    weight = linear.weight[:, list(keep_indices)].clone()
    resized = nn.Linear(len(keep_indices), linear.out_features, bias=linear.bias is not None).to(
        device=linear.weight.device, dtype=linear.weight.dtype
    )
    with torch.no_grad():
        resized.weight.copy_(weight)
        if linear.bias is not None:
            resized.bias.copy_(linear.bias.clone())
    return resized


class PrunedQwenMLP(nn.Module):
    """Same computation as transformers' Qwen2MLP.forward, over resized
    gate_proj/up_proj/down_proj."""

    def __init__(
        self, gate_proj: nn.Linear, up_proj: nn.Linear, down_proj: nn.Linear, act_fn: nn.Module
    ):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def build_pruned_mlp(mlp: nn.Module, keep_indices: Sequence[int]) -> nn.Module:
    """A real, smaller replacement for `mlp`'s computation: gate_proj and
    up_proj keep only `keep_indices`' output rows, down_proj keeps only the
    matching input columns. Raises AttributeError if `mlp` is missing any
    of gate_proj/up_proj/down_proj/act_fn."""
    for name in _REQUIRED_MLP_ATTRS:
        if not hasattr(mlp, name):
            raise AttributeError(f"mlp is missing required attribute {name!r}")
    return PrunedQwenMLP(
        resize_linear_rows(mlp.gate_proj, keep_indices),
        resize_linear_rows(mlp.up_proj, keep_indices),
        resize_linear_cols(mlp.down_proj, keep_indices),
        mlp.act_fn,
    )


# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, redefined here per
# this project's own underscore-import convention).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

LAYER = 34
RANDOM_SEED = 0
WARMUP_IMAGES = 1


def score_target_logprob(
    model: nn.Module, prepared: object, target_token_ids: Sequence[int], device: torch.device
) -> float:
    """Joint log-probability of `target_token_ids` as the next tokens after
    `prepared`, via a real forward pass (no hook) -- the scoring tail of
    stage3e_two_word_neuron_attribution.joint_ablate_neurons_logprob,
    without the activation-zeroing hook that function bundles in, since
    this stage's model is already smaller by construction, not hooked."""
    extended = extend_prepared_input(prepared, target_token_ids)
    teacher_forcing_start = int(prepared.model_inputs["input_ids"].shape[1]) - 1
    logits = inference_logits(model, extended, device=device)
    log_probability = 0.0
    for offset, token_id in enumerate(target_token_ids):
        position_logits = logits[0, teacher_forcing_start + offset].float()
        log_probability += float(F.log_softmax(position_logits, dim=-1)[token_id].item())
    return log_probability


def resolve_results_dir(default: Path) -> Path:
    """Mirrors stage4a_damage_localization.resolve_results_dir (redefined
    here per this project's own convention of each stage staying
    self-contained): `default`, unless the `STAGE5_RESULTS_DIR`
    environment variable is set, in which case that path wins."""
    override = os.environ.get("STAGE5_RESULTS_DIR")
    return Path(override) if override else default


RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage5-real-pruning-benchmark-summary.json"
)
HELD_OUT_PATH = Path(__file__).parent.parent / "private" / "scratch_pruning_held_out_images.json"


def main() -> int:
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 5 real pruning benchmark")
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

    full_predictions: dict[str, str] = {}
    # Holds every condition's progress seen so far, written to RESULTS_PATH
    # on every partial save -- so a crash during "pruned" does not wipe out
    # "full"'s already-completed results (a fresh review caught that the
    # earlier version overwrote the whole file with only the CURRENT
    # condition's progress).
    partial_results: dict[str, object] = {}

    def write_partial(condition_name: str, per_image_so_far: list[dict]) -> None:
        partial_results[condition_name] = {"per_image": per_image_so_far}
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w") as f:
            json.dump({"_partial": True, "conditions": partial_results}, f, indent=2)

    def run_condition(condition_name: str) -> dict:
        per_image: list[dict] = []
        t_loop_start = time.time()
        for index, (true_cls, identity) in enumerate(pairs):
            image_info = by_identity[identity]
            image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
            prepared = prepare_qwen_input(processor, model.config, prompt, image=image)

            if index < WARMUP_IMAGES:
                for tok_ids in TARGET_TOKEN_SEQUENCES.values():
                    score_target_logprob(model, prepared, tok_ids, device)

            if cuda_available:
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            logprobs = {
                cls: score_target_logprob(model, prepared, tok_ids, device)
                for cls, tok_ids in TARGET_TOKEN_SEQUENCES.items()
            }
            elapsed = time.perf_counter() - t0
            peak_memory = torch.cuda.max_memory_allocated() if cuda_available else None
            predicted = max(logprobs, key=lambda c: logprobs[c])

            if condition_name == "full":
                full_predictions[identity] = predicted

            per_image.append(
                {
                    "identity": identity,
                    "true_class": true_cls,
                    "predicted": predicted,
                    "correct": predicted == true_cls,
                    "agrees_with_full": (
                        None
                        if condition_name == "full"
                        else predicted == full_predictions[identity]
                    ),
                    "elapsed_seconds": elapsed,
                    "peak_memory_bytes": peak_memory,
                }
            )

            if (index + 1) % 10 == 0:
                elapsed_total = time.time() - t_loop_start
                avg = elapsed_total / (index + 1)
                eta = avg * (total_images - index - 1)
                print(
                    f"  {condition_name}: {index + 1}/{total_images} images done, "
                    f"{elapsed_total:.1f}s elapsed, ~{eta:.0f}s remaining"
                )
                write_partial(condition_name, per_image)

        times = [r["elapsed_seconds"] for r in per_image]
        mean_time = sum(times) / len(times)
        std_time = (sum((t - mean_time) ** 2 for t in times) / len(times)) ** 0.5
        memories = [r["peak_memory_bytes"] for r in per_image if r["peak_memory_bytes"] is not None]
        correct = [r["correct"] for r in per_image]
        per_class: dict[str, list[bool]] = {}
        for r in per_image:
            per_class.setdefault(r["true_class"], []).append(r["correct"])
        agreements = [r["agrees_with_full"] for r in per_image if r["agrees_with_full"] is not None]

        return {
            "per_image": per_image,
            "timing_seconds": {"mean": mean_time, "std": std_time, "n": len(times)},
            "gpu_memory_peak_bytes": (
                {"mean": sum(memories) / len(memories), "max": max(memories), "n": len(memories)}
                if memories
                else None
            ),
            "accuracy": {
                "overall": sum(correct) / len(correct),
                "per_class": {cls: sum(v) / len(v) for cls, v in per_class.items()},
            },
            "agreement_with_full": (sum(agreements) / len(agreements)) if agreements else None,
        }

    print("##### running condition: full #####")
    full_results = run_condition("full")
    write_partial("full", full_results["per_image"])

    # No separate `original_mlp` variable kept alive here: that kept the
    # full-size gate/up/down weights (roughly 135MB) referenced for the
    # rest of main(), so empty_cache() could never release them and the
    # "pruned" GPU-memory reading came out no smaller than "full"'s -- a
    # fresh review caught this. Assigning straight through means the old
    # module becomes unreferenced (its mlp attribute is overwritten in the
    # same expression) and gc.collect() can actually free it.
    architecture.decoder_blocks[LAYER].mlp = build_pruned_mlp(
        architecture.decoder_blocks[LAYER].mlp, selected_union
    )
    if cuda_available:
        gc.collect()
        torch.cuda.empty_cache()
    pruned_param_count = sum(p.numel() for p in model.parameters())

    print("##### running condition: pruned #####")
    pruned_results = run_condition("pruned")

    summary = {
        "parameter_counts": {
            "full": full_param_count,
            "pruned": pruned_param_count,
            "reduction_fraction": 1.0 - (pruned_param_count / full_param_count),
        },
        "timing_seconds": {
            "full": full_results["timing_seconds"],
            "pruned": pruned_results["timing_seconds"],
        },
        "gpu_memory_peak_bytes": {
            "full": full_results["gpu_memory_peak_bytes"],
            "pruned": pruned_results["gpu_memory_peak_bytes"],
        },
        "accuracy": {
            "full": full_results["accuracy"],
            "pruned": pruned_results["accuracy"],
        },
        "agreement_pruned_with_full": pruned_results["agreement_with_full"],
        "_meta": {
            "selected_union_size": len(selected_union),
            "random_seed": RANDOM_SEED,
            "same_process_sequential": True,
            "n_images": total_images,
            "cuda_available": cuda_available,
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"wrote {RESULTS_PATH}")
    print(
        f"parameter reduction: {summary['parameter_counts']['reduction_fraction']:.4%} "
        f"({full_param_count} -> {pruned_param_count})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
