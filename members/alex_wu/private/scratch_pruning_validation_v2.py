"""One-off validation v2 (not a project stage, no TDD needed): fixes two
flaws in scratch_pruning_validation.py's run. (1) equal-size groups: the
random comparison set is now a FRESH random draw of exactly the same size
as the selected union (72), drawn from the full pool of non-selected
neurons with a fixed seed -- not the raw control_neurons union, which
came out to 116 (unequal, a real confound in the prior run). (2) full
90-image held-out set (15/class), not a 30-image subsample.

Reuses joint_ablate_neurons_logprob (stage3e) unmodified: "keep only a
safety-margin set and zero everything else" = call it with
neuron_indices = the COMPLEMENT of the keep-set.

Held-out images (90 total, 15/class) are loaded from
scratch_pruning_held_out_images.json, already confirmed disjoint from the
3 images/class stage3f itself used to select/verify the neurons.

Usage:
    uv run python -m members.alex_wu.private.scratch_pruning_validation_v2
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3e_two_word_neuron_attribution import (
    joint_ablate_neurons_logprob,
)
from members.alex_wu.experiments.stage3f_corrected_neuron_attribution import (
    TARGET_TOKEN_SEQUENCES,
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

LAYER = 34
INTERMEDIATE_SIZE = 11008
RANDOM_SEED = 0  # fixed seed for the size-matched random draw, for reproducibility
HELD_OUT_PATH = Path(__file__).parent / "scratch_pruning_held_out_images.json"
RESULTS_PATH = (
    Path(__file__).parent.parent / "experiments" / "results" / "pruning_validation_v2_results.json"
)

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def main() -> int:
    t_start = time.time()
    config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running this validation")
    cardd_root = Path(config.paths.cardd_root)
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    neuron_data = load_merged_neuron_lists()
    split = load_cardd_split(config.paths.cardd_root, "validation")
    by_identity = {img.identity: img for img in split.images}

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    classes = list(TARGET_TOKEN_SEQUENCES.keys())

    selected_union: set[int] = set()
    for cls in classes:
        selected_union.update(
            neuron_data.get(cls, {}).get(str(LAYER), {}).get("stable_neurons", [])
        )

    # Fix 1: equal-size groups. Draw a FRESH random sample of exactly
    # len(selected_union) neurons from the full non-selected pool (fixed
    # seed, documented), instead of using the raw control_neurons union
    # (which came out to 116 in the prior run -- unequal to selected's 72,
    # a real confound since the random condition had more capacity).
    rng = random.Random(RANDOM_SEED)
    non_selected_pool = sorted(set(range(INTERMEDIATE_SIZE)) - selected_union)
    random_union = set(rng.sample(non_selected_pool, len(selected_union)))

    print(f"selected union size: {len(selected_union)}")
    print(
        f"random union size: {len(random_union)} (fresh draw, seed={RANDOM_SEED}, equal to selected)"
    )
    assert len(selected_union) == len(random_union), "group sizes must match"
    assert not (selected_union & random_union), "groups must not overlap"

    all_indices = set(range(INTERMEDIATE_SIZE))
    conditions = {
        "full": [],
        "selected_only": sorted(all_indices - selected_union),
        "random_only": sorted(all_indices - random_union),
    }

    with HELD_OUT_PATH.open() as f:
        held_out = json.load(f)
    # Fix 2: full 90-image set (15/class), not a 30-image subsample.
    total_images = sum(len(v) for v in held_out.values())
    print(f"held-out set: {total_images} images across {len(held_out)} classes")

    results: dict[str, dict] = {
        c: {"correct": 0, "agree_full": 0, "total": 0, "per_class": {}} for c in conditions
    }
    full_predictions: dict[str, str] = {}

    t_loop_start = time.time()
    n_images = 0
    for true_cls, identities in held_out.items():
        for identity in identities:
            n_images += 1
            image_info = by_identity[identity]
            pil_image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
            prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)

            for cond_name, neuron_indices in conditions.items():
                logprobs = {}
                for cls, tok_ids in TARGET_TOKEN_SEQUENCES.items():
                    logprobs[cls] = joint_ablate_neurons_logprob(
                        model,
                        prepared,
                        architecture,
                        layer=LAYER,
                        neuron_indices=neuron_indices,
                        target_token_ids=tok_ids,
                        device=device,
                    )
                predicted = max(logprobs, key=lambda c: logprobs[c])

                r = results[cond_name]
                r["total"] += 1
                if predicted == true_cls:
                    r["correct"] += 1
                r["per_class"].setdefault(true_cls, {"correct": 0, "total": 0})
                r["per_class"][true_cls]["total"] += 1
                if predicted == true_cls:
                    r["per_class"][true_cls]["correct"] += 1

                if cond_name == "full":
                    full_predictions[identity] = predicted
                else:
                    if predicted == full_predictions[identity]:
                        r["agree_full"] += 1

            if n_images % 10 == 0:
                elapsed = time.time() - t_loop_start
                avg = elapsed / n_images
                eta = avg * (total_images - n_images)
                print(
                    f"  {n_images}/{total_images} images done, {elapsed:.1f}s elapsed, "
                    f"~{eta:.0f}s remaining"
                )

    t_loop_end = time.time()

    summary = {}
    for cond_name, r in results.items():
        acc = r["correct"] / r["total"]
        agree = r["agree_full"] / r["total"] if cond_name != "full" else None
        per_class_acc = {cls: v["correct"] / v["total"] for cls, v in r["per_class"].items()}
        summary[cond_name] = {
            "accuracy": acc,
            "agreement_with_full": agree,
            "n": r["total"],
            "per_class_accuracy": per_class_acc,
        }
        print(f"\n{cond_name}: accuracy={acc:.3f} agreement_with_full={agree}")
        for cls, a in per_class_acc.items():
            print(f"  {cls}: {a:.3f}")

    summary["_meta"] = {
        "selected_union_size": len(selected_union),
        "random_union_size": len(random_union),
        "random_seed": RANDOM_SEED,
        "random_group_method": "fresh random sample from non-selected pool, size-matched to selected union",
        "n_images": n_images,
        "loop_wall_clock_seconds": t_loop_end - t_loop_start,
        "total_wall_clock_seconds": time.time() - t_start,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"\nwrote {RESULTS_PATH}")
    print(f"loop wall clock: {t_loop_end - t_loop_start:.1f}s, total: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
