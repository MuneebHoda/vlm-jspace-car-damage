"""Recon spike (not a project stage, no TDD needed): builds a real 6x6
confusion matrix for the UNTOUCHED model (no ablation at all) -- answers
the question raised in chat before chasing any neuron-level mechanism:
is there actually a systematic pattern of one damage class being
misjudged as a specific OTHER class, or is this not established yet?

scratch_pruning_validation_v2.py already computes a per-image prediction
for its "full" condition inside its loop (`predicted = max(logprobs, ...)`)
but only ever compares it to the ground truth for an accuracy count --
the actual wrong answer, when wrong, was never saved. This script is that
missing piece: same method (teacher-forced log-probability over all 6
classes' real token sequences, argmax -- NOT a generated string), same
held-out images, PLUS every prediction recorded, right or wrong, so a
confusion matrix can be built. Each record also keeps the full 6-class
logprobs dict (free -- it's already computed to pick the argmax), so a
later pass can tell a narrow misclassification from a landslide one
without re-running the model.

Also widens the sample past the original 90-image held-out set (15/class)
since this check needs no neuron selection or verification at all --
there is no leakage concern in testing the plain model on MORE images, so
it draws extra single-label-eligible images from train/validation/test
combined, on top of the original 15/class, to get a more solid read.
crack and lamp broken have the fewest single-label examples in the whole
dataset (89 and 104 total across all three splits, including the 15
already in the held-out set) -- EXTRA_PER_CLASS is capped by whatever is
actually available per class, so those two classes end up smaller than
the rest; the output records exactly how many were available vs sampled
per class.

Usage:
    uv run python -m members.alex_wu.private.scratch_confusion_matrix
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
from members.alex_wu.private.scratch_neuron_heatmap_demo import TARGET_TOKEN_SEQUENCES
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import Split, load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

LAYER = 34  # unused for ablation here (always neuron_indices=[]) but required by the shared call signature
EXTRA_PER_CLASS = 50  # on top of the 15/class already in the held-out set; capped by availability
RANDOM_SEED = 0
HELD_OUT_PATH = Path(__file__).parent / "scratch_pruning_held_out_images.json"
RESULTS_PATH = (
    Path(__file__).parent.parent / "experiments" / "results" / "confusion_matrix_results.json"
)
SPLITS: tuple[Split, ...] = ("train", "validation", "test")

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def main() -> int:
    t_start = time.time()
    config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running this probe")
    cardd_root = Path(config.paths.cardd_root)
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
    classes = list(TARGET_TOKEN_SEQUENCES.keys())

    with HELD_OUT_PATH.open() as f:
        held_out = json.load(f)

    # Pool every single-label-eligible image, across all three splits, by
    # class -- this check has no neuron-selection leakage concern, so
    # train/test images are fair game, unlike the neuron-verification work.
    by_identity: dict[str, object] = {}
    pool_by_class: dict[str, list[str]] = {c: [] for c in classes}
    for split_name in SPLITS:
        split = load_cardd_split(config.paths.cardd_root, split_name)
        for img in split.images:
            by_identity[img.identity] = img
            if img.eligible and len(img.labels) == 1 and img.labels[0] in pool_by_class:
                pool_by_class[img.labels[0]].append(img.identity)

    rng = random.Random(RANDOM_SEED)
    test_set: dict[str, list[str]] = {}
    availability: dict[str, dict[str, int]] = {}
    for cls in classes:
        held = held_out.get(cls, [])
        extra_pool = sorted(set(pool_by_class[cls]) - set(held))
        n_extra = min(EXTRA_PER_CLASS, len(extra_pool))
        extra = rng.sample(extra_pool, n_extra)
        test_set[cls] = held + extra
        availability[cls] = {
            "held_out": len(held),
            "extra_pool_available": len(extra_pool),
            "extra_sampled": n_extra,
            "total": len(held) + n_extra,
        }
        print(
            f"{cls}: {len(held)} held-out + {n_extra}/{len(extra_pool)} extra available = {len(held) + n_extra} total"
        )

    confusion: dict[str, dict[str, int]] = {t: {p: 0 for p in classes} for t in classes}
    records: list[dict] = []

    total_images = sum(len(v) for v in test_set.values())
    n_done = 0
    for true_cls, identities in test_set.items():
        for identity in identities:
            image_info = by_identity[identity]
            pil_image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
            prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)

            logprobs = {}
            for cls, tok_ids in TARGET_TOKEN_SEQUENCES.items():
                logprobs[cls] = joint_ablate_neurons_logprob(
                    model,
                    prepared,
                    architecture,
                    layer=LAYER,
                    neuron_indices=[],
                    target_token_ids=tok_ids,
                    device=device,
                )
            predicted = max(logprobs, key=lambda c: logprobs[c])

            confusion[true_cls][predicted] += 1
            records.append(
                {
                    "identity": identity,
                    "true_class": true_cls,
                    "predicted_class": predicted,
                    "logprobs": logprobs,
                }
            )

            n_done += 1
            if n_done % 20 == 0:
                elapsed = time.time() - t_start
                eta = elapsed / n_done * (total_images - n_done)
                print(
                    f"  {n_done}/{total_images} images done, {elapsed:.0f}s elapsed, ~{eta:.0f}s remaining"
                )
                RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
                with RESULTS_PATH.open("w") as f:
                    json.dump(
                        {
                            "_partial": True,
                            "confusion_matrix": confusion,
                            "records": records,
                            "availability": availability,
                        },
                        f,
                        indent=2,
                        sort_keys=True,
                    )

    per_class_accuracy = {
        cls: confusion[cls][cls] / sum(confusion[cls].values())
        if sum(confusion[cls].values())
        else None
        for cls in classes
    }
    overall_correct = sum(confusion[cls][cls] for cls in classes)
    overall_accuracy = overall_correct / total_images if total_images else None

    print("\nconfusion matrix (rows = true class, cols = predicted class):")
    header = "true\\pred".ljust(16) + "".join(c[:8].rjust(10) for c in classes)
    print(header)
    for t in classes:
        row = t.ljust(16) + "".join(str(confusion[t][p]).rjust(10) for p in classes)
        print(row)

    print("\nper-class accuracy:")
    for cls, acc in per_class_accuracy.items():
        print(f"  {cls}: {acc:.3f}" if acc is not None else f"  {cls}: n/a")
    print(
        f"overall accuracy: {overall_accuracy:.3f}"
        if overall_accuracy is not None
        else "overall accuracy: n/a"
    )

    summary = {
        "confusion_matrix": confusion,
        "records": records,
        "availability": availability,
        "per_class_accuracy": per_class_accuracy,
        "overall_accuracy": overall_accuracy,
        "_meta": {
            "method": "teacher-forced 6-way log-probability argmax, neuron_indices=[] (no ablation)",
            "total_images": total_images,
            "extra_per_class_requested": EXTRA_PER_CLASS,
            "random_seed": RANDOM_SEED,
            "total_wall_clock_seconds": time.time() - t_start,
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"\nwrote {RESULTS_PATH}")
    print(f"total wall clock: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
