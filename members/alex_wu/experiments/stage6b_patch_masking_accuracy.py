"""Stage 6b: does masking a patch actually change the model's forced-choice
prediction, not just its continuous neuron activation? Owns the
prediction-shift classification and the patch-masking-accuracy
orchestration (B2). Depends only on stage6a's pure grid/overlap helpers
(Task 1), never on stage6a's GPU-bound attention extraction, so this
script is independently runnable even if that one has trouble. Runs on
Colab; nothing GPU-bound here runs locally.
"""

from __future__ import annotations

import json
import os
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
from members.alex_wu.experiments.stage4a_damage_localization import mask_region
from members.alex_wu.experiments.stage6a_attention_map_comparison import (
    build_probe_grid,
    cell_overlap_fraction,
)
from members.alex_wu.private.scratch_shared_scale_heatmap_test1 import REAL_BBOX as TEST1_REAL_BBOX
from members.alex_wu.private.scratch_shared_scale_heatmap_test2 import DENT_BBOX, SCRATCH_BBOXES
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    inference_logits,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)


def classify_prediction_shift(
    *, baseline_predicted: str, masked_predicted: str, true_class: str
) -> str:
    """How a masked-cell's prediction relates to the baseline (unmasked)
    prediction and the true class -- a bare "did it change" boolean is
    ambiguous when the baseline prediction is already wrong for that
    image/class, so this resolves that ambiguity explicitly instead of
    leaving it unstated."""
    if masked_predicted == baseline_predicted:
        return "unchanged"
    if masked_predicted == true_class and baseline_predicted != true_class:
        return "changed_to_correct"
    if baseline_predicted == true_class and masked_predicted != true_class:
        return "changed_to_incorrect"
    return "changed_other"


# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, redefined here per
# this project's own underscore-import convention).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

OVERLAP_THRESHOLD = 0.5
# (identity, true_class, real_bboxes) -- the same 3 test points as
# stage6a's TARGETS (B1), matching the deck's existing Test 1/Test 2
# heatmap slides.
TARGETS: list[tuple[str, str, list[tuple[float, float, float, float]]]] = [
    ("validation:423", "dent", [TEST1_REAL_BBOX]),
    ("validation:16", "dent", [DENT_BBOX]),
    ("validation:16", "scratch", list(SCRATCH_BBOXES)),
]


def score_all_classes(
    model: nn.Module, prepared: PreparedQwenInput, device: torch.device
) -> dict[str, float]:
    """Each class's joint log-probability of its own multi-token target
    sequence, the same way stage5_real_pruning_benchmark.score_target_logprob
    scores one class, redefined locally here per this project's
    self-contained-stage convention (not imported across the 5/6 lineage
    boundary)."""
    teacher_forcing_start = int(prepared.model_inputs["input_ids"].shape[1]) - 1
    scores: dict[str, float] = {}
    for cls, tok_ids in TARGET_TOKEN_SEQUENCES.items():
        extended = extend_prepared_input(prepared, tok_ids)
        logits = inference_logits(model, extended, device=device)
        log_probability = 0.0
        for offset, token_id in enumerate(tok_ids):
            position_logits = logits[0, teacher_forcing_start + offset].float()
            log_probability += float(F.log_softmax(position_logits, dim=-1)[token_id].item())
        scores[cls] = log_probability
    return scores


def resolve_results_dir(default: Path) -> Path:
    """Mirrors stage4a_damage_localization.resolve_results_dir (redefined
    here per this project's own convention of each stage staying
    self-contained): `default`, unless the `STAGE6B_RESULTS_DIR`
    environment variable is set, in which case that path wins."""
    override = os.environ.get("STAGE6B_RESULTS_DIR")
    return Path(override) if override else default


RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage6b-patch-masking-accuracy-summary.json"
)


def main() -> int:
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 6b patch-masking accuracy test")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    by_identity = {img.identity: img for img in split.images}
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    summary: dict[str, object] = {}

    for identity, true_class, real_bboxes in TARGETS:
        image_info = by_identity[identity]
        pil_image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
        probe_cells = build_probe_grid(image_info.width, image_info.height)

        baseline_prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
        baseline_scores = score_all_classes(model, baseline_prepared, device)
        baseline_predicted = max(baseline_scores, key=lambda c: baseline_scores[c])

        cells: list[dict[str, object]] = []
        for cell in probe_cells:
            masked_image = mask_region(pil_image, cell)
            masked_prepared = prepare_qwen_input(
                processor, model.config, prompt, image=masked_image
            )
            masked_scores = score_all_classes(model, masked_prepared, device)
            masked_predicted = max(masked_scores, key=lambda c: masked_scores[c])
            shift = classify_prediction_shift(
                baseline_predicted=baseline_predicted,
                masked_predicted=masked_predicted,
                true_class=true_class,
            )
            log_prob_delta = masked_scores[true_class] - baseline_scores[true_class]
            cells.append(
                {
                    "cell": list(cell),
                    "predicted": masked_predicted,
                    "shift": shift,
                    "log_prob_delta": log_prob_delta,
                }
            )

        in_box_deltas: list[float] = []
        background_deltas: list[float] = []
        in_box_changed = 0
        background_changed = 0
        for cell, record in zip(probe_cells, cells, strict=True):
            max_overlap = max(
                (cell_overlap_fraction(cell, bbox) for bbox in real_bboxes), default=0.0
            )
            delta = record["log_prob_delta"]
            changed = record["shift"] != "unchanged"
            if max_overlap >= OVERLAP_THRESHOLD:
                in_box_deltas.append(delta)
                in_box_changed += changed
            else:
                background_deltas.append(delta)
                background_changed += changed

        comparison = {
            "in_box_mean_log_prob_delta": (
                sum(in_box_deltas) / len(in_box_deltas) if in_box_deltas else None
            ),
            "background_mean_log_prob_delta": (
                sum(background_deltas) / len(background_deltas) if background_deltas else None
            ),
            "n_in_box": len(in_box_deltas),
            "n_background": len(background_deltas),
            "n_in_box_changed": in_box_changed,
            "n_background_changed": background_changed,
        }

        key = f"{identity}:{true_class}"
        summary[key] = {
            "identity": identity,
            "true_class": true_class,
            "baseline_predicted": baseline_predicted,
            "cells": cells,
            "comparison": comparison,
        }
        print(
            f"{key}: baseline_predicted={baseline_predicted}, "
            f"in_box_changed={in_box_changed}/{comparison['n_in_box']}, "
            f"background_changed={background_changed}/{comparison['n_background']}"
        )

        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
        print(
            f"  wrote partial summary ({len(summary)}/{len(TARGETS)} targets done) "
            f"to {RESULTS_PATH}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
