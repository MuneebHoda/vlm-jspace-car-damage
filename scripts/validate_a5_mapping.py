"""CPU-only official-processor proof and private overlays on already exposed photos."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from transformers import AutoConfig

from vlm_jspace.artifacts import atomic_write_json, sha256_file, stable_hash
from vlm_jspace.checkpoints import PINNED_QWEN_7B
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.data.manifest import _inside_git_worktree
from vlm_jspace.experiments import PROMPTS
from vlm_jspace.followup_regions import annotation_masks
from vlm_jspace.models.qwen_vl import load_qwen_processor, prepare_qwen_input
from vlm_jspace.models.restoration import verify_alignment
from vlm_jspace.models.spatial import map_regions, processor_contract, verify_vision_order
from vlm_jspace.restoration_spatial_report import private_mapping_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "exposure-source", "a4-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if _inside_git_worktree(args.output.resolve()):
        raise ValueError("licensed overlays and private IDs must remain outside Git")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    processor: Any = load_qwen_processor(PINNED_QWEN_7B)
    config = AutoConfig.from_pretrained(
        PINNED_QWEN_7B.model_id, revision=PINNED_QWEN_7B.model_revision
    )
    if getattr(config, "_commit_hash", None) != PINNED_QWEN_7B.model_revision:
        raise ValueError("pinned processor/model config revision did not resolve exactly")
    contract = processor_contract(processor)
    ordering = verify_vision_order()
    synthetic = []
    for width, height in ((56, 84), (137, 83), (31, 57), (4000, 80), (1400, 900), (4400, 3000)):
        image = Image.new("RGB", (width, height), (20, 30, 170))
        ImageDraw.Draw(image).rectangle((0, 0, width // 3, height // 2), fill=(240, 40, 10))
        target = Image.new("L", image.size, 0)
        ImageDraw.Draw(target).rectangle((0, 0, width // 3, height // 2), fill=255)
        prepared = prepare_qwen_input(processor, config, PROMPTS["closed_v1"], image=image)
        started = time.perf_counter()
        mapping = map_regions(
            processor, prepared, image, target, target, identity=f"synthetic-{width}-{height}"
        )
        elapsed = time.perf_counter() - started
        rows, cols = mapping["merged_grid_rc"]
        expected = []
        for i, position in enumerate(mapping["image_positions"]):
            row, col = divmod(i, cols)
            overlap_x = max(0, min((col + 1) * width / cols, width // 3 + 1) - col * width / cols)
            overlap_y = max(
                0, min((row + 1) * height / rows, height // 2 + 1) - row * height / rows
            )
            if overlap_x * overlap_y / (width * height / (rows * cols)) >= 0.01:
                expected.append(position)
        if mapping["positions"]["lamp_region"] != expected:
            raise ValueError("analytic colored rectangle does not match mapped token origins")
        # Independently read color channels from actual packed processor pixels.
        packed = prepared.model_inputs["pixel_values"].reshape(rows * cols, 4, 3, 2, 14, 14)
        colors = (
            packed.mean(dim=(1, 3, 4, 5)) * torch.tensor(processor.image_processor.image_std)
            + torch.tensor(processor.image_processor.image_mean)
        ) * 255
        pw, ph = mapping["processed_size_wh"]
        interior_checked = 0
        for i in range(rows * cols):
            row, col = divmod(i, cols)
            x0, x1 = col * width / cols, (col + 1) * width / cols
            y0, y1 = row * height / rows, (row + 1) * height / rows
            margin_x, margin_y = 4 * width / pw, 4 * height / ph
            expected_color = None
            if x1 < width // 3 + 1 - margin_x and y1 < height // 2 + 1 - margin_y:
                expected_color = [240, 40, 10]
            elif x0 > width // 3 + 1 + margin_x or y0 > height // 2 + 1 + margin_y:
                expected_color = [20, 30, 170]
            if expected_color is not None:
                if not torch.allclose(
                    colors[i], torch.tensor(expected_color, dtype=colors.dtype), atol=0.001, rtol=0
                ):
                    raise ValueError(
                        "actual packed colors disagree with inverse-resized spatial origin"
                    )
                interior_checked += 1
        synthetic.append(
            {
                "original_size_wh": [width, height],
                "processed_size_wh": mapping["processed_size_wh"],
                "image_tokens": len(mapping["image_positions"]),
                "region_tokens": len(expected),
                "mapping_wall_seconds": elapsed,
                "passed": True,
                "actual_packed_color_cells_verified": interior_checked,
            }
        )
        if (width, height) == (137, 83):
            private_mapping_figures(
                image,
                target,
                mapping,
                prepared.model_inputs["input_ids"].shape[1],
                args.output / "synthetic-review",
            )
    exposure = json.loads(args.exposure_source.read_text())
    old = json.loads((args.a4_run / "protocol.json").read_text())
    identities = [old["engineering_image"]]
    for path in sorted((args.a4_run / "screen").glob("*.json")):
        identity = json.loads(path.read_text())["base_image_id"]
        if identity not in identities:
            identities.append(identity)
        if len(identities) == 4:
            break
    if not set(identities) <= set(exposure["excluded_original_images"]):
        raise ValueError("CPU photographic probes would expose a fresh A5 cohort photo")
    split = load_cardd_split(args.dataset_root, "train")
    annotations = {a.identity: a for a in split.images}
    private = []
    for index, identity in enumerate(identities):
        annotation = annotations[identity]
        with Image.open(args.dataset_root / annotation.relative_path) as opened:
            image = opened.convert("RGB")
        target, damage, _ = annotation_masks(annotation, "lamp broken")
        corrupt = image.copy()
        corrupt.paste((128, 128, 128), mask=target)
        for prompt in PROMPTS:
            clean_p = prepare_qwen_input(processor, config, PROMPTS[prompt], image=image)
            masked_p = prepare_qwen_input(processor, config, PROMPTS[prompt], image=corrupt)
            verify_alignment(clean_p, masked_p, spatial_merge_size=2)
            started = time.perf_counter()
            mapping = map_regions(processor, clean_p, image, target, damage, identity=identity)
            private.append(
                {
                    "base_image_id": identity,
                    "prompt_id": prompt,
                    "mapping": mapping,
                    "mapping_wall_seconds": time.perf_counter() - started,
                    "photo_sha256": sha256_file(args.dataset_root / annotation.relative_path),
                }
            )
            if index < 2 and prompt == "closed_v1":
                private_mapping_figures(
                    image,
                    target,
                    mapping,
                    clean_p.model_inputs["input_ids"].shape[1],
                    args.output / ("private-photo-" + str(index + 1)),
                )
    atomic_write_json(args.output / "private-mapping-records.json", {"records": private})
    fractions = [
        len(r["mapping"]["positions"]["lamp_region"]) / len(r["mapping"]["image_positions"])
        for r in private
    ]
    summary: dict[str, Any] = {
        "study": "experiment-a5-cpu-mapping-validation-v1",
        "passed": True,
        "model_and_processor_revision": PINNED_QWEN_7B.model_revision,
        "processor_contract": contract,
        "vision_ordering_probe": ordering,
        "synthetic_cases": synthetic,
        "exposed_development_photographs": len(identities),
        "exposed_development_prompt_pairs": len(private),
        "fresh_photographs_opened": 0,
        "pretrained_model_weights_loaded": False,
        "gpu_inference_run": False,
        "private_overlays_rendered_photographs": 2,
        "region_visual_fraction": {
            "minimum": min(fractions),
            "median": statistics.median(fractions),
            "maximum": max(fractions),
        },
        "geometry_unavailable_development_pairs": sum(
            bool(r["mapping"]["unavailable"]) for r in private
        ),
        "maximum_mapping_wall_seconds": max(r["mapping_wall_seconds"] for r in private),
        "private_record_inventory_sha256": stable_hash(private),
        "test_images_accessed": 0,
        "scope": (
            "Processor and nominal spatial-origin proof only; no generated A5 recovery evidence"
        ),
    }
    atomic_write_json(args.output / "cpu-mapping-validation.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
