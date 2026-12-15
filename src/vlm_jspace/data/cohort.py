"""Frozen, nested multilabel cohorts made without looking at model outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..artifacts import atomic_write_json, stable_hash
from .cardd import EXPECTED_DAMAGE_CLASSES
from .manifest import ManifestError, _inside_git_worktree


def stratified_order(records: Sequence[Mapping[str, Any]], seed: int = 17) -> list[str]:
    """Order distinct image groups proportionally by labels and image-complexity proxies.

    Exact multilabel signatures retain co-occurrences. Label count, image area
    quartile and annotation-count bins retain harder cases. Every prefix uses
    the same order, so a 900-image extension preserves the first 600 images.
    """
    if seed < 0:
        raise ManifestError("seed must be non-negative")
    ranked = sorted(records, key=lambda row: stable_hash([seed, row["identity"]]))
    unique: dict[str, Mapping[str, Any]] = {}
    for row in ranked:
        unique.setdefault(str(row.get("original_group_id", row["identity"])), row)
    rows = list(unique.values())
    areas = sorted(_area(row) for row in rows)
    cutoffs = [areas[min(len(areas) - 1, len(areas) * q // 4)] for q in (1, 2, 3)] if areas else []
    strata: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        labels = tuple(sorted(row["labels"]))
        if not labels or set(labels) - set(EXPECTED_DAMAGE_CLASSES):
            raise ManifestError("cohort records must have known, non-empty multilabel targets")
        regions = len(row.get("region_annotation_ids", ()))
        signature = json.dumps([labels, sum(_area(row) > q for q in cutoffs), min(regions, 4)])
        strata[signature].append(row)
    sizes = {key: len(pool) for key, pool in strata.items()}
    taken: Counter[str] = Counter()
    result: list[str] = []
    uncovered = set(EXPECTED_DAMAGE_CLASSES).intersection(
        label for row in rows for label in row["labels"]
    )
    # ponytail: quadratic greedy scan; vectorize if datasets grow beyond CarDD scale.
    while strata:
        if uncovered:
            key = max(
                strata,
                key=lambda key: (len(set(strata[key][0]["labels"]) & uncovered), -taken[key], key),
            )
        else:
            step = len(result) + 1
            key = max(strata, key=lambda key: (step * sizes[key] / len(rows) - taken[key], key))
        row = strata[key].pop(0)
        result.append(str(row["identity"]))
        uncovered.difference_update(row["labels"])
        taken[key] += 1
        if not strata[key]:
            del strata[key]
    return result


def _area(row: Mapping[str, Any]) -> int:
    size = row.get("original_size", (row.get("width", 1), row.get("height", 1)))
    return int(size[0]) * int(size[1])


def create_cohort(
    manifest: Mapping[str, Any], size: int, split: str, seed: int = 17
) -> dict[str, Any]:
    """Select an eligible train/validation prefix; frozen test records never enter it."""
    if split not in {"train", "validation"} or size <= 0:
        raise ManifestError("cohorts require train or validation and a positive size")
    rows = [row for row in manifest["images"] if row["split"] == split and row["eligible"]]
    if split == "train" and "subsets" in manifest:
        permitted = set(manifest["subsets"]["concept_discovery"])
        rows = [row for row in rows if row["identity"] in permitted]
    ordering = stratified_order(rows, seed)
    if size > len(ordering):
        raise ManifestError(
            f"requested {size} images but only {len(ordering)} distinct eligible images"
        )
    image_ids = ordering[:size]
    selected_ids = set(image_ids)
    selected = [row for row in rows if row["identity"] in selected_ids]
    result: dict[str, Any] = {
        "schema_version": 1,
        "cohort_kind": "multilabel_stratified",
        "split": split,
        "research_role": "exploratory" if split == "train" else "validation",
        "seed": seed,
        "requested_size": size,
        "selected_count": len(image_ids),
        "source_manifest_sha256": stable_hash(manifest),
        "ordering_sha256": stable_hash(ordering),
        "image_ids": image_ids,
        "sampling_policy": (
            "exact multilabel signature, image-area quartile, region-count bin; "
            "seed-hash tie order; rare-class coverage then proportional deficits"
        ),
        "summaries": {
            "per_class": {
                label: sum(label in row["labels"] for row in selected)
                for label in EXPECTED_DAMAGE_CLASSES
            },
            "label_counts": dict(
                sorted(
                    Counter(
                        str(min(len(row["labels"]), 3)) + ("+" if len(row["labels"]) >= 3 else "")
                        for row in selected
                    ).items()
                )
            ),
            "complexity": {
                "image_area_min": min(_area(row) for row in selected),
                "image_area_max": max(_area(row) for row in selected),
                "region_count_bins": dict(
                    sorted(
                        Counter(
                            str(min(len(row.get("region_annotation_ids", ())), 4))
                            for row in selected
                        ).items()
                    )
                ),
            },
        },
    }
    result["cohort_sha256"] = stable_hash(result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", default=17, type=int)
    args = parser.parse_args()
    if _inside_git_worktree(args.output_dir / "cohort.json") or args.output_dir.is_symlink():
        parser.error("private cohort manifests must remain outside a Git worktree")
    manifest = json.loads(args.manifest.read_text())
    discovery_ids = set(manifest["subsets"]["concept_discovery"])
    train_rows = [
        row
        for row in manifest["images"]
        if row["identity"] in discovery_ids and row["split"] == "train" and row["eligible"]
    ]
    all_train = len(stratified_order(train_rows, args.seed))
    for split, sizes in (
        ("train", tuple(dict.fromkeys((600, 900, 1200, all_train)))),
        ("validation", (50, 100, 200, 600, 810)),
    ):
        for size in sizes:
            cohort = create_cohort(manifest, size, split, args.seed)
            path = args.output_dir / f"{split}-{size}-seed{args.seed}.json"
            atomic_write_json(path, cohort)
            print(json.dumps({"cohort": path.name, "N": size, "sha256": cohort["cohort_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
