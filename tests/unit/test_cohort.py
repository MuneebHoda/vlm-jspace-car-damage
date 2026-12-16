"""Small authored fixtures check deterministic, grouped cohort sampling."""

import pytest

from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES
from vlm_jspace.data.cohort import create_cohort, stratified_order
from vlm_jspace.data.manifest import ManifestError


def _manifest():
    images = []
    for index in range(48):
        labels = [EXPECTED_DAMAGE_CLASSES[index % 6]]
        if index % 3 == 0:
            labels.append(EXPECTED_DAMAGE_CLASSES[(index + 1) % 6])
        images.append(
            {
                "identity": f"train:{index}",
                "split": "train",
                "eligible": True,
                "original_group_id": f"group:{index}",
                "labels": labels,
                "original_size": [100 + index * 10, 100],
                "region_annotation_ids": list(range(index % 4 + 1)),
            }
        )
    images.append({**images[0], "identity": "test:999", "split": "test"})
    return {"images": images}


def test_stratified_cohorts_are_nested_reproducible_and_multilabel():
    manifest = _manifest()
    small = create_cohort(manifest, 18, "train")
    large = create_cohort(manifest, 30, "train")
    assert large["image_ids"][:18] == small["image_ids"]
    assert (
        create_cohort({"images": list(reversed(manifest["images"]))}, 18, "train")["image_ids"]
        == small["image_ids"]
    )
    assert all(small["summaries"]["per_class"][label] for label in EXPECTED_DAMAGE_CLASSES)
    assert small["summaries"]["label_counts"]["2"] > 0
    assert not any(image_id.startswith("test:") for image_id in large["image_ids"])
    assert create_cohort(manifest, 18, "train")["cohort_sha256"] == small["cohort_sha256"]
    with pytest.raises(ManifestError):
        create_cohort(manifest, 1, "test")
    with pytest.raises(ManifestError):
        create_cohort(manifest, 49, "train")


def test_sampling_groups_deduplicate_original_bytes():
    rows = _manifest()["images"][:-1]
    duplicate = {**rows[0], "identity": "train:duplicate"}
    order = stratified_order([*rows, duplicate])
    assert len(order) == len(rows)
    assert sum(identity in order for identity in [rows[0]["identity"], "train:duplicate"]) == 1


def test_train_cohort_respects_reserved_smoke_and_pilot_groups():
    manifest = _manifest()
    permitted = [row["identity"] for row in manifest["images"] if row["split"] == "train"][12:]
    manifest["subsets"] = {"concept_discovery": permitted}
    cohort = create_cohort(manifest, 18, "train")
    assert set(cohort["image_ids"]).issubset(permitted)
