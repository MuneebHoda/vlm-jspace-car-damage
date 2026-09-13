from __future__ import annotations

import json
from pathlib import Path

import pytest

from vlm_jspace.artifacts import stable_hash
from vlm_jspace.data.audit import (
    DatasetIntegrityAudit,
    ExactDuplicateGroup,
    ImageIntegrity,
    SplitIntegritySummary,
)
from vlm_jspace.data.cardd import (
    EXPECTED_DAMAGE_CLASSES,
    CardDImage,
    CardDSplit,
    Category,
    Region,
)
from vlm_jspace.data.manifest import (
    ManifestError,
    ResizeTransform,
    build_independent_fit_corpus_manifest,
    build_research_manifest,
    resize_region,
    write_private_manifest,
)

ROOT = Path(__file__).parents[2]
SPLIT_DIRECTORIES = {
    "train": "train2017",
    "validation": "val2017",
    "test": "test2017",
}


def invented_dataset() -> tuple[tuple[CardDSplit, ...], DatasetIntegrityAudit]:
    counts = {"train": 45, "validation": 10, "test": 10}
    categories = tuple(
        Category(index, name) for index, name in enumerate(EXPECTED_DAMAGE_CLASSES, start=1)
    )
    splits = []
    integrity = []
    common_hash = f"{9999:064x}"
    ineligible = ("train:1", "validation:1")
    for split_index, (split, count) in enumerate(counts.items(), start=1):
        images = []
        for image_id in range(1, count + 1):
            first = EXPECTED_DAMAGE_CLASSES[(image_id - 1) % len(EXPECTED_DAMAGE_CLASSES)]
            labels = (first,)
            if image_id % 5 == 0:
                second = EXPECTED_DAMAGE_CLASSES[image_id % len(EXPECTED_DAMAGE_CLASSES)]
                labels = tuple(name for name in EXPECTED_DAMAGE_CLASSES if name in {first, second})
            if split == "train" and image_id == count:
                labels = ()
            regions = tuple(
                Region(
                    annotation_id=image_id * 10 + index,
                    category_id=categories.index(next(c for c in categories if c.name == label))
                    + 1,
                    category=label,
                    bbox_xywh=(1.0, 2.0, 4.0, 3.0),
                    area=12.0,
                    polygons=((1.0, 2.0, 5.0, 2.0, 5.0, 5.0),),
                    is_crowd=False,
                    attributes={},
                )
                for index, label in enumerate(labels)
            )
            relative = Path("CarDD_COCO", SPLIT_DIRECTORIES[split], f"invented-{image_id}.png")
            image = CardDImage(
                image_id=image_id,
                split=split,  # type: ignore[arg-type]
                relative_path=relative,
                width=20,
                height=10,
                labels=labels,
                regions=regions,
                eligible=bool(labels),
                exclusion_reasons=() if labels else ("no_damage_annotations",),
            )
            images.append(image)
            content_hash = (
                common_hash
                if image.identity in ineligible
                else f"{split_index * 1000 + image_id:064x}"
            )
            integrity.append(
                ImageIntegrity(
                    identity=image.identity,
                    split=image.split,
                    relative_path=relative,
                    expected_size=(20, 10),
                    actual_size=(20, 10),
                    content_sha256=content_hash,
                    perceptual_hash=f"{split_index * 1000 + image_id:016x}",
                    decode_error=None,
                )
            )
        splits.append(
            CardDSplit(
                split=split,  # type: ignore[arg-type]
                annotation_sha256=f"{split_index:064x}",
                categories=categories,
                images=tuple(images),
            )
        )
    summaries = tuple(
        SplitIntegritySummary(split.split, len(split.images), len(split.images), 0, 0)
        for split in splits
    )
    audit = DatasetIntegrityAudit(
        images=tuple(integrity),
        split_summaries=summaries,
        exact_duplicate_groups=(
            ExactDuplicateGroup(common_hash, ineligible, ("train", "validation")),
        ),
        near_duplicate_candidates=(),
        near_candidate_counts={},
        near_distance=6,
        near_candidates_truncated=False,
        research_ineligible_identities=ineligible,
    )
    return tuple(splits), audit


def test_manifest_is_deterministic_role_separated_and_class_covering() -> None:
    splits, audit = invented_dataset()

    first = build_research_manifest(splits, audit, seed=17)
    repeated = build_research_manifest(splits, audit, seed=17)
    changed = build_research_manifest(splits, audit, seed=18)

    assert first.to_dict() == repeated.to_dict()
    assert first.sha256 == repeated.sha256
    assert first.subsets != changed.subsets
    assert len(first.subsets.engineering_smoke) == 6
    assert len(first.subsets.exploratory_pilot) == 30
    smoke = {image.identity: image for image in first.images}
    smoke_labels = {
        label for identity in first.subsets.engineering_smoke for label in smoke[identity].labels
    }
    assert smoke_labels == set(EXPECTED_DAMAGE_CLASSES)
    assert all(identity.startswith("train:") for identity in first.subsets.concept_discovery)
    assert all(identity.startswith("validation:") for identity in first.subsets.validation_tuning)
    assert all(identity.startswith("test:") for identity in first.subsets.final_evaluation)


def test_manifest_records_hashes_eligibility_cooccurrence_and_matching() -> None:
    splits, audit = invented_dataset()
    manifest = build_research_manifest(splits, audit, seed=17)
    by_id = {image.identity: image for image in manifest.images}

    assert by_id["train:2"].source_annotation_sha256 == f"{1:064x}"
    assert by_id["train:2"].source_content_sha256 == f"{1002:064x}"
    assert by_id["train:2"].region_annotation_ids == (20,)
    assert by_id["train:45"].exclusion_reasons == ("no_damage_annotations",)
    per_split = manifest.summaries["per_split"]  # type: ignore[index]
    assert per_split["train"]["total"] == 45
    assert per_split["train"]["single_damage_eligible"] > 0
    assert per_split["train"]["multi_damage_eligible"] > 0
    cooccurrence = per_split["train"]["cooccurrence_eligible"]
    assert cooccurrence["dent"]["dent"] >= cooccurrence["dent"]["scratch"]
    eligibility = manifest.summaries["class_present_absent"]  # type: ignore[index]
    dent_discovery = eligibility["dent"]["concept_discovery"]
    assert len(dent_discovery["matched_present"]) == dent_discovery["matched_per_side"]
    assert len(dent_discovery["matched_absent"]) == dent_discovery["matched_per_side"]


def test_cross_split_group_and_explicit_annotation_exclusions_stay_out_of_subsets() -> None:
    splits, audit = invented_dataset()
    manifest = build_research_manifest(splits, audit, seed=17)
    by_id = {image.identity: image for image in manifest.images}
    selected = {
        identity for identities in vars(manifest.subsets).values() for identity in identities
    }

    assert by_id["train:1"].original_group_id == by_id["validation:1"].original_group_id
    assert by_id["train:1"].exclusion_reasons == ("cross_split_exact_duplicate",)
    assert by_id["validation:1"].exclusion_reasons == ("cross_split_exact_duplicate",)
    assert not {"train:1", "validation:1", "train:45"}.intersection(selected)


def test_fit_corpus_is_separate_from_cardd_images_and_split_identities() -> None:
    splits, audit = invented_dataset()
    dataset = build_research_manifest(splits, audit, seed=17)
    generic = {"generic-text-1": stable_hash("an invented generic sentence")}

    fit = build_independent_fit_corpus_manifest(
        "invented-generic-text", generic, cardd_manifest=dataset
    )
    assert fit.sample_sha256 == generic
    assert fit.cardd_images_included is False
    assert fit.cardd_captions_included is False

    with pytest.raises(ManifestError, match="split identities"):
        build_independent_fit_corpus_manifest(
            "bad", {"test:999": stable_hash("not an image")}, cardd_manifest=dataset
        )
    with pytest.raises(ManifestError, match="content hash"):
        build_independent_fit_corpus_manifest(
            "bad",
            {"generic": dataset.images[1].source_content_sha256 or ""},
            cardd_manifest=dataset,
        )


def test_private_writer_rejects_git_and_writes_external_json(tmp_path: Path) -> None:
    splits, audit = invented_dataset()
    manifest = build_research_manifest(splits, audit, seed=17)

    with pytest.raises(ManifestError, match="outside a Git"):
        write_private_manifest(ROOT / "should-not-exist.json", manifest)
    destination = tmp_path / "private" / "cardd-manifest.json"
    write_private_manifest(destination, manifest)

    payload = json.loads(destination.read_text())
    assert payload["schema_version"] == 1
    assert "/Users/" not in destination.read_text()


def test_resize_region_round_trip_preserves_source_with_subpixel_tolerance() -> None:
    region = Region(
        annotation_id=1,
        category_id=1,
        category="dent",
        bbox_xywh=(1.25, 2.5, 5.75, 3.125),
        area=17.96875,
        polygons=((1.25, 2.5, 7.0, 2.5, 7.0, 5.625),),
        is_crowd=False,
        attributes={},
    )
    transform = ResizeTransform.between((20, 10), (13, 17))
    resized_bbox, resized_polygons = resize_region(region, transform)

    assert transform.restore_bbox(resized_bbox) == pytest.approx(region.bbox_xywh, abs=1e-9)
    assert transform.restore_polygon(resized_polygons[0]) == pytest.approx(
        region.polygons[0], abs=1e-9
    )
    assert region.bbox_xywh == (1.25, 2.5, 5.75, 3.125)
    assert transform.mask_interpolation == "nearest"

    splits, audit = invented_dataset()
    manifest = build_research_manifest(splits, audit, seed=17, resize_to=(13, 17))
    assert manifest.images[0].resize_transform == transform


def test_manifest_rejects_invalid_sampling_and_missing_split() -> None:
    splits, audit = invented_dataset()
    with pytest.raises(ManifestError, match="between 20 and 50"):
        build_research_manifest(splits, audit, seed=17, pilot_size=19)
    with pytest.raises(ManifestError, match="exactly one"):
        build_research_manifest(splits[:-1], audit, seed=17)
