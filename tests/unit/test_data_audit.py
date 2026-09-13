import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
from PIL import Image

from vlm_jspace.data.audit import audit_cardd_integrity
from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES


@dataclass(frozen=True)
class ImageSpec:
    image_id: int
    file_name: str
    pattern: str
    actual_size: tuple[int, int] = (16, 12)
    metadata_size: tuple[int, int] | None = None
    compress_level: int = 6


DEFAULT_SPECS = {
    "train": [ImageSpec(1, "train.png", "horizontal")],
    "validation": [ImageSpec(1, "validation.png", "reverse")],
    "test": [ImageSpec(1, "test.png", "checker")],
}
SPLIT_PATHS = {
    "train": ("train2017", "instances_train2017.json"),
    "validation": ("val2017", "instances_val2017.json"),
    "test": ("test2017", "instances_test2017.json"),
}


def make_release(tmp_path: Path, specs: dict[str, list[ImageSpec]] | None = None) -> Path:
    root = tmp_path / "CarDD"
    categories = [
        {"id": index, "name": name} for index, name in enumerate(EXPECTED_DAMAGE_CLASSES, start=1)
    ]
    for split, split_specs in (specs or DEFAULT_SPECS).items():
        image_directory, annotation_name = SPLIT_PATHS[split]
        image_root = root / "CarDD_COCO" / image_directory
        annotation_path = root / "CarDD_COCO" / "annotations" / annotation_name
        image_root.mkdir(parents=True, exist_ok=True)
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        images = []
        annotations = []
        for annotation_id, spec in enumerate(split_specs, start=1):
            path = image_root / spec.file_name
            _write_pattern(path, spec)
            width, height = spec.metadata_size or spec.actual_size
            images.append(
                {
                    "file_name": spec.file_name,
                    "height": height,
                    "id": spec.image_id,
                    "width": width,
                }
            )
            annotations.append(
                {
                    "area": 4,
                    "bbox": [0, 0, 2, 2],
                    "category_id": 1,
                    "id": annotation_id,
                    "image_id": spec.image_id,
                    "iscrowd": 0,
                    "segmentation": [[0, 0, 2, 0, 2, 2]],
                }
            )
        annotation_path.write_text(
            json.dumps({"annotations": annotations, "categories": categories, "images": images})
        )
    return root


def _write_pattern(path: Path, spec: ImageSpec) -> None:
    width, height = spec.actual_size
    with Image.new("RGB", spec.actual_size) as image:
        for y in range(height):
            for x in range(width):
                if spec.pattern == "horizontal":
                    value = round(255 * x / max(width - 1, 1))
                elif spec.pattern == "reverse":
                    value = 255 - round(255 * x / max(width - 1, 1))
                else:
                    value = 255 if (x // 2 + y // 2) % 2 else 0
                image.putpixel((x, y), (value, value, value))
        image.save(path, format="PNG", compress_level=spec.compress_level)


def test_valid_images_decode_match_dimensions_and_receive_content_hashes(
    tmp_path: Path,
) -> None:
    audit = audit_cardd_integrity(make_release(tmp_path))

    assert audit.total_images == 3
    assert audit.decoded_images == 3
    assert audit.corrupt_images == ()
    assert audit.dimension_mismatches == ()
    assert all(image.actual_size == image.expected_size for image in audit.images)
    assert all(image.content_sha256 and len(image.content_sha256) == 64 for image in audit.images)
    assert all(image.perceptual_hash and len(image.perceptual_hash) == 16 for image in audit.images)


def test_metadata_dimension_mismatch_is_reported_and_ineligible(tmp_path: Path) -> None:
    specs = dict(DEFAULT_SPECS)
    specs["train"] = [ImageSpec(1, "mismatch.png", "horizontal", metadata_size=(20, 12))]

    audit = audit_cardd_integrity(make_release(tmp_path, specs))

    assert [image.identity for image in audit.dimension_mismatches] == ["train:1"]
    assert "train:1" in audit.research_ineligible_identities
    assert audit.split_summaries[0].dimension_mismatches == 1


@pytest.mark.parametrize("damage", ["corrupt", "truncated"])
def test_corrupt_and_truncated_images_are_reported(tmp_path: Path, damage: str) -> None:
    root = make_release(tmp_path)
    path = root / "CarDD_COCO/train2017/train.png"
    if damage == "corrupt":
        path.write_bytes(b"not an image")
    else:
        contents = path.read_bytes()
        path.write_bytes(contents[: len(contents) // 2])

    audit = audit_cardd_integrity(root)

    assert [image.identity for image in audit.corrupt_images] == ["train:1"]
    assert audit.decoded_images == 2
    assert "train:1" in audit.research_ineligible_identities


def test_same_bytes_under_different_ids_form_an_exact_group(tmp_path: Path) -> None:
    specs = dict(DEFAULT_SPECS)
    specs["train"] = [
        ImageSpec(1, "first.png", "horizontal"),
        ImageSpec(2, "second.png", "reverse"),
    ]
    root = make_release(tmp_path, specs)
    first = root / "CarDD_COCO/train2017/first.png"
    second = root / "CarDD_COCO/train2017/second.png"
    shutil.copyfile(first, second)

    audit = audit_cardd_integrity(root)

    assert len(audit.exact_duplicate_groups) == 1
    assert audit.exact_duplicate_groups[0].identities == ("train:1", "train:2")
    assert audit.cross_split_exact_duplicates == ()


def test_exact_cross_split_duplicate_is_recorded_without_changing_splits(
    tmp_path: Path,
) -> None:
    root = make_release(tmp_path)
    shutil.copyfile(
        root / "CarDD_COCO/train2017/train.png",
        root / "CarDD_COCO/val2017/validation.png",
    )

    audit = audit_cardd_integrity(root)

    group = audit.cross_split_exact_duplicates[0]
    assert group.identities == ("train:1", "validation:1")
    assert group.splits == ("train", "validation")
    assert {"train:1", "validation:1"}.issubset(audit.research_ineligible_identities)


def test_same_filename_with_different_bytes_is_not_an_exact_duplicate(tmp_path: Path) -> None:
    specs = {
        "train": [ImageSpec(1, "same.png", "horizontal")],
        "validation": [ImageSpec(1, "same.png", "reverse")],
        "test": [ImageSpec(1, "same.png", "checker")],
    }

    audit = audit_cardd_integrity(make_release(tmp_path, specs))

    assert audit.exact_duplicate_groups == ()


def test_different_filenames_with_identical_bytes_are_exact_duplicates(tmp_path: Path) -> None:
    root = make_release(tmp_path)
    shutil.copyfile(
        root / "CarDD_COCO/train2017/train.png",
        root / "CarDD_COCO/test2017/test.png",
    )

    audit = audit_cardd_integrity(root)

    assert audit.cross_split_exact_duplicates[0].identities == ("train:1", "test:1")


def test_near_duplicate_is_a_deterministic_candidate_not_an_exact_match(
    tmp_path: Path,
) -> None:
    specs = {
        "train": [ImageSpec(1, "near-a.png", "horizontal", compress_level=0)],
        "validation": [ImageSpec(2, "near-b.png", "horizontal", compress_level=9)],
        "test": [ImageSpec(3, "different.png", "reverse")],
    }
    root = make_release(tmp_path, specs)

    first = audit_cardd_integrity(root)
    second = audit_cardd_integrity(root)

    assert first.exact_duplicate_groups == ()
    assert first.near_duplicate_candidates == second.near_duplicate_candidates
    assert first.near_candidate_counts == {"train:validation": 1}
    candidate = first.near_duplicate_candidates[0]
    assert (candidate.left_identity, candidate.right_identity) == ("train:1", "validation:2")
    assert candidate.hamming_distance == 0


def test_clearly_different_patterns_are_not_near_duplicate_candidates(tmp_path: Path) -> None:
    specs = {
        "train": [ImageSpec(1, "left.png", "horizontal")],
        "validation": [ImageSpec(2, "right.png", "reverse")],
        "test": [ImageSpec(3, "checker.png", "checker")],
    }

    audit = audit_cardd_integrity(make_release(tmp_path, specs), near_distance=0)

    assert all(
        {candidate.left_identity, candidate.right_identity} != {"train:1", "validation:2"}
        for candidate in audit.near_duplicate_candidates
    )


def test_unit_audit_does_not_consult_cardd_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CARDD_ROOT", raising=False)

    audit = audit_cardd_integrity(make_release(tmp_path))

    assert audit.total_images == 3
    assert all(str(tmp_path) not in str(value) for value in audit.to_dict().values())
