import copy
import hashlib
import json
from pathlib import Path, PurePosixPath

import pytest

from vlm_jspace.data.cardd import (
    EXPECTED_DAMAGE_CLASSES,
    CardDValidationError,
    load_cardd_split,
)

SPLIT_FILES = {
    "train": ("instances_train2017.json", "train2017"),
    "validation": ("instances_val2017.json", "val2017"),
    "test": ("instances_test2017.json", "test2017"),
}


def annotation_document() -> dict[str, object]:
    category_ids = {
        "dent": 91,
        "scratch": 42,
        "crack": 73,
        "glass shatter": 18,
        "lamp broken": 65,
        "tire flat": 7,
    }
    return {
        "categories": [
            {"id": category_ids[name], "name": name} for name in reversed(EXPECTED_DAMAGE_CLASSES)
        ],
        "images": [
            {"id": 10, "file_name": "one.jpg", "width": 20, "height": 10},
            {"id": 20, "file_name": "empty.jpg", "width": 20, "height": 10},
        ],
        "annotations": [
            {
                "id": 100,
                "image_id": 10,
                "category_id": category_ids["scratch"],
                "bbox": [1, 1, 4, 3],
                "area": 12,
                "segmentation": [[1, 1, 5, 1, 5, 4, 1, 4]],
                "iscrowd": 0,
                "attributes": {"occluded": False},
            },
            {
                "id": 101,
                "image_id": 10,
                "category_id": category_ids["scratch"],
                "bbox": [8, 1, 3, 3],
                "area": 9,
                "segmentation": [[8, 1, 11, 1, 11, 4]],
                "iscrowd": 0,
            },
            {
                "id": 102,
                "image_id": 10,
                "category_id": category_ids["dent"],
                "bbox": [2, 5, 5, 4],
                "area": 20,
                "segmentation": [[2, 5, 7, 5, 7, 9]],
                "iscrowd": 0,
            },
        ],
    }


def write_split(
    tmp_path: Path,
    document: dict[str, object] | None = None,
    *,
    split: str = "train",
) -> tuple[Path, Path]:
    root = tmp_path / "CarDD"
    annotation_name, image_directory = SPLIT_FILES[split]
    annotation_path = root / "CarDD_COCO" / "annotations" / annotation_name
    image_root = root / "CarDD_COCO" / image_directory
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    image_root.mkdir(parents=True, exist_ok=True)
    payload = annotation_document() if document is None else document
    for image in payload.get("images", []):  # type: ignore[union-attr]
        file_name = image.get("file_name")  # type: ignore[union-attr]
        if isinstance(file_name, str):
            path = PurePosixPath(file_name.replace("\\", "/"))
            if not path.is_absolute() and ".." not in path.parts:
                destination = image_root.joinpath(*path.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"synthetic image")
    annotation_path.write_text(json.dumps(payload))
    return root, annotation_path


def test_name_resolved_multilabels_preserve_repeated_regions(tmp_path: Path) -> None:
    root, annotation_path = write_split(tmp_path)

    split = load_cardd_split(root, "train")

    assert tuple(category.name for category in split.categories) == EXPECTED_DAMAGE_CLASSES
    assert split.annotation_sha256 == hashlib.sha256(annotation_path.read_bytes()).hexdigest()
    first, empty = split.images
    assert first.identity == "train:10"
    assert first.labels == ("dent", "scratch")
    assert len(first.regions) == 3
    assert [region.category for region in first.regions].count("scratch") == 2
    assert first.regions[0].attributes == {"occluded": False}
    assert empty.labels == ()
    assert empty.eligible is False
    assert empty.exclusion_reasons == ("no_damage_annotations",)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_official_split_paths_and_scoped_identity(tmp_path: Path, split: str) -> None:
    root, _ = write_split(tmp_path, split=split)

    loaded = load_cardd_split(root, split)  # type: ignore[arg-type]

    assert loaded.split == split
    assert loaded.images[0].identity == f"{split}:10"
    assert loaded.images[0].relative_path.parts[1] == SPLIT_FILES[split][1]


def test_missing_category_is_rejected(tmp_path: Path) -> None:
    document = annotation_document()
    document["categories"] = document["categories"][:-1]  # type: ignore[index]
    root, _ = write_split(tmp_path, document)

    with pytest.raises(CardDValidationError, match="missing CarDD category"):
        load_cardd_split(root, "train")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("image_id", 999, "unknown image"), ("category_id", 999, "unknown category")],
)
def test_unknown_annotation_references_are_rejected(
    tmp_path: Path, field: str, value: int, message: str
) -> None:
    document = annotation_document()
    document["annotations"][0][field] = value  # type: ignore[index]
    root, _ = write_split(tmp_path, document)

    with pytest.raises(CardDValidationError, match=message):
        load_cardd_split(root, "train")


@pytest.mark.parametrize("kind", ["category", "image", "annotation"])
def test_duplicate_ids_are_rejected(tmp_path: Path, kind: str) -> None:
    document = annotation_document()
    if kind == "category":
        document["categories"].append(copy.deepcopy(document["categories"][0]))  # type: ignore[union-attr,index]
        message = "unique"
    elif kind == "image":
        duplicate = copy.deepcopy(document["images"][0])  # type: ignore[index]
        duplicate["file_name"] = "duplicate.jpg"
        document["images"].append(duplicate)  # type: ignore[union-attr]
        message = "unique"
    else:
        document["annotations"].append(copy.deepcopy(document["annotations"][0]))  # type: ignore[union-attr,index]
        message = "annotation IDs"
    root, _ = write_split(tmp_path, document)

    with pytest.raises(CardDValidationError, match=message):
        load_cardd_split(root, "train")


@pytest.mark.parametrize(
    ("bbox", "message"),
    [([1, 1, 0, 3], "positive size"), ([19, 1, 2, 3], "exceeds image bounds")],
)
def test_invalid_bounding_box_is_rejected(tmp_path: Path, bbox: list[int], message: str) -> None:
    document = annotation_document()
    document["annotations"][0]["bbox"] = bbox  # type: ignore[index]
    root, _ = write_split(tmp_path, document)

    with pytest.raises(CardDValidationError, match=message):
        load_cardd_split(root, "train")


@pytest.mark.parametrize(
    "segmentation",
    [[], [[1, 1, 2, 2, 3]], [[1, 1, 21, 1, 3, 3]], {"counts": [], "size": [10, 20]}],
)
def test_malformed_or_out_of_bounds_mask_is_rejected(tmp_path: Path, segmentation: object) -> None:
    document = annotation_document()
    document["annotations"][0]["segmentation"] = segmentation  # type: ignore[index]
    root, _ = write_split(tmp_path, document)

    with pytest.raises(CardDValidationError, match="segmentation"):
        load_cardd_split(root, "train")


@pytest.mark.parametrize("file_name", ["../escape.jpg", "/absolute.jpg", "C:\\escape.jpg"])
def test_unsafe_image_path_is_rejected(tmp_path: Path, file_name: str) -> None:
    document = annotation_document()
    document["images"][0]["file_name"] = file_name  # type: ignore[index]
    root, _ = write_split(tmp_path, document)

    with pytest.raises(CardDValidationError, match="official split directory"):
        load_cardd_split(root, "train")


def test_missing_image_and_corrupt_json_are_rejected(tmp_path: Path) -> None:
    root, annotation_path = write_split(tmp_path)
    (root / "CarDD_COCO/train2017/one.jpg").unlink()
    with pytest.raises(CardDValidationError, match="regular image file"):
        load_cardd_split(root, "train")

    annotation_path.write_text("not JSON")
    with pytest.raises(CardDValidationError, match="cannot read"):
        load_cardd_split(root, "train")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("area", 0, "positive"), ("area", float("nan"), "finite"), ("iscrowd", 2, "0 or 1")],
)
def test_invalid_area_and_crowd_are_rejected(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    document = annotation_document()
    document["annotations"][0][field] = value  # type: ignore[index]
    root, _ = write_split(tmp_path, document)

    with pytest.raises(CardDValidationError, match=message):
        load_cardd_split(root, "train")
