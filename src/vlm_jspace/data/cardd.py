"""Strict CarDD COCO annotation loading with image-level multi-label records."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal, TypeAlias

from ..artifacts import sha256_file

DamageClass: TypeAlias = Literal[
    "dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"
]
Split: TypeAlias = Literal["train", "validation", "test"]
EXPECTED_DAMAGE_CLASSES: tuple[DamageClass, ...] = (
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat",
)
_SPLIT_PATHS: dict[Split, tuple[Path, Path]] = {
    "train": (Path("CarDD_COCO/annotations/instances_train2017.json"), Path("train2017")),
    "validation": (
        Path("CarDD_COCO/annotations/instances_val2017.json"),
        Path("val2017"),
    ),
    "test": (Path("CarDD_COCO/annotations/instances_test2017.json"), Path("test2017")),
}


class CardDValidationError(ValueError):
    """Raised when CarDD annotations violate the expected COCO boundary."""


@dataclass(frozen=True)
class Category:
    category_id: int
    name: DamageClass


@dataclass(frozen=True)
class Region:
    annotation_id: int
    category_id: int
    category: DamageClass
    bbox_xywh: tuple[float, float, float, float]
    area: float
    polygons: tuple[tuple[float, ...], ...]
    is_crowd: bool
    attributes: dict[str, object]


@dataclass(frozen=True)
class CardDImage:
    image_id: int
    split: Split
    relative_path: Path
    width: int
    height: int
    labels: tuple[DamageClass, ...]
    regions: tuple[Region, ...]
    eligible: bool
    exclusion_reasons: tuple[str, ...]

    @property
    def identity(self) -> str:
        """COCO IDs are annotation-file scoped, so include the split."""
        return f"{self.split}:{self.image_id}"


@dataclass(frozen=True)
class CardDSplit:
    split: Split
    annotation_sha256: str
    categories: tuple[Category, ...]
    images: tuple[CardDImage, ...]


def load_cardd_split(cardd_root: str | Path, split: Split) -> CardDSplit:
    """Load one official split while preserving every instance region."""
    root = Path(cardd_root).expanduser()
    annotation_relative, image_directory = _SPLIT_PATHS[split]
    annotation_path = root / annotation_relative
    image_root = root / "CarDD_COCO" / image_directory
    if not annotation_path.is_file() or not image_root.is_dir():
        raise CardDValidationError(f"missing CarDD {split} annotation or image directory")
    try:
        raw: object = json.loads(annotation_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CardDValidationError(f"cannot read CarDD {split} annotations") from exc
    document = _mapping(raw, "annotation document")
    category_by_id, categories = _parse_categories(document.get("categories"))
    image_records = _parse_images(document.get("images"), root, image_root, split)
    regions = _parse_regions(document.get("annotations"), image_records, category_by_id)

    images: list[CardDImage] = []
    for image_id, image in sorted(image_records.items()):
        image_regions = tuple(sorted(regions[image_id], key=lambda item: item.annotation_id))
        present = {region.category for region in image_regions}
        labels = tuple(name for name in EXPECTED_DAMAGE_CLASSES if name in present)
        exclusions = () if labels else ("no_damage_annotations",)
        images.append(
            CardDImage(
                image_id=image_id,
                split=split,
                relative_path=image.relative_path,
                width=image.width,
                height=image.height,
                labels=labels,
                regions=image_regions,
                eligible=bool(labels),
                exclusion_reasons=exclusions,
            )
        )
    return CardDSplit(
        split=split,
        annotation_sha256=sha256_file(annotation_path),
        categories=categories,
        images=tuple(images),
    )


@dataclass(frozen=True)
class _Image:
    relative_path: Path
    width: int
    height: int


def _parse_categories(value: object) -> tuple[dict[int, DamageClass], tuple[Category, ...]]:
    records = _list(value, "categories")
    by_id: dict[int, DamageClass] = {}
    by_name: dict[str, Category] = {}
    for index, value in enumerate(records):
        record = _mapping(value, f"categories[{index}]")
        category_id = _integer(record.get("id"), f"categories[{index}].id")
        name = record.get("name")
        if not isinstance(name, str) or name not in EXPECTED_DAMAGE_CLASSES:
            raise CardDValidationError(f"categories[{index}].name is not a CarDD damage class")
        if category_id in by_id or name in by_name:
            raise CardDValidationError("category IDs and names must be unique")
        typed_name: DamageClass = name
        category = Category(category_id, typed_name)
        by_id[category_id] = typed_name
        by_name[name] = category
    missing = set(EXPECTED_DAMAGE_CLASSES) - by_name.keys()
    if missing:
        raise CardDValidationError(f"missing CarDD category name(s): {', '.join(sorted(missing))}")
    return by_id, tuple(by_name[name] for name in EXPECTED_DAMAGE_CLASSES)


def _parse_images(value: object, root: Path, image_root: Path, split: Split) -> dict[int, _Image]:
    records = _list(value, "images")
    images: dict[int, _Image] = {}
    names: set[str] = set()
    for index, value in enumerate(records):
        record = _mapping(value, f"images[{index}]")
        image_id = _integer(record.get("id"), f"images[{index}].id")
        width = _positive_integer(record.get("width"), f"images[{index}].width")
        height = _positive_integer(record.get("height"), f"images[{index}].height")
        file_name = _safe_relative_file(record.get("file_name"), f"images[{index}].file_name")
        normalized_name = file_name.as_posix().casefold()
        if image_id in images or normalized_name in names:
            raise CardDValidationError("image IDs and file names must be unique within a split")
        image_path = image_root / file_name
        if image_path.is_symlink() or not image_path.is_file():
            raise CardDValidationError(f"images[{index}] does not reference a regular image file")
        images[image_id] = _Image(
            relative_path=image_path.relative_to(root), width=width, height=height
        )
        names.add(normalized_name)
    if not images:
        raise CardDValidationError("images must not be empty")
    return images


def _parse_regions(
    value: object,
    images: Mapping[int, _Image],
    category_by_id: Mapping[int, DamageClass],
) -> defaultdict[int, list[Region]]:
    records = _list(value, "annotations")
    regions: defaultdict[int, list[Region]] = defaultdict(list)
    annotation_ids: set[int] = set()
    for index, value in enumerate(records):
        name = f"annotations[{index}]"
        record = _mapping(value, name)
        annotation_id = _integer(record.get("id"), f"{name}.id")
        image_id = _integer(record.get("image_id"), f"{name}.image_id")
        category_id = _integer(record.get("category_id"), f"{name}.category_id")
        if annotation_id in annotation_ids:
            raise CardDValidationError("annotation IDs must be unique within a split")
        if image_id not in images:
            raise CardDValidationError(f"{name}.image_id references an unknown image")
        if category_id not in category_by_id:
            raise CardDValidationError(f"{name}.category_id references an unknown category")
        image = images[image_id]
        bbox = _bbox(record.get("bbox"), image, name)
        area = _number(record.get("area"), f"{name}.area")
        if area <= 0:
            raise CardDValidationError(f"{name}.area must be positive")
        polygons = _polygons(record.get("segmentation"), image, name)
        is_crowd = _integer(record.get("iscrowd"), f"{name}.iscrowd")
        if is_crowd not in {0, 1}:
            raise CardDValidationError(f"{name}.iscrowd must be 0 or 1")
        attributes = _mapping(record.get("attributes", {}), f"{name}.attributes")
        regions[image_id].append(
            Region(
                annotation_id=annotation_id,
                category_id=category_id,
                category=category_by_id[category_id],
                bbox_xywh=bbox,
                area=area,
                polygons=polygons,
                is_crowd=bool(is_crowd),
                attributes=dict(attributes),
            )
        )
        annotation_ids.add(annotation_id)
    return regions


def _bbox(value: object, image: _Image, name: str) -> tuple[float, float, float, float]:
    values = _numbers(value, f"{name}.bbox")
    if len(values) != 4:
        raise CardDValidationError(f"{name}.bbox must contain x, y, width, height")
    x, y, width, height = values
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise CardDValidationError(f"{name}.bbox must have non-negative origin and positive size")
    if x + width > image.width + 1e-6 or y + height > image.height + 1e-6:
        raise CardDValidationError(f"{name}.bbox exceeds image bounds")
    return x, y, width, height


def _polygons(value: object, image: _Image, name: str) -> tuple[tuple[float, ...], ...]:
    polygons = _list(value, f"{name}.segmentation")
    if not polygons:
        raise CardDValidationError(f"{name}.segmentation must contain at least one polygon")
    result: list[tuple[float, ...]] = []
    for polygon_index, polygon in enumerate(polygons):
        coordinates = _numbers(polygon, f"{name}.segmentation[{polygon_index}]")
        if len(coordinates) < 6 or len(coordinates) % 2:
            raise CardDValidationError(
                f"{name}.segmentation[{polygon_index}] must contain at least three x/y pairs"
            )
        if any(
            x < 0 or x > image.width or y < 0 or y > image.height
            for x, y in zip(coordinates[::2], coordinates[1::2], strict=True)
        ):
            raise CardDValidationError(f"{name}.segmentation[{polygon_index}] exceeds image bounds")
        result.append(tuple(coordinates))
    return tuple(result)


def _safe_relative_file(value: object, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise CardDValidationError(f"{name} must be a non-empty relative path")
    normalized = value.replace("\\", "/")
    posix = PurePosixPath(normalized)
    windows = PureWindowsPath(normalized)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts:
        raise CardDValidationError(f"{name} must remain inside its official split directory")
    parts = tuple(part for part in posix.parts if part not in {"", "."})
    if not parts:
        raise CardDValidationError(f"{name} must name a file")
    return Path(*parts)


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise CardDValidationError(f"{name} must be an object")
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise CardDValidationError(f"{name} must be an array")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CardDValidationError(f"{name} must be an integer")
    return value


def _positive_integer(value: object, name: str) -> int:
    result = _integer(value, name)
    if result <= 0:
        raise CardDValidationError(f"{name} must be positive")
    return result


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CardDValidationError(f"{name} must be a finite number")
    return float(value)


def _numbers(value: object, name: str) -> list[float]:
    return [_number(item, f"{name}[{index}]") for index, item in enumerate(_list(value, name))]
