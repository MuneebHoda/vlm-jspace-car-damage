"""Private CarDD research manifests and deterministic subset policy."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, TypeAlias, cast

from ..artifacts import atomic_write_json, stable_hash
from .audit import DatasetIntegrityAudit, ImageIntegrity
from .cardd import (
    EXPECTED_DAMAGE_CLASSES,
    CardDImage,
    CardDSplit,
    DamageClass,
    Region,
    Split,
)

MANIFEST_SCHEMA_VERSION = 1
FIT_CORPUS_SCHEMA_VERSION = 1
DEFAULT_SMOKE_SIZE = 6
DEFAULT_PILOT_SIZE = 30
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SPLITS: tuple[Split, ...] = ("train", "validation", "test")

ResearchRole: TypeAlias = Literal["concept_discovery", "validation_tuning", "final_evaluation"]
_ROLE_BY_SPLIT: dict[Split, ResearchRole] = {
    "train": "concept_discovery",
    "validation": "validation_tuning",
    "test": "final_evaluation",
}


class ManifestError(ValueError):
    """Raised when a private research manifest would be unsafe or inconsistent."""


@dataclass(frozen=True)
class ResizeTransform:
    """Reversible direct-resize geometry; source regions remain unchanged."""

    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    scale_x: float
    scale_y: float
    image_interpolation: str = "bicubic"
    mask_interpolation: str = "nearest"

    def __post_init__(self) -> None:
        if any(value <= 0 for value in (*self.original_size, *self.resized_size)):
            raise ManifestError("resize dimensions must be positive")
        expected_x = self.resized_size[0] / self.original_size[0]
        expected_y = self.resized_size[1] / self.original_size[1]
        if not (math.isclose(self.scale_x, expected_x) and math.isclose(self.scale_y, expected_y)):
            raise ManifestError("resize scales must agree with the recorded dimensions")

    @classmethod
    def between(
        cls, original_size: tuple[int, int], resized_size: tuple[int, int]
    ) -> ResizeTransform:
        return cls(
            original_size=original_size,
            resized_size=resized_size,
            scale_x=resized_size[0] / original_size[0],
            scale_y=resized_size[1] / original_size[1],
        )

    def resize_bbox(
        self, bbox_xywh: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        x, y, width, height = bbox_xywh
        return x * self.scale_x, y * self.scale_y, width * self.scale_x, height * self.scale_y

    def restore_bbox(
        self, bbox_xywh: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        x, y, width, height = bbox_xywh
        return x / self.scale_x, y / self.scale_y, width / self.scale_x, height / self.scale_y

    def resize_polygon(self, coordinates: Sequence[float]) -> tuple[float, ...]:
        return self._scale_polygon(coordinates, self.scale_x, self.scale_y)

    def restore_polygon(self, coordinates: Sequence[float]) -> tuple[float, ...]:
        return self._scale_polygon(coordinates, 1 / self.scale_x, 1 / self.scale_y)

    @staticmethod
    def _scale_polygon(
        coordinates: Sequence[float], scale_x: float, scale_y: float
    ) -> tuple[float, ...]:
        if len(coordinates) < 6 or len(coordinates) % 2:
            raise ManifestError("polygon must contain at least three x/y pairs")
        return tuple(
            coordinate * (scale_x if index % 2 == 0 else scale_y)
            for index, coordinate in enumerate(coordinates)
        )


@dataclass(frozen=True)
class ManifestImage:
    identity: str
    split: Split
    research_role: ResearchRole
    relative_path: str
    original_size: tuple[int, int]
    labels: tuple[DamageClass, ...]
    region_annotation_ids: tuple[int, ...]
    source_annotation_sha256: str
    source_content_sha256: str | None
    original_group_id: str
    eligible: bool
    exclusion_reasons: tuple[str, ...]
    resize_transform: ResizeTransform | None


@dataclass(frozen=True)
class ResearchSubsets:
    engineering_smoke: tuple[str, ...]
    exploratory_pilot: tuple[str, ...]
    concept_discovery: tuple[str, ...]
    validation_tuning: tuple[str, ...]
    final_evaluation: tuple[str, ...]


@dataclass(frozen=True)
class ResearchManifest:
    schema_version: int
    seed: int
    images: tuple[ManifestImage, ...]
    subsets: ResearchSubsets
    summaries: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return cast(dict[str, object], asdict(self))

    @property
    def sha256(self) -> str:
        return stable_hash(self.to_dict())


@dataclass(frozen=True)
class FitCorpusManifest:
    """Content-only inventory for a corpus that is independent of CarDD."""

    schema_version: int
    corpus_id: str
    sample_sha256: dict[str, str]
    sample_inventory_sha256: str
    cardd_images_included: bool = False
    cardd_captions_included: bool = False

    def to_dict(self) -> dict[str, object]:
        return cast(dict[str, object], asdict(self))

    @property
    def sha256(self) -> str:
        return stable_hash(self.to_dict())


def build_research_manifest(
    splits: Sequence[CardDSplit],
    audit: DatasetIntegrityAudit,
    *,
    seed: int,
    smoke_size: int = DEFAULT_SMOKE_SIZE,
    pilot_size: int = DEFAULT_PILOT_SIZE,
    resize_to: tuple[int, int] | None = None,
) -> ResearchManifest:
    """Combine validated annotations and bytes into one deterministic private manifest."""
    if seed < 0:
        raise ManifestError("seed must be non-negative")
    if smoke_size <= 0:
        raise ManifestError("smoke_size must be positive")
    if not 20 <= pilot_size <= 50:
        raise ManifestError("pilot_size must be between 20 and 50")
    by_split = {split.split: split for split in splits}
    if len(by_split) != len(splits) or set(by_split) != set(_SPLITS):
        raise ManifestError("exactly one train, validation, and test split is required")
    if any(_SHA256.fullmatch(split.annotation_sha256) is None for split in splits):
        raise ManifestError("source annotation hashes must be lowercase SHA-256")
    integrity = _integrity_by_identity(audit)
    source_images = tuple(image for split in _SPLITS for image in by_split[split].images)
    if set(integrity) != {image.identity for image in source_images}:
        raise ManifestError("integrity audit identities do not match the annotation splits")

    cross_split = {
        identity for group in audit.cross_split_exact_duplicates for identity in group.identities
    }
    records = tuple(
        _manifest_image(
            image,
            by_split[image.split].annotation_sha256,
            integrity[image.identity],
            audit,
            cross_split,
            resize_to,
        )
        for image in source_images
    )
    subsets = _build_subsets(records, seed=seed, smoke_size=smoke_size, pilot_size=pilot_size)
    return ResearchManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        seed=seed,
        images=records,
        subsets=subsets,
        summaries=_summaries(records, subsets, seed),
    )


def build_independent_fit_corpus_manifest(
    corpus_id: str,
    sample_sha256: Mapping[str, str],
    *,
    cardd_manifest: ResearchManifest,
) -> FitCorpusManifest:
    """Inventory a non-CarDD fit corpus and reject detectable dataset overlap."""
    if not corpus_id.strip() or not sample_sha256:
        raise ManifestError("fit corpus ID and samples are required")
    samples = dict(sorted(sample_sha256.items()))
    if any(not sample_id.strip() for sample_id in samples):
        raise ManifestError("fit corpus sample IDs must be non-empty")
    if any(_SHA256.fullmatch(digest) is None for digest in samples.values()):
        raise ManifestError("fit corpus sample hashes must be lowercase SHA-256")
    cardd_ids = {image.identity for image in cardd_manifest.images}
    cardd_hashes = {
        image.source_content_sha256
        for image in cardd_manifest.images
        if image.source_content_sha256 is not None
    }
    if cardd_ids.intersection(samples) or cardd_hashes.intersection(samples.values()):
        raise ManifestError("fit corpus must not contain a CarDD image identity or content hash")
    if any(sample_id.startswith(("train:", "validation:", "test:")) for sample_id in samples):
        raise ManifestError("fit corpus must not use CarDD-style split identities")
    return FitCorpusManifest(
        schema_version=FIT_CORPUS_SCHEMA_VERSION,
        corpus_id=corpus_id,
        sample_sha256=samples,
        sample_inventory_sha256=stable_hash(samples),
    )


def write_private_manifest(
    destination: str | Path, manifest: ResearchManifest | FitCorpusManifest
) -> Path:
    """Atomically write a manifest outside Git; licensed metadata stays private."""
    path = Path(destination).expanduser()
    if path.is_symlink() or _inside_git_worktree(path):
        raise ManifestError("private manifests must be written outside a Git working tree")
    atomic_write_json(path, manifest.to_dict())
    return path


def resize_region(
    region: Region, transform: ResizeTransform
) -> tuple[tuple[float, float, float, float], tuple[tuple[float, ...], ...]]:
    """Return resized geometry without mutating or replacing the source region."""
    return (
        transform.resize_bbox(region.bbox_xywh),
        tuple(transform.resize_polygon(polygon) for polygon in region.polygons),
    )


def _integrity_by_identity(audit: DatasetIntegrityAudit) -> dict[str, ImageIntegrity]:
    result = {image.identity: image for image in audit.images}
    if len(result) != len(audit.images):
        raise ManifestError("integrity audit image identities must be unique")
    return result


def _manifest_image(
    image: CardDImage,
    annotation_sha256: str,
    integrity: ImageIntegrity,
    audit: DatasetIntegrityAudit,
    cross_split: set[str],
    resize_to: tuple[int, int] | None,
) -> ManifestImage:
    if (
        integrity.split != image.split
        or integrity.relative_path != image.relative_path
        or integrity.expected_size != (image.width, image.height)
    ):
        raise ManifestError(f"integrity metadata differs for {image.identity}")
    reasons = list(image.exclusion_reasons)
    if integrity.decode_error is not None:
        reasons.append("image_decode_failed")
    if integrity.actual_size is not None and integrity.actual_size != integrity.expected_size:
        reasons.append("metadata_dimension_mismatch")
    if image.identity in cross_split:
        reasons.append("cross_split_exact_duplicate")
    if integrity.content_sha256 is None:
        reasons.append("missing_content_hash")
    if image.identity in audit.research_ineligible_identities and not reasons:
        reasons.append("integrity_audit_ineligible")
    exclusions = tuple(dict.fromkeys(reasons))
    content_hash = integrity.content_sha256
    if content_hash is not None and _SHA256.fullmatch(content_hash) is None:
        raise ManifestError(f"invalid source content hash for {image.identity}")
    transform = (
        ResizeTransform.between((image.width, image.height), resize_to)
        if resize_to is not None
        else None
    )
    return ManifestImage(
        identity=image.identity,
        split=image.split,
        research_role=_ROLE_BY_SPLIT[image.split],
        relative_path=image.relative_path.as_posix(),
        original_size=(image.width, image.height),
        labels=image.labels,
        region_annotation_ids=tuple(region.annotation_id for region in image.regions),
        source_annotation_sha256=annotation_sha256,
        source_content_sha256=content_hash,
        original_group_id=f"sha256:{content_hash}"
        if content_hash
        else f"identity:{image.identity}",
        eligible=not exclusions,
        exclusion_reasons=exclusions,
        resize_transform=transform,
    )


def _build_subsets(
    records: tuple[ManifestImage, ...], *, seed: int, smoke_size: int, pilot_size: int
) -> ResearchSubsets:
    train = _one_per_group(
        (record for record in records if record.split == "train" and record.eligible),
        seed,
        "development",
    )
    smoke = _coverage_sample(train, smoke_size)
    smoke_groups = {record.original_group_id for record in smoke}
    pilot_pool = tuple(record for record in train if record.original_group_id not in smoke_groups)
    pilot = _coverage_sample(pilot_pool, pilot_size)
    used_groups = smoke_groups | {record.original_group_id for record in pilot}
    discovery = tuple(record for record in train if record.original_group_id not in used_groups)
    validation = tuple(
        record for record in records if record.split == "validation" and record.eligible
    )
    final = tuple(record for record in records if record.split == "test" and record.eligible)
    result = ResearchSubsets(
        engineering_smoke=tuple(record.identity for record in smoke),
        exploratory_pilot=tuple(record.identity for record in pilot),
        concept_discovery=tuple(record.identity for record in discovery),
        validation_tuning=tuple(record.identity for record in validation),
        final_evaluation=tuple(record.identity for record in final),
    )
    _validate_group_assignments(records, result)
    return result


def _one_per_group(
    records: Iterable[ManifestImage], seed: int, scope: str
) -> tuple[ManifestImage, ...]:
    ranked = sorted(
        records,
        key=lambda record: stable_hash({"identity": record.identity, "scope": scope, "seed": seed}),
    )
    result: list[ManifestImage] = []
    seen: set[str] = set()
    for record in ranked:
        if record.original_group_id not in seen:
            result.append(record)
            seen.add(record.original_group_id)
    return tuple(result)


def _coverage_sample(
    candidates: tuple[ManifestImage, ...], requested_size: int
) -> tuple[ManifestImage, ...]:
    remaining = list(candidates)
    selected: list[ManifestImage] = []
    uncovered = set(EXPECTED_DAMAGE_CLASSES)
    while remaining and len(selected) < requested_size:
        best = max(
            range(len(remaining)), key=lambda index: len(set(remaining[index].labels) & uncovered)
        )
        record = remaining.pop(best)
        selected.append(record)
        uncovered.difference_update(record.labels)
    return tuple(selected)


def _validate_group_assignments(
    records: tuple[ManifestImage, ...], subsets: ResearchSubsets
) -> None:
    by_identity = {record.identity: record for record in records}
    owners: dict[str, str] = {}
    for name, identities in asdict(subsets).items():
        for identity in identities:
            group = by_identity[identity].original_group_id
            previous = owners.setdefault(group, name)
            if previous != name:
                raise ManifestError("one original-image group crosses research subsets")


def _summaries(
    records: tuple[ManifestImage, ...], subsets: ResearchSubsets, seed: int
) -> dict[str, object]:
    per_split: dict[str, object] = {}
    for split in _SPLITS:
        selected = tuple(record for record in records if record.split == split)
        eligible = tuple(record for record in selected if record.eligible)
        per_split[split] = {
            "total": len(selected),
            "eligible": len(eligible),
            "ineligible": len(selected) - len(eligible),
            "single_damage_eligible": sum(len(record.labels) == 1 for record in eligible),
            "multi_damage_eligible": sum(len(record.labels) > 1 for record in eligible),
            "per_class": {
                damage_class: {
                    "all": sum(damage_class in record.labels for record in selected),
                    "eligible": sum(damage_class in record.labels for record in eligible),
                }
                for damage_class in EXPECTED_DAMAGE_CLASSES
            },
            "cooccurrence_eligible": {
                left: {
                    right: sum(
                        left in record.labels and right in record.labels for record in eligible
                    )
                    for right in EXPECTED_DAMAGE_CLASSES
                }
                for left in EXPECTED_DAMAGE_CLASSES
            },
            "exclusion_reasons": dict(
                sorted(
                    Counter(
                        reason for record in selected for reason in record.exclusion_reasons
                    ).items()
                )
            ),
        }
    return {
        "per_split": per_split,
        "class_present_absent": _class_present_absent(records, subsets, seed),
        "subset_class_counts": {
            name: _class_counts(records, identities) for name, identities in asdict(subsets).items()
        },
    }


def _class_present_absent(
    records: tuple[ManifestImage, ...], subsets: ResearchSubsets, seed: int
) -> dict[str, object]:
    result: dict[str, object] = {}
    role_identities = {
        "concept_discovery": set(subsets.concept_discovery),
        "validation_tuning": set(subsets.validation_tuning),
        "final_evaluation": set(subsets.final_evaluation),
    }
    for damage_class in EXPECTED_DAMAGE_CLASSES:
        roles: dict[str, object] = {}
        for role in _ROLE_BY_SPLIT.values():
            eligible = tuple(
                record
                for record in records
                if record.identity in role_identities[role] and record.eligible
            )
            present = _ranked(
                (record for record in eligible if damage_class in record.labels),
                seed,
                f"{role}:{damage_class}:present",
            )
            absent = _ranked(
                (record for record in eligible if damage_class not in record.labels),
                seed,
                f"{role}:{damage_class}:absent",
            )
            matched = min(len(present), len(absent))
            roles[role] = {
                "present_eligible": len(present),
                "absent_eligible": len(absent),
                "matched_per_side": matched,
                "matched_present": [record.identity for record in present[:matched]],
                "matched_absent": [record.identity for record in absent[:matched]],
            }
        result[damage_class] = roles
    return result


def _ranked(records: Iterable[ManifestImage], seed: int, scope: str) -> tuple[ManifestImage, ...]:
    return tuple(
        sorted(
            records,
            key=lambda record: stable_hash(
                {"identity": record.identity, "scope": scope, "seed": seed}
            ),
        )
    )


def _class_counts(records: tuple[ManifestImage, ...], identities: Sequence[str]) -> dict[str, int]:
    selected = {identity for identity in identities}
    return {
        damage_class: sum(
            record.identity in selected and damage_class in record.labels for record in records
        )
        for damage_class in EXPECTED_DAMAGE_CLASSES
    }


def _inside_git_worktree(destination: Path) -> bool:
    parent = destination.resolve(strict=False).parent
    return any((candidate / ".git").exists() for candidate in (parent, *parent.parents))
