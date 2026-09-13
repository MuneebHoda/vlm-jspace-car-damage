"""Read-only image-byte and split-integrity checks for CarDD."""

from __future__ import annotations

import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ..artifacts import sha256_file
from .cardd import CardDImage, Split, load_cardd_split

DEFAULT_NEAR_DISTANCE = 6
DEFAULT_MAX_CANDIDATES = 1_000
MAX_AUDIT_IMAGES = 10_000
_SPLITS: tuple[Split, ...] = ("train", "validation", "test")
_SPLIT_ORDER = {split: index for index, split in enumerate(_SPLITS)}
_SUPPORTED_FORMATS = {"JPEG", "PNG"}


class IntegrityAuditError(ValueError):
    """Raised when an integrity audit cannot run safely."""


@dataclass(frozen=True)
class ImageIntegrity:
    identity: str
    split: Split
    relative_path: Path
    expected_size: tuple[int, int]
    actual_size: tuple[int, int] | None
    content_sha256: str | None
    perceptual_hash: str | None
    decode_error: str | None


@dataclass(frozen=True)
class ExactDuplicateGroup:
    content_sha256: str
    identities: tuple[str, ...]
    splits: tuple[Split, ...]

    @property
    def crosses_splits(self) -> bool:
        return len(set(self.splits)) > 1

    def to_dict(self) -> dict[str, object]:
        return {
            "content_sha256": self.content_sha256,
            "identities": list(self.identities),
            "splits": list(self.splits),
        }


@dataclass(frozen=True)
class NearDuplicateCandidate:
    left_identity: str
    right_identity: str
    split_relationship: str
    hamming_distance: int

    def to_dict(self) -> dict[str, object]:
        return {
            "hamming_distance": self.hamming_distance,
            "left_identity": self.left_identity,
            "right_identity": self.right_identity,
            "split_relationship": self.split_relationship,
        }


@dataclass(frozen=True)
class SplitIntegritySummary:
    split: Split
    total_images: int
    decoded_images: int
    corrupt_images: int
    dimension_mismatches: int

    def to_dict(self) -> dict[str, object]:
        return {
            "corrupt_images": self.corrupt_images,
            "decoded_images": self.decoded_images,
            "dimension_mismatches": self.dimension_mismatches,
            "split": self.split,
            "total_images": self.total_images,
        }


@dataclass(frozen=True)
class DatasetIntegrityAudit:
    images: tuple[ImageIntegrity, ...]
    split_summaries: tuple[SplitIntegritySummary, ...]
    exact_duplicate_groups: tuple[ExactDuplicateGroup, ...]
    near_duplicate_candidates: tuple[NearDuplicateCandidate, ...]
    near_candidate_counts: dict[str, int]
    near_distance: int
    near_candidates_truncated: bool
    research_ineligible_identities: tuple[str, ...]

    @property
    def total_images(self) -> int:
        return len(self.images)

    @property
    def decoded_images(self) -> int:
        return sum(image.decode_error is None for image in self.images)

    @property
    def corrupt_images(self) -> tuple[ImageIntegrity, ...]:
        return tuple(image for image in self.images if image.decode_error is not None)

    @property
    def dimension_mismatches(self) -> tuple[ImageIntegrity, ...]:
        return tuple(
            image
            for image in self.images
            if image.actual_size is not None and image.actual_size != image.expected_size
        )

    @property
    def cross_split_exact_duplicates(self) -> tuple[ExactDuplicateGroup, ...]:
        return tuple(group for group in self.exact_duplicate_groups if group.crosses_splits)

    def to_dict(self) -> dict[str, object]:
        return {
            "corrupt_images": [image.identity for image in self.corrupt_images],
            "cross_split_exact_duplicates": [
                group.to_dict() for group in self.cross_split_exact_duplicates
            ],
            "decoded_images": self.decoded_images,
            "dimension_mismatches": [
                {
                    "actual_size": list(image.actual_size or ()),
                    "expected_size": list(image.expected_size),
                    "identity": image.identity,
                }
                for image in self.dimension_mismatches
            ],
            "exact_duplicate_groups": [group.to_dict() for group in self.exact_duplicate_groups],
            "near_duplicates": {
                "candidate_counts": self.near_candidate_counts,
                "candidates": [item.to_dict() for item in self.near_duplicate_candidates],
                "hamming_distance_threshold": self.near_distance,
                "reported_candidates_truncated": self.near_candidates_truncated,
            },
            "research_ineligible_identities": list(self.research_ineligible_identities),
            "splits": [summary.to_dict() for summary in self.split_summaries],
            "total_images": self.total_images,
        }


def audit_cardd_integrity(
    cardd_root: str | Path,
    *,
    near_distance: int = DEFAULT_NEAR_DISTANCE,
    max_near_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> DatasetIntegrityAudit:
    """Decode, hash, and compare all official images without changing their splits."""
    if not 0 <= near_distance <= 64:
        raise IntegrityAuditError("near_distance must be between 0 and 64")
    if max_near_candidates < 0:
        raise IntegrityAuditError("max_near_candidates must be non-negative")
    root = Path(cardd_root).expanduser()
    images = tuple(image for split in _SPLITS for image in load_cardd_split(root, split).images)
    if len(images) > MAX_AUDIT_IMAGES:
        raise IntegrityAuditError(f"integrity audit is limited to {MAX_AUDIT_IMAGES} images")

    integrity = tuple(_inspect_image(root, image) for image in images)
    exact_groups = _exact_duplicate_groups(integrity)
    near_candidates, near_counts, truncated = _near_duplicate_candidates(
        integrity,
        near_distance=near_distance,
        max_candidates=max_near_candidates,
    )
    cross_split_identities = {
        identity for group in exact_groups if group.crosses_splits for identity in group.identities
    }
    invalid_identities = {
        image.identity
        for image in integrity
        if image.decode_error is not None
        or (image.actual_size is not None and image.actual_size != image.expected_size)
    }
    split_summaries = tuple(_split_summary(split, integrity) for split in _SPLITS)
    return DatasetIntegrityAudit(
        images=integrity,
        split_summaries=split_summaries,
        exact_duplicate_groups=exact_groups,
        near_duplicate_candidates=near_candidates,
        near_candidate_counts=near_counts,
        near_distance=near_distance,
        near_candidates_truncated=truncated,
        research_ineligible_identities=tuple(sorted(cross_split_identities | invalid_identities)),
    )


def _inspect_image(root: Path, image: CardDImage) -> ImageIntegrity:
    path = root / image.relative_path
    try:
        content_hash = sha256_file(path)
    except OSError:
        return ImageIntegrity(
            identity=image.identity,
            split=image.split,
            relative_path=image.relative_path,
            expected_size=(image.width, image.height),
            actual_size=None,
            content_sha256=None,
            perceptual_hash=None,
            decode_error="unreadable_image_bytes",
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as decoded:
                if decoded.format not in _SUPPORTED_FORMATS:
                    raise IntegrityAuditError("unsupported image format")
                actual_size = decoded.size
                decoded.load()
                perceptual_hash = _difference_hash(decoded)
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        IntegrityAuditError,
        OSError,
        SyntaxError,
        UnidentifiedImageError,
        ValueError,
    ):
        return ImageIntegrity(
            identity=image.identity,
            split=image.split,
            relative_path=image.relative_path,
            expected_size=(image.width, image.height),
            actual_size=None,
            content_sha256=content_hash,
            perceptual_hash=None,
            decode_error="unreadable_or_corrupt_image",
        )
    return ImageIntegrity(
        identity=image.identity,
        split=image.split,
        relative_path=image.relative_path,
        expected_size=(image.width, image.height),
        actual_size=actual_size,
        content_sha256=content_hash,
        perceptual_hash=perceptual_hash,
        decode_error=None,
    )


def _difference_hash(image: Image.Image) -> str:
    gray = image.convert("L")
    try:
        reduced = gray.resize((9, 8), Image.Resampling.LANCZOS)
        try:
            pixels = reduced.tobytes()
        finally:
            reduced.close()
    finally:
        gray.close()
    bits = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            bits = (bits << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return f"{bits:016x}"


def _exact_duplicate_groups(
    images: tuple[ImageIntegrity, ...],
) -> tuple[ExactDuplicateGroup, ...]:
    by_hash: defaultdict[str, list[ImageIntegrity]] = defaultdict(list)
    for image in images:
        if image.content_sha256 is not None:
            by_hash[image.content_sha256].append(image)
    return tuple(
        ExactDuplicateGroup(
            content_sha256=content_hash,
            identities=tuple(image.identity for image in group),
            splits=tuple(image.split for image in group),
        )
        for content_hash, group in sorted(by_hash.items())
        if len(group) > 1
    )


def _near_duplicate_candidates(
    images: tuple[ImageIntegrity, ...],
    *,
    near_distance: int,
    max_candidates: int,
) -> tuple[tuple[NearDuplicateCandidate, ...], dict[str, int], bool]:
    comparable = tuple(image for image in images if image.perceptual_hash is not None)
    candidates: list[NearDuplicateCandidate] = []
    counts: Counter[str] = Counter()
    total_candidates = 0
    # ponytail: exhaustive comparison is simple and bounded at 10k images;
    # index hashes if that ceiling grows.
    for left_index, left in enumerate(comparable):
        for right in comparable[left_index + 1 :]:
            if left.content_sha256 == right.content_sha256:
                continue
            distance = (
                int(left.perceptual_hash or "", 16) ^ int(right.perceptual_hash or "", 16)
            ).bit_count()
            if distance > near_distance:
                continue
            relationship = _split_relationship(left.split, right.split)
            counts[relationship] += 1
            total_candidates += 1
            if len(candidates) < max_candidates:
                candidates.append(
                    NearDuplicateCandidate(
                        left_identity=left.identity,
                        right_identity=right.identity,
                        split_relationship=relationship,
                        hamming_distance=distance,
                    )
                )
    return tuple(candidates), dict(sorted(counts.items())), total_candidates > len(candidates)


def _split_relationship(left: Split, right: Split) -> str:
    if _SPLIT_ORDER[left] <= _SPLIT_ORDER[right]:
        return f"{left}:{right}"
    return f"{right}:{left}"


def _split_summary(split: Split, images: tuple[ImageIntegrity, ...]) -> SplitIntegritySummary:
    selected = tuple(image for image in images if image.split == split)
    return SplitIntegritySummary(
        split=split,
        total_images=len(selected),
        decoded_images=sum(image.decode_error is None for image in selected),
        corrupt_images=sum(image.decode_error is not None for image in selected),
        dimension_mismatches=sum(
            image.actual_size is not None and image.actual_size != image.expected_size
            for image in selected
        ),
    )
