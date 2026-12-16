"""Dataset registry. One entry today: the built-in CarDD dataset, scoped to
the images already verified safe for live use
(members/alex_wu/private/scratch_photo_prescreen.py's SAFE_DEMO_PHOTOS --
each one answered correctly 5/5 times on repeated generation). A real
"import your own dataset" flow is designed for but not built -- see
tool/docs/neuron-tool-architecture.md's Status table.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.private.scratch_photo_prescreen import SAFE_DEMO_PHOTOS
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split

_REPO_ROOT = Path(__file__).parent.parent
_DEV_CONFIG_PATH = _REPO_ROOT / "members" / "alex_wu" / "experiments" / "dev-alex.toml"
_SPLITS = ("train", "validation", "test")
_POOL_RANDOM_SEED = 0  # matches scratch_confusion_matrix.py / confusion_neuron_probe's own seed


class CarDDDataset:
    def __init__(self) -> None:
        config = load_config(_DEV_CONFIG_PATH)
        if config.paths.cardd_root is None:
            raise RuntimeError("set CARDD_ROOT before starting the tool")
        self.root = Path(config.paths.cardd_root)
        self._by_identity: dict[str, object] = {}
        self._pool_by_class: dict[str, list[str]] = {c: [] for c in CLASS_PROXY_WORDS}
        for split_name in _SPLITS:
            split = load_cardd_split(config.paths.cardd_root, split_name)
            for img in split.images:
                self._by_identity[img.identity] = img
                if img.eligible and len(img.labels) == 1 and img.labels[0] in self._pool_by_class:
                    self._pool_by_class[img.labels[0]].append(img.identity)

    def images_for_class(self, damage_class: str) -> list[str]:
        """Only the pre-screened safe list -- picking any image in the split
        works too (the model-backend side has no restriction), but the safe
        list is what's been verified to answer cleanly, so this is what the
        single-photo view offers. Batch runs use pool_for_class instead."""
        return SAFE_DEMO_PHOTOS.get(damage_class, [])

    def pool_for_class(self, damage_class: str, limit: int) -> list[str]:
        """Every single-label-eligible image for this class, across all 3
        splits (same no-leakage reasoning as scratch_confusion_matrix.py:
        a batch run doesn't select or verify neurons from this pool, so
        pulling from train/test carries no leakage risk), sampled down to
        `limit` with a fixed seed for reproducibility."""
        pool = sorted(self._pool_by_class.get(damage_class, []))
        if len(pool) <= limit:
            return pool
        return random.Random(_POOL_RANDOM_SEED).sample(pool, limit)

    def pool_size_for_class(self, damage_class: str) -> int:
        return len(self._pool_by_class.get(damage_class, []))

    def load_image(self, identity: str) -> Image.Image:
        info = self._by_identity[identity]
        return Image.open(self.root / info.relative_path).convert("RGB")

    def labels_for(self, identity: str) -> list[str]:
        return list(self._by_identity[identity].labels)  # type: ignore[attr-defined]

    def regions_for(self, identity: str) -> list[tuple[str, tuple[float, float, float, float]]]:
        """(damage class, (x, y, w, h)) per annotated region, in the
        original photo's own pixel coordinates -- draw these before
        resizing a thumbnail, same order as demo_app_swap_local.py's
        draw_boxes(), so the drawn boxes scale down with the image."""
        info = self._by_identity[identity]
        return [(region.category, region.bbox_xywh) for region in info.regions]  # type: ignore[attr-defined]

    # demo_app_swap_local.py's own SWAP_EXAMPLES selection, reproduced
    # (minus _SWAP_EXCLUDED_FILENAMES) against this repo's own CarDD validation split (same
    # instances_val2017.json) so the Word Swap tab offers the same
    # photos his demo did -- not the SAFE_DEMO_PHOTOS list every other
    # tab uses. These photos were never checked for 5/5 answer
    # correctness the way SAFE_DEMO_PHOTOS was -- that check doesn't
    # exist in his demo either, so this is faithful to his design, not a
    # gap in it.
    _SWAP_PINNED_FILENAMES = ("000857.jpg", "000910.jpg")
    # 000958 is a second shot of the car in 000957, so the gallery looked like
    # it had a duplicate; the next photo in the shuffled order takes its place.
    _SWAP_EXCLUDED_FILENAMES = ("000958.jpg",)
    _SWAP_EXAMPLES_PER_CLASS = 2
    _SWAP_BOX_FRAC_RANGE = (0.02, 0.6)
    _SWAP_RANDOM_SEED = 0

    def chenxin_swap_examples(self) -> list[str]:
        validation = [img for img in self._by_identity.values() if img.split == "validation"]  # type: ignore[attr-defined]
        by_filename = {img.relative_path.name: img for img in validation}  # type: ignore[attr-defined]
        examples = [
            by_filename[name].identity  # type: ignore[attr-defined]
            for name in self._SWAP_PINNED_FILENAMES
            if name in by_filename
        ]

        def box_frac(img: object) -> float:
            width, height = img.width, img.height  # type: ignore[attr-defined]
            area = sum(w * h for region in img.regions for (_, _, w, h) in [region.bbox_xywh])  # type: ignore[attr-defined]
            return area / (width * height)

        labels = sorted({label for img in validation for label in img.labels})  # type: ignore[attr-defined]
        for label in labels:
            candidates = sorted(
                img.identity  # type: ignore[attr-defined]
                for img in validation
                if img.labels == (label,)  # type: ignore[attr-defined]
                and self._SWAP_BOX_FRAC_RANGE[0] <= box_frac(img) <= self._SWAP_BOX_FRAC_RANGE[1]
            )
            random.Random(self._SWAP_RANDOM_SEED).shuffle(candidates)
            # filtered after the shuffle so every other pick stays the same
            skip = {
                by_filename[n].identity for n in self._SWAP_EXCLUDED_FILENAMES if n in by_filename
            }  # type: ignore[attr-defined]
            new_ones = [c for c in candidates if c not in examples and c not in skip][
                : self._SWAP_EXAMPLES_PER_CLASS
            ]
            examples += new_ones
        return examples


DEFAULT_DATASET = CarDDDataset()


_IMPORTED_REGISTRY_PATH = Path(__file__).parent / "imported_datasets.json"
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_datasets() -> list[dict]:
    """The built-in CarDD dataset, plus whatever's been imported locally
    via import_local_folder(). The registry is machine-local (gitignored:
    see .gitignore) -- a dataset one teammate imports doesn't appear for
    another, same as CARDD_ROOT itself already being a local path, not a
    git-shared one.
    """
    datasets = [
        {
            "id": "cardd",
            "name": "CarDD (built-in)",
            "description": "The project's one dataset today -- 6 damage classes, train/validation/test splits.",  # noqa: E501
        }
    ]
    datasets.extend(_load_imported_registry())
    return datasets


def _load_imported_registry() -> list[dict]:
    if not _IMPORTED_REGISTRY_PATH.exists():
        return []
    try:
        return json.loads(_IMPORTED_REGISTRY_PATH.read_text())
    except json.JSONDecodeError:
        return []


def import_local_folder(name: str, root_path: str) -> dict:
    """Registers a folder of images as a new dataset: one subdirectory per
    class, images directly inside each. Only registers metadata (id, name,
    root path, per-class image counts) -- NOT wired into the actual
    prediction path yet (CarDDDataset's pool_for_class/load_image are still
    the only thing batch-accuracy actually runs against). The dataset shows
    up in the picker and its counts are real; selecting it doesn't change
    what gets tested yet. That wiring is a follow-up, not part of this
    prototype pass.
    """
    root = Path(root_path)
    if not root.is_dir():
        raise ValueError(f"{root_path!r} is not a directory")

    classes: dict[str, int] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        n_images = sum(
            1 for f in child.iterdir() if f.is_file() and f.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if n_images > 0:
            classes[child.name] = n_images
    if not classes:
        raise ValueError(
            f"no subdirectories with images found under {root_path!r} -- expected one folder per class"  # noqa: E501
        )

    registry = _load_imported_registry()
    dataset_id = f"local-{len(registry) + 1}-{root.name}"
    entry = {
        "id": dataset_id,
        "name": name,
        "description": f"Imported {sum(classes.values())} images across {len(classes)} classes from {root_path}",  # noqa: E501
        "root_path": str(root),
        "classes": classes,
        "imported_at": datetime.now(UTC).isoformat(),
        "wired_in": False,
    }
    registry.append(entry)
    _IMPORTED_REGISTRY_PATH.write_text(json.dumps(registry, indent=2))
    return entry
