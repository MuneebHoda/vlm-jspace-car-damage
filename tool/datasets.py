"""Dataset registry. One entry today: the built-in CarDD dataset, scoped to
the images already verified safe for live use
(members/alex_wu/private/scratch_photo_prescreen.py's SAFE_DEMO_PHOTOS --
each one answered correctly 5/5 times on repeated generation). A real
"import your own dataset" flow is designed for but not built -- see
docs/neuron-tool-architecture.md's Status table.
"""

from __future__ import annotations

import random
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


DEFAULT_DATASET = CarDDDataset()
