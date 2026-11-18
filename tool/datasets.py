"""Dataset registry. One entry today: the built-in CarDD dataset, scoped to
the images already verified safe for live use
(members/alex_wu/private/scratch_photo_prescreen.py's SAFE_DEMO_PHOTOS --
each one answered correctly 5/5 times on repeated generation). A real
"import your own dataset" flow is designed for but not built -- see
docs/neuron-tool-architecture.md's Status table.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from members.alex_wu.private.scratch_photo_prescreen import SAFE_DEMO_PHOTOS
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split

_REPO_ROOT = Path(__file__).parent.parent
_DEV_CONFIG_PATH = _REPO_ROOT / "members" / "alex_wu" / "experiments" / "dev-alex.toml"


class CarDDDataset:
    def __init__(self) -> None:
        config = load_config(_DEV_CONFIG_PATH)
        if config.paths.cardd_root is None:
            raise RuntimeError("set CARDD_ROOT before starting the tool")
        self.root = Path(config.paths.cardd_root)
        self._by_identity: dict[str, object] = {}
        for split_name in ("train", "validation", "test"):
            split = load_cardd_split(config.paths.cardd_root, split_name)
            for img in split.images:
                self._by_identity[img.identity] = img

    def images_for_class(self, damage_class: str) -> list[str]:
        """Only the pre-screened safe list for now -- picking any image in
        the split works too (the model-backend side has no restriction),
        but the safe list is what's been verified to answer cleanly, so the
        tool only offers those until there's a reason to widen it."""
        return SAFE_DEMO_PHOTOS.get(damage_class, [])

    def load_image(self, identity: str) -> Image.Image:
        info = self._by_identity[identity]
        return Image.open(self.root / info.relative_path).convert("RGB")


DEFAULT_DATASET = CarDDDataset()
