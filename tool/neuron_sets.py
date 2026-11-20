"""Shared neuron-set persistence. One JSON file per set under
tool/neuron_sets/, git-committed and git-shared -- no database, no live
sync. See tool/neuron_sets/README.md for the schema. Read/written by the
batch_validation tab; a future tab could reuse this the same way.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

NEURON_SETS_DIR = Path(__file__).parent / "neuron_sets"

_SLUG_COLLAPSE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class NeuronSet:
    slug: str
    name: str
    description: str
    layer: int
    neuron_ids: list[int]
    author: str
    created_at: str


def _slugify(name: str) -> str:
    return _SLUG_COLLAPSE.sub("-", name.lower()).strip("-")


def list_neuron_sets(directory: Path = NEURON_SETS_DIR) -> list[NeuronSet]:
    sets: list[NeuronSet] = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text())
            sets.append(
                NeuronSet(
                    slug=data["slug"],
                    name=data["name"],
                    description=data["description"],
                    layer=data["layer"],
                    neuron_ids=data["neuron_ids"],
                    author=data["author"],
                    created_at=data["created_at"],
                )
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            print(f"neuron_sets: skipping malformed file {path}: {exc}", file=sys.stderr)
    return sets


def save_neuron_set(
    *,
    name: str,
    description: str,
    layer: int,
    neuron_ids: list[int],
    author: str,
    directory: Path = NEURON_SETS_DIR,
) -> NeuronSet:
    directory.mkdir(parents=True, exist_ok=True)
    base_slug = _slugify(name)
    slug = base_slug
    suffix = 2
    while (directory / f"{slug}.json").exists():
        slug = f"{base_slug}-{suffix}"
        suffix += 1

    record = NeuronSet(
        slug=slug,
        name=name,
        description=description,
        layer=layer,
        neuron_ids=neuron_ids,
        author=author,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    (directory / f"{slug}.json").write_text(json.dumps(asdict(record), indent=2))
    return record
