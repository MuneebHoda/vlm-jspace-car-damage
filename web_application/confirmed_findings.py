"""Shared "confirmed finding" library. Same storage pattern as
web_application/neuron_sets.py -- one JSON file per finding, git-committed and
git-shared, no database. A finding is only worth flagging here when there's
a real evidence chain behind it (crack/dent: confusion-matrix finding +
neuron probe + real-vs-random control -- see web_application/docs/neuron-tool-architecture.md's
non-goals), which is why it links to actual result files instead of
re-stating conclusions as free text alone.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

CONFIRMED_FINDINGS_DIR = Path(__file__).parent / "confirmed_findings"

_SLUG_COLLAPSE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ConfirmedFinding:
    slug: str
    title: str
    description: str
    evidence_files: list[str]
    author: str
    created_at: str


def _slugify(name: str) -> str:
    return _SLUG_COLLAPSE.sub("-", name.lower()).strip("-") or "finding"


def list_confirmed_findings(directory: Path = CONFIRMED_FINDINGS_DIR) -> list[ConfirmedFinding]:
    findings: list[ConfirmedFinding] = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text())
            evidence_files = data["evidence_files"]
            if not isinstance(evidence_files, list) or not all(
                isinstance(f, str) for f in evidence_files
            ):
                raise TypeError(f"evidence_files must be a list of strings, got {evidence_files!r}")
            findings.append(
                ConfirmedFinding(
                    slug=data["slug"],
                    title=data["title"],
                    description=data["description"],
                    evidence_files=evidence_files,
                    author=data["author"],
                    created_at=data["created_at"],
                )
            )
        except (json.JSONDecodeError, KeyError, TypeError, UnicodeDecodeError, OSError) as exc:
            print(f"confirmed_findings: skipping malformed file {path}: {exc}", file=sys.stderr)
    return findings


def save_confirmed_finding(
    *,
    title: str,
    description: str,
    evidence_files: list[str],
    author: str,
    directory: Path = CONFIRMED_FINDINGS_DIR,
) -> ConfirmedFinding:
    directory.mkdir(parents=True, exist_ok=True)
    base_slug = _slugify(title)
    slug = base_slug
    suffix = 2
    while (directory / f"{slug}.json").exists():
        slug = f"{base_slug}-{suffix}"
        suffix += 1

    record = ConfirmedFinding(
        slug=slug,
        title=title,
        description=description,
        evidence_files=evidence_files,
        author=author,
        created_at=datetime.now(UTC).isoformat(),
    )
    (directory / f"{slug}.json").write_text(json.dumps(asdict(record), indent=2))
    return record
