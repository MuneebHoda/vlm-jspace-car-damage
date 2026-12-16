"""Read-only browser over members/alex_wu/experiments/results/*.json --
every result this project's scratch scripts and stages have already
written. Purely reads files already on disk; never runs the model, so
browsing results costs no local compute. See the Results tab.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "members" / "alex_wu" / "experiments" / "results"

_FILENAME_COLLAPSE = re.compile(r"[^a-z0-9]+")

# Top-level keys worth surfacing in the list view as a one-line teaser.
# Deliberately excludes big arrays (records/results/classes/per_image/...)
# -- those are for the detail view, not the list.
_PREVIEW_KEYS = ("overall_accuracy", "note", "total_wall_clock_seconds")


@dataclass(frozen=True)
class ResultFile:
    filename: str
    size_bytes: int
    modified_at: str
    preview: dict


def _safe_filename(filename: str) -> Path | None:
    """Resolves `filename` against RESULTS_DIR and refuses anything that
    would escape it (a `../` path, an absolute path) -- this is read from
    a request, so it has to be treated as untrusted input.
    """
    candidate = (RESULTS_DIR / filename).resolve()
    try:
        candidate.relative_to(RESULTS_DIR.resolve())
    except ValueError:
        return None
    return candidate


def list_results(directory: Path = RESULTS_DIR) -> list[ResultFile]:
    results: list[ResultFile] = []
    for path in sorted(directory.glob("*.json")):
        stat = path.stat()
        preview: dict = {}
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                preview = {k: data[k] for k in _PREVIEW_KEYS if k in data}
                if "_meta" in data and isinstance(data["_meta"], dict):
                    preview["_meta"] = data["_meta"]
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            preview = {"_unreadable": True}
        results.append(
            ResultFile(
                filename=path.name,
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                preview=preview,
            )
        )
    return results


def read_result(filename: str, directory: Path = RESULTS_DIR) -> dict | None:
    """Returns the full parsed JSON for one result file, or None if the
    filename is unsafe or doesn't exist. `directory` is accepted for
    tests; _safe_filename always resolves against the real RESULTS_DIR,
    so this only takes effect when directory == RESULTS_DIR.
    """
    path = _safe_filename(filename) if directory == RESULTS_DIR else (directory / filename)
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None


def save_result(data: dict, filename_hint: str, directory: Path = RESULTS_DIR) -> str:
    """Writes `data` as a new JSON file in `directory`, named from
    `filename_hint` (slugified, with a numeric suffix if that name is
    already taken). Returns the filename actually used, so the caller can
    immediately point a confirmed finding's evidence_files at it -- this
    is how Neuron Explorer and Batch Validation's "Save to Results"
    buttons turn a live run into a file list_results()/read_result() can
    already see, with no new read path needed.
    """
    directory.mkdir(parents=True, exist_ok=True)
    base = _FILENAME_COLLAPSE.sub("-", filename_hint.lower()).strip("-") or "result"
    filename = f"{base}.json"
    suffix = 2
    while (directory / filename).exists():
        filename = f"{base}-{suffix}.json"
        suffix += 1
    (directory / filename).write_text(json.dumps(data, indent=2))
    return filename
