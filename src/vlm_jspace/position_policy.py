"""Lightweight A9 control policy, usable without scientific packages."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

STUDY = "experiment-a9-position-coverage-v1"
VARIANTS = ("pooled_pooled", "image_pooled", "pooled_prediction", "image_prediction")
PUBLIC_FILES = frozenset(
    {"aggregate.json", "summary.md", "study.png", "study.svg", "execution.json", "provenance.json"}
)


def public_file(name: str, size: int) -> bool:
    return name in PUBLIC_FILES and Path(name).name == name and 0 <= size <= 10 * 1024**2


def needs_extension(
    start: datetime,
    end: datetime,
    now: datetime,
    complete: bool,
    estimated_remaining: float | None = None,
) -> bool:
    if complete or end <= now:
        return False
    remaining = (end - now).total_seconds()
    if remaining > (end - start).total_seconds() * 0.3:
        return False
    return estimated_remaining is None or estimated_remaining * 1.25 > remaining


def next_action(state: dict[str, Any]) -> str:
    if state.get("scientific_error"):
        return "preserve_and_report"
    if state.get("audited_archive_verified"):
        return "publish_public_and_cleanup"
    if state.get("raw_archive_verified"):
        return "audit_remote"
    if state.get("gpu_instance_present"):
        return "monitor"
    return "resume_fixed_workload"


class CompletionBudget:
    """Health/cancellation only; provider deadlines never become scientific time limits."""

    def __init__(self, root: Path, reserve_bytes: int = 16 * 1024**3) -> None:
        self.root = root
        self.reserve_bytes = reserve_bytes

    def check(self) -> None:
        if (self.root / "cancel-requested").exists():
            raise RuntimeError("explicit cancellation requested; preserve completed work")
        if shutil.disk_usage(self.root).free < self.reserve_bytes:
            raise OSError("A9 durable disk reserve exhausted")
