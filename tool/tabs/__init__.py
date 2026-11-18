"""Tab registration. Each tab lives in its own directory under tool/tabs/
and exports a module-level TAB: TabSpec from its router.py. discover_tabs()
finds every tab automatically by walking this package -- adding a new tab
means adding a new directory here; app.py does not change. See
docs/neuron-tool-architecture.md's "The tab contract" section.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter


@dataclass(frozen=True)
class TabSpec:
    slug: str
    title: str
    router: APIRouter
    static_dir: Path


def discover_tabs() -> list[TabSpec]:
    tabs: list[TabSpec] = []
    package_dir = Path(__file__).parent
    for info in sorted(pkgutil.iter_modules([str(package_dir)]), key=lambda m: m.name):
        if not info.ispkg:
            continue
        module = importlib.import_module(f"{__name__}.{info.name}.router")
        tab = getattr(module, "TAB", None)
        if tab is None:
            raise RuntimeError(f"tool/tabs/{info.name}/router.py must export a module-level TAB: TabSpec")
        tabs.append(tab)
    return tabs
