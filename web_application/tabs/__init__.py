"""Tab registration. Each tab lives in its own directory under web_application/tabs/
and exports a module-level TAB: TabSpec from its router.py. discover_tabs()
finds every tab automatically by walking this package -- adding a new tab
means adding a new directory here; app.py does not change. See
web_application/docs/neuron-tool-architecture.md's "The tab contract" section.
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


# Nav/overview order: small single-image experiment first, then the
# large-scale one, then the read-only browser -- the order a visitor should
# actually work through them in, not alphabetical by directory name. A new
# tab's slug not listed here just lands at the end, so adding a tab still
# doesn't require editing this file's ordering -- only a deliberate reorder does.
_DISPLAY_ORDER = [
    "neuron-flow",
    "neuron-explorer",
    "batch-validation",
    "results",
    "jspace-explorer",
    "word-swap",
]


def discover_tabs() -> list[TabSpec]:
    tabs: list[TabSpec] = []
    package_dir = Path(__file__).parent
    for info in sorted(pkgutil.iter_modules([str(package_dir)]), key=lambda m: m.name):
        if not info.ispkg:
            continue
        module = importlib.import_module(f"{__name__}.{info.name}.router")
        tab = getattr(module, "TAB", None)
        if tab is None:
            raise RuntimeError(
                f"web_application/tabs/{info.name}/router.py must export a "
                "module-level TAB: TabSpec"
            )
        tabs.append(tab)

    def sort_key(tab: TabSpec) -> tuple[int, str]:
        if tab.slug in _DISPLAY_ORDER:
            return (_DISPLAY_ORDER.index(tab.slug), tab.slug)
        return (len(_DISPLAY_ORDER), tab.slug)

    return sorted(tabs, key=sort_key)
