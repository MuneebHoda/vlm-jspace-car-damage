"""Neuron Flow tab: a conceptual explainer page, not an experiment tool. It
has no model dependency and no job queue -- it just serves a static page
plus one frozen real example (static/example_data.json, captured once from
neuron_explorer's own /api/rank/start and /api/close-selected/start against
identity "validation:149") so a viewer can open it instantly without the
model being loaded, and the page still tells a true story: 36 layers x
~11000 neurons each, only a handful tested, one (9379) that actually flips
the answer. See docs/neuron-tool-architecture.md.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

from tool.tabs import TabSpec

router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


TAB = TabSpec(slug="neuron-flow", title="Neuron Flow", router=router, static_dir=STATIC_DIR)
