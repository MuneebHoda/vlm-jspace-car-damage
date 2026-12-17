"""Neuron Flow tab: a conceptual explainer page, not an experiment tool. It
has no model dependency and no job queue -- it just serves a static page
plus one frozen real example (static/example_data.json, captured once from
neuron_explorer's own /api/rank/start and /api/close-selected/start against
identity "validation:149") so a viewer can open it instantly without the
model being loaded, and the page still tells a true story: 36 layers x
~11000 neurons each, only a handful tested, one (9379) that actually flips
the answer. The one /api/photo route below reads that same frozen example's
photo straight off disk (same dataset access neuron_explorer's own /api/photo
uses) -- no model involved, so the "no model dependency" guarantee still
holds. See web_application/docs/neuron-tool-architecture.md.
"""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import APIRouter, Response
from fastapi.responses import FileResponse

from web_application.datasets import DEFAULT_DATASET
from web_application.tabs import TabSpec

router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/api/photo")
def photo(identity: str) -> Response:
    """Raw PNG bytes for the frozen example's own photo -- a plain file
    read + resize, same as neuron_explorer's /api/photo, so this page can
    show the real picture instead of just "Photo + prompt" as text.
    """
    image = DEFAULT_DATASET.load_image(identity)
    image = image.copy()
    image.thumbnail((200, 200))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


TAB = TabSpec(slug="neuron-flow", title="Neuron Flow", router=router, static_dir=STATIC_DIR)
