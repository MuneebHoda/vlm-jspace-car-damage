"""Neuron explorer tab: rank supportive/inhibitory neurons for a class on
one image, click to toggle which ones are closed, see all 6 classes'
logprobs before and after. This is demo_server.py's core feature, rebuilt
behind the tool's shared model-backend interface instead of its own
standalone HTTPServer. demo_server.py stays as-is in
members/alex_wu/private/, untouched, as a reference.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from tool.datasets import DEFAULT_DATASET
from tool.model_backend import CLASSES, DEFAULT_LAYER, LocalQwenBackend
from tool.tabs import TabSpec

router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"


def _backend(request: Request) -> LocalQwenBackend:
    return request.app.state.model_backend  # type: ignore[no-any-return]


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/api/classes")
def list_classes() -> JSONResponse:
    return JSONResponse({"classes": CLASSES})


@router.get("/api/images")
def list_images(damage_class: str) -> JSONResponse:
    return JSONResponse({"identities": DEFAULT_DATASET.images_for_class(damage_class)})


@router.get("/api/rank")
def rank(request: Request, identity: str, damage_class: str, top_k: int = 20) -> JSONResponse:
    image = DEFAULT_DATASET.load_image(identity)
    backend = _backend(request)
    baseline = backend.predict(image)
    scores = backend.rank_neurons(image, target_class=damage_class, top_k=top_k)
    return JSONResponse({
        "layer": DEFAULT_LAYER,
        "baseline": baseline,
        "neurons": [
            {"id": s.neuron_id, "delta": s.delta, "role": "supportive" if s.delta > 0 else "inhibitory"}
            for s in scores
        ],
    })


@router.post("/api/ablate")
async def ablate(request: Request) -> JSONResponse:
    payload = await request.json()
    identity = payload["identity"]
    neuron_ids = [int(n) for n in payload.get("neuron_ids", [])]
    image = DEFAULT_DATASET.load_image(identity)
    backend = _backend(request)
    closed = {DEFAULT_LAYER: neuron_ids} if neuron_ids else None
    logprobs = backend.predict(image, closed_neurons=closed)
    return JSONResponse({"logprobs": logprobs})


TAB = TabSpec(slug="neuron-explorer", title="Neuron Explorer", router=router, static_dir=STATIC_DIR)
