"""Neuron explorer tab: rank supportive/inhibitory neurons for a class on
one image, click to toggle which ones are closed, see all 6 classes'
logprobs before and after. This is demo_server.py's core feature, rebuilt
behind the tool's shared model-backend interface instead of its own
standalone HTTPServer. demo_server.py stays as-is in
members/alex_wu/private/, untouched, as a reference.
"""

from __future__ import annotations

import random
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from tool.datasets import DEFAULT_DATASET
from tool.model_backend import CLASSES, DEFAULT_LAYER, INTERMEDIATE_SIZE, LocalQwenBackend
from tool.tabs import TabSpec

N_RANDOM_DRAWS = 3  # fewer than the validated probe scripts' 5, to keep a batch run responsive in one request
BATCH_RANDOM_SEED = 0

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


@router.post("/api/batch")
async def batch(request: Request) -> JSONResponse:
    """Apply one closed-neuron set to a sample of a whole class, same
    baseline-correct-only + random-control methodology as
    scratch_confusion_neuron_probe.py, just synchronous and smaller (fewer
    images, fewer random draws) so it finishes inside one request.
    """
    payload = await request.json()
    damage_class = payload["damage_class"]
    neuron_ids = [int(n) for n in payload.get("neuron_ids", [])]
    sample_size = int(payload.get("sample_size", 15))
    if not neuron_ids:
        return JSONResponse({"error": "pick at least one neuron to close first"}, status_code=400)

    backend = _backend(request)
    pool_total = DEFAULT_DATASET.pool_size_for_class(damage_class)
    identities = DEFAULT_DATASET.pool_for_class(damage_class, sample_size)
    closed = {DEFAULT_LAYER: neuron_ids}

    rng = random.Random(BATCH_RANDOM_SEED)
    per_image = []
    n_baseline_correct = 0
    n_flipped_targeted = 0
    n_random_flips = 0
    n_random_draws = 0

    for identity in identities:
        image = DEFAULT_DATASET.load_image(identity)
        prepared = backend.prepare(image)  # vision encoder runs once, reused for every condition below

        baseline_logprobs = backend.predict_prepared(prepared)
        baseline_top = max(baseline_logprobs, key=lambda c: baseline_logprobs[c])
        if baseline_top != damage_class:
            per_image.append({"identity": identity, "baseline_correct": False})
            continue
        n_baseline_correct += 1

        targeted_logprobs = backend.predict_prepared(prepared, closed_neurons=closed)
        targeted_top = max(targeted_logprobs, key=lambda c: targeted_logprobs[c])
        flipped = targeted_top != damage_class
        n_flipped_targeted += int(flipped)

        draw_results = []
        exclude = set(neuron_ids)
        for _ in range(N_RANDOM_DRAWS):
            random_set = rng.sample([i for i in range(INTERMEDIATE_SIZE) if i not in exclude], len(neuron_ids))
            random_logprobs = backend.predict_prepared(prepared, closed_neurons={DEFAULT_LAYER: random_set})
            random_top = max(random_logprobs, key=lambda c: random_logprobs[c])
            random_flipped = random_top != damage_class
            n_random_draws += 1
            n_random_flips += int(random_flipped)
            draw_results.append(random_flipped)

        per_image.append({
            "identity": identity,
            "baseline_correct": True,
            "flipped": flipped,
            "after_top_class": targeted_top,
            "random_control_flips": sum(draw_results),
            "random_control_draws": len(draw_results),
        })

    return JSONResponse({
        "damage_class": damage_class,
        "pool_total": pool_total,
        "sample_size": len(identities),
        "n_baseline_correct": n_baseline_correct,
        "targeted": {"n_flipped": n_flipped_targeted, "n_testable": n_baseline_correct},
        "random_control": {"n_flipped": n_random_flips, "n_draws": n_random_draws},
        "per_image": per_image,
    })


TAB = TabSpec(slug="neuron-explorer", title="Neuron Explorer", router=router, static_dir=STATIC_DIR)
