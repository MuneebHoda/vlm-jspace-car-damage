"""Word Swap tab: teammate Chenxin's standalone demo_app_swap_local.py /
qwen_vl_3B_swap_demo.ipynb (origin/chenxin), repackaged behind this tool's
shared model-backend interface instead of its own Gradio app and second,
separately 4-bit-quantized model instance. The original needs a CUDA GPU
(bitsandbytes has no Mac/MPS support) and can't run on this machine at
all; this tab runs the same intervention -- same formula, same default
layer range -- against the model this tool already has resident.

Pick an image and a prompt, see the model's own answer, then replace one
word of that answer for another inside the hidden states of a chosen
layer range and see whether the new answer follows, plus a layer-by-layer
probability readout (the logit lens) of both words, before and after.
"""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from tool.datasets import DEFAULT_DATASET
from tool.model_backend import CLASSES, LocalQwenBackend, ModelBusyError, model_busy_guard
from tool.tabs import TabSpec

DEFAULT_PROMPT = (
    "Look at the damage on the car in this image. Choose exactly ONE label "
    "from this list that best describes it: "
    + ", ".join(f'"{c}"' for c in CLASSES)
    + '. Respond with ONLY that exact label, copied verbatim from the list '
    "-- no extra words, no punctuation, no explanation."
)

router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"


def _backend(request: Request) -> LocalQwenBackend:
    return request.app.state.model_backend  # type: ignore[no-any-return]


def _parse_int(value: object, default: int) -> int | None:
    if value is None:
        return default
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/api/classes")
def list_classes() -> JSONResponse:
    return JSONResponse({"classes": CLASSES, "default_prompt": DEFAULT_PROMPT})


@router.get("/api/images")
def list_images(damage_class: str) -> JSONResponse:
    return JSONResponse({"identities": DEFAULT_DATASET.images_for_class(damage_class)})


@router.get("/api/photo")
def photo(identity: str) -> Response:
    image = DEFAULT_DATASET.load_image(identity).copy()
    image.thumbnail((400, 400))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@router.get("/api/layer-range")
def layer_range(request: Request) -> JSONResponse:
    backend = _backend(request)
    lo, hi = backend.default_swap_range()
    return JSONResponse({"num_layers": backend.num_layers, "default_lo": lo, "default_hi": hi})


@router.post("/api/ask")
async def ask(request: Request) -> JSONResponse:
    payload = await request.json()
    identity = payload.get("identity")
    prompt_text = (payload.get("prompt") or DEFAULT_PROMPT).strip()
    max_new_tokens = _parse_int(payload.get("max_new_tokens"), 64)
    if not identity:
        return JSONResponse({"error": "pick an image first"}, status_code=400)
    if max_new_tokens is None or max_new_tokens < 1:
        return JSONResponse({"error": "max_new_tokens must be a positive number"}, status_code=400)

    backend = _backend(request)
    image = DEFAULT_DATASET.load_image(identity)
    try:
        with model_busy_guard():
            answer = backend.ask_direct(image, prompt_text, max_new_tokens=max_new_tokens)
    except ModelBusyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    return JSONResponse({"answer": answer})


@router.post("/api/swap")
async def swap(request: Request) -> JSONResponse:
    payload = await request.json()
    identity = payload.get("identity")
    prompt_text = (payload.get("prompt") or DEFAULT_PROMPT).strip()
    source_word = (payload.get("source_word") or "").strip()
    target_word = (payload.get("target_word") or "").strip()
    max_new_tokens = _parse_int(payload.get("max_new_tokens"), 64)

    backend = _backend(request)
    default_lo, default_hi = backend.default_swap_range()
    lo = _parse_int(payload.get("lo"), default_lo)
    hi = _parse_int(payload.get("hi"), default_hi)

    if not identity:
        return JSONResponse({"error": "pick an image first"}, status_code=400)
    if not source_word or not target_word:
        return JSONResponse({"error": "write both the word to replace and the word to put in its place"}, status_code=400)
    if max_new_tokens is None or max_new_tokens < 1:
        return JSONResponse({"error": "max_new_tokens must be a positive number"}, status_code=400)
    if lo is None or hi is None or not (0 <= lo < backend.num_layers) or not (0 <= hi < backend.num_layers):
        return JSONResponse({"error": f"from/to layer must be between 0 and {backend.num_layers - 1}"}, status_code=400)

    image = DEFAULT_DATASET.load_image(identity)
    try:
        with model_busy_guard():
            result = backend.run_word_swap(
                image,
                prompt_text=prompt_text,
                source_word=source_word,
                target_word=target_word,
                lo=lo,
                hi=hi,
                max_new_tokens=max_new_tokens,
            )
    except ModelBusyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(result)


TAB = TabSpec(slug="word-swap", title="Word Swap", router=router, static_dir=STATIC_DIR)
