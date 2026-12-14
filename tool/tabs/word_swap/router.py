"""Word Swap tab: teammate Chenxin's standalone demo_app_swap_local.py /
qwen_vl_3B_swap_demo.ipynb (origin/chenxin), repackaged behind this tool's
shared model-backend interface instead of its own Gradio app and second,
separately 4-bit-quantized model instance. The original needs a CUDA GPU
(bitsandbytes has no Mac/MPS support) and can't run on this machine at
all; this tab runs the same intervention -- same formula, same default
layer range -- against the model this tool already has resident, and
keeps the original's own operating style: click an example photo (or
upload your own) to ask immediately, quick-pick words for the target,
the raw prompt text and the per-layer top-words table alongside the
probability chart.

Pick an image and a prompt, see the model's own answer, then replace one
word of that answer for another inside the hidden states of a chosen
layer range and see whether the new answer follows, plus a layer-by-layer
probability readout (the logit lens) of both words, before and after.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageDraw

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

# One color per class, same role as demo_app_swap_local.py's CLASS_COLORS --
# drawn on the ground-truth region boxes so a photo's damage is visible
# before the model answers anything.
CLASS_COLORS = dict(zip(CLASSES, ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#00a6a6"], strict=True))

# Quick-pick words for the target box -- the 6 damage labels plus
# demo_app_swap_local.py's own WILDCARDS, for words with no connection to
# car damage at all.
WILDCARD_WORDS = ["apple", "guitar", "ocean"]

MAX_SIDE = 1024  # uploads are scaled down to this, same bound as the original demo
MAX_UPLOADS = 12  # oldest dropped first, same bound as the original demo's BASELINE cache

router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"

_uploads: dict[str, Image.Image] = {}


def _backend(request: Request) -> LocalQwenBackend:
    return request.app.state.model_backend  # type: ignore[no-any-return]


def _parse_int(value: object, default: int) -> int | None:
    if value is None:
        return default
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _load_image(identity: str) -> Image.Image:
    if identity.startswith("upload:"):
        if identity not in _uploads:
            raise KeyError(identity)
        return _uploads[identity]
    return DEFAULT_DATASET.load_image(identity)


def _ground_truth(identity: str) -> list[str] | None:
    if identity.startswith("upload:"):
        return None
    try:
        return DEFAULT_DATASET.labels_for(identity)
    except KeyError:
        return None


def _with_ground_truth_boxes(image: Image.Image, identity: str) -> Image.Image:
    """Draws each annotated region in its class's color, same as
    demo_app_swap_local.py's draw_boxes() -- called on the full-resolution
    image before thumbnailing so the drawn boxes scale down with it.
    Uploads have no ground truth, so they pass through unchanged."""
    if identity.startswith("upload:"):
        return image
    try:
        regions = DEFAULT_DATASET.regions_for(identity)
    except KeyError:
        return image
    out = image.copy()
    draw = ImageDraw.Draw(out)
    line_width = max(2, round(max(out.size) / 250))
    for label, (x, y, w, h) in regions:
        color = CLASS_COLORS.get(label, "#e6194b")
        draw.rectangle([x, y, x + w, y + h], outline=color, width=line_width)
    return out


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/api/classes")
def list_classes() -> JSONResponse:
    return JSONResponse({"classes": CLASSES, "default_prompt": DEFAULT_PROMPT, "wildcards": WILDCARD_WORDS})


@router.get("/api/gallery")
def gallery() -> JSONResponse:
    """Every pre-screened example photo across all 6 classes, for a
    click-to-try thumbnail grid -- same role as demo_app_swap_local.py's
    SWAP_EXAMPLES gallery."""
    examples = [
        {"identity": identity, "damage_class": damage_class}
        for damage_class in CLASSES
        for identity in DEFAULT_DATASET.images_for_class(damage_class)
    ]
    return JSONResponse({"examples": examples})


@router.get("/api/images")
def list_images(damage_class: str) -> JSONResponse:
    return JSONResponse({"identities": DEFAULT_DATASET.images_for_class(damage_class)})


@router.get("/api/photo")
def photo(identity: str) -> Response:
    try:
        image = _load_image(identity)
    except KeyError:
        return Response(status_code=404)
    image = _with_ground_truth_boxes(image, identity)
    image.thumbnail((400, 400))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@router.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> JSONResponse:
    """Register an uploaded photo the same way
    demo_app_swap_local.py's register_upload() does: downscaled, keyed by
    its own content hash so the same upload always gets the same
    identity, kept in memory only (never written to disk)."""
    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return JSONResponse({"error": "could not read that as an image"}, status_code=400)
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    identity = "upload:" + hashlib.md5(image.tobytes()).hexdigest()
    while len(_uploads) >= MAX_UPLOADS and identity not in _uploads:
        _uploads.pop(next(iter(_uploads)))
    _uploads[identity] = image
    return JSONResponse({"identity": identity})


@router.get("/api/layer-range")
def layer_range(request: Request) -> JSONResponse:
    backend = _backend(request)
    lo, hi = backend.default_swap_range()
    return JSONResponse({"num_layers": backend.num_layers, "default_lo": lo, "default_hi": hi})


@router.post("/api/raw-prompt")
async def raw_prompt(request: Request) -> JSONResponse:
    """The exact chat-template text the model receives for this prompt --
    demo_app_swap_local.py's "exactly what the model receives" panel."""
    payload = await request.json()
    prompt_text = (payload.get("prompt") or DEFAULT_PROMPT).strip()
    backend = _backend(request)
    return JSONResponse({"text": backend.raw_prompt_text(prompt_text)})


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
    try:
        image = _load_image(identity)
    except KeyError:
        return JSONResponse({"error": "that uploaded photo is no longer available -- upload it again"}, status_code=404)
    try:
        with model_busy_guard():
            result = backend.ask_direct(image, prompt_text, max_new_tokens=max_new_tokens)
    except ModelBusyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    result["ground_truth"] = _ground_truth(identity)
    return JSONResponse(result)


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

    try:
        image = _load_image(identity)
    except KeyError:
        return JSONResponse({"error": "that uploaded photo is no longer available -- upload it again"}, status_code=404)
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
    result["ground_truth"] = _ground_truth(identity)
    return JSONResponse(result)


TAB = TabSpec(slug="word-swap", title="Word Swap", router=router, static_dir=STATIC_DIR)
