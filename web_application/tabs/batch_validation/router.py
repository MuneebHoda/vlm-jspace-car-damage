"""Batch validation tab: take a neuron set (picked from the shared library
in web_application/neuron_sets.py, or typed in directly), close it, and see what
happens to accuracy across a sample of all 6 damage classes -- not just one
image (that's tab 1, neuron_explorer) and not just one class's flip rate
(that's tab 1's own /api/batch/start). Answers "does this actually help, at
scale" for a finding like neuron 9379's crack->dent fix.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from web_application.datasets import DEFAULT_DATASET, import_local_folder, list_datasets
from web_application.model_backend import (
    CLASSES,
    DEFAULT_LAYER,
    INTERMEDIATE_SIZE,
    LocalQwenBackend,
    ModelBusyError,
    model_busy_guard,
)
from web_application.neuron_sets import list_neuron_sets, save_neuron_set
from web_application.tabs import TabSpec

DEFAULT_SAMPLE_SIZE = (
    10  # 6 classes per run vs. tab 1's 1 -- smaller than tab 1's 15 to keep one run bounded
)

router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"


def _backend(request: Request) -> LocalQwenBackend:
    return request.app.state.model_backend  # type: ignore[no-any-return]


def _parse_int(value: object, default: int) -> int | None:
    """Returns None for anything that can't become an int (empty string,
    non-numeric text, null) instead of letting int() raise and turn into
    an unhandled 500 -- the caller returns a 400 with a clear message.
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clean_neuron_ids(raw: list) -> list[int] | None:
    """Dedupes and range-checks neuron IDs from a request body. Returns
    None if any ID is out of range -- a negative ID silently wraps to a
    different neuron under the ablation hook's tensor indexing.
    """
    ids = sorted({int(n) for n in raw})
    if any(n < 0 or n >= INTERMEDIATE_SIZE for n in ids):
        return None
    return ids


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/api/datasets")
def get_datasets() -> JSONResponse:
    return JSONResponse({"datasets": list_datasets()})


@router.post("/api/datasets/import")
async def import_dataset(request: Request) -> JSONResponse:
    payload = await request.json()
    name = (payload.get("name") or "").strip()
    root_path = (payload.get("root_path") or "").strip()
    if not name:
        return JSONResponse({"error": "name is required"}, status_code=400)
    if not root_path:
        return JSONResponse({"error": "root_path is required"}, status_code=400)
    try:
        entry = import_local_folder(name, root_path)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(
        {
            "dataset": entry,
            "note": "registered locally only, not shared with teammates (machine-specific path). Not yet wired into what Step 3 actually runs against -- see web_application/docs/neuron-tool-architecture.md's Status table.",  # noqa: E501
        }
    )


@router.get("/api/neuron-sets")
def get_neuron_sets() -> JSONResponse:
    return JSONResponse({"sets": [asdict(s) for s in list_neuron_sets()]})


@router.post("/api/neuron-sets")
async def create_neuron_set(request: Request) -> JSONResponse:
    payload = await request.json()
    layer = _parse_int(payload.get("layer"), DEFAULT_LAYER)
    neuron_ids = _clean_neuron_ids(payload.get("neuron_ids", []))
    name = (payload.get("name") or "").strip()
    if layer is None:
        return JSONResponse({"error": "layer must be a number"}, status_code=400)
    if layer != DEFAULT_LAYER:
        return JSONResponse(
            {"error": f"layer {layer} isn't runnable yet, only {DEFAULT_LAYER} is"}, status_code=400
        )
    if neuron_ids is None:
        return JSONResponse(
            {"error": f"neuron IDs must be between 0 and {INTERMEDIATE_SIZE - 1}"}, status_code=400
        )
    if not neuron_ids:
        return JSONResponse({"error": "pick at least one neuron"}, status_code=400)
    if not name:
        return JSONResponse({"error": "name is required"}, status_code=400)

    created = save_neuron_set(
        name=name,
        description=payload.get("description", ""),
        layer=layer,
        neuron_ids=neuron_ids,
        author=payload.get("author", ""),
    )
    return JSONResponse(
        {
            "set": asdict(created),
            "note": "written to disk -- commit and push web_application/neuron_sets/ to share it with your team",  # noqa: E501
        }
    )


@router.post("/api/batch-accuracy")
async def batch_accuracy(request: Request) -> JSONResponse:
    """Runs the given neuron set against a sample of EVERY class, on EVERY
    sampled image regardless of whether baseline already predicts it
    correctly -- unlike tab 1's /api/batch/start, which only scores images
    baseline already gets right. This tool exists specifically to also
    catch a baseline-wrong-becomes-right fix (e.g. neuron 9379 on crack
    images the untouched model already calls dent), so it can't skip those
    images the way tab 1 does. No random-neuron control here: causality is
    already established (tab 1's own random control, and the overnight
    390-image validation), so this tool doesn't re-pay 3x the model calls
    per image to re-prove it every run.
    """
    payload = await request.json()
    layer = _parse_int(payload.get("layer"), DEFAULT_LAYER)
    neuron_ids = _clean_neuron_ids(payload.get("neuron_ids", []))
    sample_size = _parse_int(payload.get("sample_size"), DEFAULT_SAMPLE_SIZE)
    if layer is None:
        return JSONResponse({"error": "layer must be a number"}, status_code=400)
    if layer != DEFAULT_LAYER:
        return JSONResponse(
            {"error": f"layer {layer} isn't runnable yet, only {DEFAULT_LAYER} is"}, status_code=400
        )
    if neuron_ids is None:
        return JSONResponse(
            {"error": f"neuron IDs must be between 0 and {INTERMEDIATE_SIZE - 1}"}, status_code=400
        )
    if not neuron_ids:
        return JSONResponse({"error": "pick at least one neuron"}, status_code=400)
    if sample_size is None or sample_size < 1:
        return JSONResponse({"error": "sample_size must be a number >= 1"}, status_code=400)

    backend = _backend(request)
    try:
        with model_busy_guard():
            classes, overall = _compute_batch_accuracy(backend, neuron_ids, sample_size)
    except ModelBusyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    return JSONResponse({"classes": classes, "overall": overall})


def _compute_batch_accuracy(
    backend, neuron_ids: list[int], sample_size: int
) -> tuple[dict[str, dict[str, float | int | None]], dict[str, float | int | None]]:
    closed = {DEFAULT_LAYER: neuron_ids}

    classes: dict[str, dict[str, float | int | None]] = {}
    total_n = 0
    total_before = 0
    total_after = 0

    for cls in CLASSES:
        identities = DEFAULT_DATASET.pool_for_class(cls, sample_size)
        n = len(identities)
        n_before = 0
        n_after = 0

        for identity in identities:
            image = DEFAULT_DATASET.load_image(identity)
            prepared = backend.prepare(image)

            before_logprobs = backend.predict_prepared(prepared)
            if max(before_logprobs, key=lambda c: before_logprobs[c]) == cls:
                n_before += 1

            after_logprobs = backend.predict_prepared(prepared, closed_neurons=closed)
            if max(after_logprobs, key=lambda c: after_logprobs[c]) == cls:
                n_after += 1

        if n == 0:
            classes[cls] = {"sample_size": 0, "accuracy_before": None, "accuracy_after": None}
            continue

        classes[cls] = {
            "sample_size": n,
            "accuracy_before": n_before / n,
            "accuracy_after": n_after / n,
        }
        total_n += n
        total_before += n_before
        total_after += n_after

    overall = (
        {
            "total_images": total_n,
            "accuracy_before": total_before / total_n,
            "accuracy_after": total_after / total_n,
        }
        if total_n > 0
        else {"total_images": 0, "accuracy_before": None, "accuracy_after": None}
    )

    return classes, overall


TAB = TabSpec(
    slug="batch-validation", title="Batch Validation", router=router, static_dir=STATIC_DIR
)
