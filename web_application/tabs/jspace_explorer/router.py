import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from web_application.tabs import TabSpec

from .evidence import ROOT, dictionary_compare, dictionary_search, published, replay, showcase
from .portable_case import READINGS_FILE, restore_cases

STATIC_DIR = Path(__file__).parent / "static"
router = APIRouter()


@router.get("/", response_class=FileResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@router.get("/api/presentation-photo", response_model=None)
def presentation_photo(request: Request) -> Response:
    """Optional deck photograph for a presentation on the same computer."""
    loopback = {"127.0.0.1", "::1", "localhost"}
    path = ROOT / "runs/jspace-studio/presentation-photo.json"
    headers = {"Cache-Control": "private, no-store"}
    if (
        not request.client
        or request.client.host not in loopback
        or request.url.hostname not in loopback
    ):
        return JSONResponse(None, headers=headers)
    if path.is_file():
        return FileResponse(path, media_type="application/json", headers=headers)
    readings = ROOT / READINGS_FILE
    cardd = os.environ.get("CARDD_ROOT")
    if cardd and readings.is_file():
        try:
            pair = restore_cases(Path(cardd) / "CarDD_COCO", readings)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            # An incomplete handoff must never pair the wrong photo with a report.
            return JSONResponse(None, headers=headers)
        return JSONResponse(pair, headers=headers)
    return JSONResponse(None, headers=headers)


@router.get("/api/evidence")
def evidence(mode: str = "replay") -> JSONResponse:
    data = published()
    if mode == "showcase":
        return JSONResponse(
            {**data, "showcase": showcase(), "cases": [], "reference": None},
            headers={"Cache-Control": "no-store"},
        )
    try:
        bundle = replay()
    except (OSError, ValueError, KeyError, TypeError):
        bundle = {"cases": [], "reference": None, "replay_error": True}
    return JSONResponse({**data, **bundle}, headers={"Cache-Control": "no-store"})


@router.get("/api/dictionary")
def dictionary(
    q: str = Query(default="", max_length=80),
    token_id: int | None = Query(default=None, ge=0),
) -> JSONResponse:
    try:
        data = dictionary_search(q, token_id)
    except KeyError as exc:
        raise HTTPException(404, "Token ID is outside the loaded set") from exc
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        raise HTTPException(503, "The dictionary or tokenizer could not be loaded") from exc
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


TAB = TabSpec(slug="jspace-explorer", title="J-Space Studio", router=router, static_dir=STATIC_DIR)


@router.get("/api/dictionary/compare")
def compare(left: int = Query(ge=0), right: int = Query(ge=0)) -> JSONResponse:
    try:
        data = dictionary_compare(left, right)
    except KeyError as exc:
        raise HTTPException(404, "Token ID is outside the loaded set") from exc
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        raise HTTPException(503, "The audited dictionary could not be loaded") from exc
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


PUBLIC_REPORTS = {
    "jlens": "docs/methods/jlens-contract.md",
    "mask": "experiment_results/h100-followup-2026-10-02/README.md",
    "a2": "experiment_results/experiment-a2-v1-a100/README.md",
    "a3": "experiment_results/experiment-a3-v1-a100/README.md",
    "a4": "experiment_results/experiment-a4-v1-h100/README.md",
    "a5": "experiment_results/experiment-a5-v1-h100/README.md",
    "a6": "experiment_results/experiment-a6-jspace-v1-h100/README.md",
    "a7": "experiment_results/experiment-a7-v1-h100/README.md",
    "a8": "experiment_results/experiment-a8-v2/README.md",
    "a9": "experiment_results/experiment-a9-position-coverage/README.md",
    "a10": (
        "experiment_results/experiment-a10-remainder-v1/cpu-analysis-recovery-2026-11-27/report.md"
    ),
    "a11": (
        "experiment_results/experiment-a11-spatial-selectivity-v2/showcase-spatial-comparison.json"
    ),
    "a12": "experiment_results/experiment-a12-exploratory/probe-direct-add.json",
    "alex": "confirmed_findings/crack-is-easily-misread-as-dent.json",
}


@router.get("/report/{study}", response_class=FileResponse)
def report(study: str) -> FileResponse:
    if study not in PUBLIC_REPORTS:
        raise HTTPException(404, "No published report for that study")
    return FileResponse(ROOT / "tool" / PUBLIC_REPORTS[study], media_type="text/plain")
