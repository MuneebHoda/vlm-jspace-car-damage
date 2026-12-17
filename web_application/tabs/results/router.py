"""Results tab: browse every result file this project's stages and scratch
scripts have already written (no model calls, pure disk reads), and flag
the ones with a real evidence chain as "confirmed findings" -- see
web_application/results.py and web_application/confirmed_findings.py for the two shared,
git-committed data layers this tab is a thin view over.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from web_application.confirmed_findings import list_confirmed_findings, save_confirmed_finding
from web_application.results import list_results, read_result, save_result
from web_application.tabs import TabSpec

router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/api/results")
def get_results() -> JSONResponse:
    return JSONResponse({"results": [asdict(r) for r in list_results()]})


@router.get("/api/results/{filename}")
def get_result_detail(filename: str) -> JSONResponse:
    data = read_result(filename)
    if data is None:
        return JSONResponse(
            {"error": f"no readable result file named {filename!r}"}, status_code=404
        )
    return JSONResponse({"filename": filename, "data": data})


@router.post("/api/results")
async def create_result(request: Request) -> JSONResponse:
    """Lets another tab (Neuron Explorer, Batch Validation) turn a live
    run into a file here, so it can immediately be referenced as a
    confirmed finding's evidence -- same storage, no separate "draft"
    state to go stale.
    """
    payload = await request.json()
    data = payload.get("data")
    if not isinstance(data, dict):
        return JSONResponse({"error": "data must be an object"}, status_code=400)
    filename_hint = str(payload.get("filename_hint") or "result")
    filename = save_result(data, filename_hint)
    return JSONResponse({"filename": filename})


@router.get("/api/confirmed-findings")
def get_confirmed_findings() -> JSONResponse:
    return JSONResponse({"findings": [asdict(f) for f in list_confirmed_findings()]})


@router.post("/api/confirmed-findings")
async def create_confirmed_finding(request: Request) -> JSONResponse:
    payload = await request.json()
    title = (payload.get("title") or "").strip()
    evidence_files = [str(f) for f in payload.get("evidence_files", []) if str(f).strip()]
    if not title:
        return JSONResponse({"error": "title is required"}, status_code=400)
    if not evidence_files:
        return JSONResponse({"error": "pick at least one evidence file"}, status_code=400)
    missing = [f for f in evidence_files if read_result(f) is None]
    if missing:
        return JSONResponse(
            {"error": f"these evidence files don't exist in experiments/results/: {missing}"},
            status_code=400,
        )

    created = save_confirmed_finding(
        title=title,
        description=payload.get("description", ""),
        evidence_files=evidence_files,
        author=payload.get("author", ""),
    )
    return JSONResponse(
        {
            "finding": asdict(created),
            "note": "written to disk -- commit and push web_application/confirmed_findings/ to share it with your team",  # noqa: E501
        }
    )


TAB = TabSpec(slug="results", title="Results", router=router, static_dir=STATIC_DIR)
