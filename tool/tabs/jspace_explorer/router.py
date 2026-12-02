from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from tool.tabs import TabSpec

from .evidence import dictionary_search, published, replay, showcase

STATIC_DIR = Path(__file__).parent / "static"
router = APIRouter()


@router.get("/", response_class=FileResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@router.get("/api/evidence")
def evidence(mode: str = "replay") -> JSONResponse:
    data = published()
    if mode == "showcase":
        return JSONResponse({**data, "showcase": showcase(), "cases": [], "reference": None},
                            headers={"Cache-Control": "no-store"})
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
