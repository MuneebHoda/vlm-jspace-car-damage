"""Tool entrypoint. Creates the FastAPI app, loads the model backend once at
startup, mounts every tab's router under /tabs/<slug>, and serves a shared
shell page with top navigation. See web_application/docs/neuron-tool-architecture.md.

Usage:
    uv run --group webapp python -m web_application.app
    then open http://localhost:8765
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from web_application.model_backend import QUANTIZE_4BIT, LocalQwenBackend, MockRemoteBackend
from web_application.tabs import TabSpec, discover_tabs

STATIC_DIR = Path(__file__).parent / "static"
PORT = 8765

_tabs: list[TabSpec] = discover_tabs()

# Which ModelBackend the running process starts with, from the MODEL_BACKEND
# env var -- a real deployment still picks its default this way, through
# deployment config, not a browser toggle. The browser toggle below (the
# model switcher every tab's nav shows) swaps which already-loaded backend
# requests use, for comparing/demoing without restarting the process; it
# does not change how the default is chosen at startup. "mock-remote" is
# demo-only (see MockRemoteBackend's docstring): there's no real hosted
# service to point at yet, so this proves the swap mechanism works without
# pretending it's real inference.
_BACKEND_CHOICE = os.environ.get("MODEL_BACKEND", "local")

BACKEND_OPTIONS = [
    {
        "id": "local",
        "label": "Local Qwen (4-bit)" if QUANTIZE_4BIT else "Local Qwen",
        "detail": "real inference, loads weights on first use",
    },
    {"id": "mock-remote", "label": "Mock Remote", "detail": "synthetic demo data, instant"},
]
_BACKEND_IDS = {opt["id"] for opt in BACKEND_OPTIONS}


def _build_backend(backend_id: str) -> LocalQwenBackend | MockRemoteBackend:
    if backend_id == "mock-remote":
        return MockRemoteBackend()
    return LocalQwenBackend()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # app.state.model_backends caches every backend that's been switched to
    # so far, keyed by id -- LocalQwenBackend takes 10-20s to load weights,
    # so a round trip back to a backend already used in this process should
    # not pay that cost twice. The process always starts with its one
    # env-var-selected backend already loaded, same as before this cache
    # existed.
    app.state.model_backends = {_BACKEND_CHOICE: _build_backend(_BACKEND_CHOICE)}
    app.state.current_backend_id = _BACKEND_CHOICE
    app.state.model_backend = app.state.model_backends[_BACKEND_CHOICE]
    yield


app = FastAPI(title="Neuron Tool", lifespan=lifespan)

for tab in _tabs:
    app.include_router(tab.router, prefix=f"/tabs/{tab.slug}")
    app.mount(
        f"/tabs/{tab.slug}/static", StaticFiles(directory=tab.static_dir), name=f"{tab.slug}-static"
    )

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="shared-static")


@app.get("/api/tabs")
def api_tabs() -> JSONResponse:
    # Single source of truth for the top nav -- every page's nav.js fetches
    # this instead of each static/index.html hardcoding its own copy of the
    # link list, which is what let the nav drift (different order, missing
    # links, a teammate's merged-in tab never added anywhere) in the first
    # place. Adding a tab under web_application/tabs/ is enough; no page needs editing.
    return JSONResponse({"tabs": [{"slug": tab.slug, "title": tab.title} for tab in _tabs]})


@app.get("/api/backend-info")
def backend_info(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "current": request.app.state.current_backend_id,
            "options": BACKEND_OPTIONS,
        }
    )


@app.post("/api/backend-info")
async def switch_backend(request: Request) -> JSONResponse:
    payload = await request.json()
    backend_id = payload.get("backend")
    if backend_id not in _BACKEND_IDS:
        return JSONResponse(
            {"error": f"backend must be one of {sorted(_BACKEND_IDS)}"}, status_code=400
        )

    backends: dict[str, Any] = request.app.state.model_backends
    if backend_id not in backends:
        backends[backend_id] = _build_backend(backend_id)
    request.app.state.model_backend = backends[backend_id]
    request.app.state.current_backend_id = backend_id
    return JSONResponse({"current": backend_id, "options": BACKEND_OPTIONS})


@app.get("/", response_class=HTMLResponse)
def shell() -> str:
    tab_cards = "".join(
        f"""<a href="/tabs/{tab.slug}/" class="tab-card">
              <span class="tab-card-icon"></span>
              <span class="tab-card-body">
                <strong>{tab.title}</strong>
                <span>/tabs/{tab.slug}/</span>
              </span>
              <span class="tab-card-arrow">&rarr;</span>
            </a>"""
        for tab in _tabs
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Neuron Tool</title>
<link rel="stylesheet" href="/static/shell.css?v=2">
<style>
  main {{ max-width: 760px; margin: 0 auto; padding: 56px 24px; }}
  .eyebrow {{ font-size: 11px; font-weight: 700; letter-spacing: 0.08em; color: var(--orange-text); text-transform: uppercase; margin: 0 0 8px; }}
  h1 {{ color: var(--text); font-size: 25px; margin: 0 0 10px; letter-spacing: -0.01em; }}
  .lead {{ color: var(--muted); font-size: 14px; line-height: 1.6; max-width: 540px; margin: 0 0 32px; }}
  .tab-card {{
    display: flex; align-items: center; gap: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 16px 20px; margin-bottom: 10px; text-decoration: none; color: var(--text);
    box-shadow: var(--shadow); transition: border-color 0.15s ease, transform 0.1s ease;
  }}
  .tab-card:hover {{ border-color: var(--orange); transform: translateX(2px); }}
  .tab-card-icon {{ width: 10px; height: 10px; border-radius: 3px; background: var(--orange); flex-shrink: 0; box-shadow: 0 0 10px rgba(242, 103, 34, 0.6); }}
  .tab-card-body {{ display: flex; flex-direction: column; gap: 2px; flex: 1; }}
  .tab-card-body strong {{ font-size: 14.5px; }}
  .tab-card-body span {{ font-size: 11.5px; color: var(--muted); font-family: "IBM Plex Mono", monospace; }}
  .tab-card-arrow {{ color: var(--muted); font-size: 16px; }}
</style>
</head>
<body>
<nav class="tool-nav">
  <span class="tool-brand">Neuron Tool</span>
  <div id="nav-root" class="nav-links"></div>
  <div id="model-switcher-root" class="model-switcher"></div>
</nav>
<main>
  <p class="eyebrow">Internal diagnostic tool</p>
  <h1>Pick a tab to get started</h1>
  <p class="lead">Each tab is its own self-contained feature. See <code>web_application/docs/neuron-tool-architecture.md</code> for how to add one.</p>
  {tab_cards}
</main>
<script src="/static/nav.js?v=2" defer></script>
<script src="/static/model-switcher.js" defer></script>
</body>
</html>"""


def main() -> None:
    uvicorn.run("web_application.app:app", host="localhost", port=PORT, reload=True)


if __name__ == "__main__":
    main()
