"""Tool entrypoint. Creates the FastAPI app, loads the model backend once at
startup, mounts every tab's router under /tabs/<slug>, and serves a shared
shell page with top navigation. See docs/neuron-tool-architecture.md.

Usage:
    uv run --group webapp python -m tool.app
    then open http://localhost:8765
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from tool.model_backend import LocalQwenBackend, MockRemoteBackend
from tool.tabs import TabSpec, discover_tabs

STATIC_DIR = Path(__file__).parent / "static"
PORT = 8765

_tabs: list[TabSpec] = discover_tabs()

# Which ModelBackend the running process uses, chosen at startup rather than
# live in the UI -- a real deployment picks its inference backend through
# deployment config, not a browser toggle. "mock-remote" is demo-only (see
# MockRemoteBackend's docstring): there's no real hosted service to point at
# yet, so this proves the swap mechanism works without pretending it's real
# inference. Default stays "local" -- nothing changes unless you opt in.
_BACKEND_CHOICE = os.environ.get("MODEL_BACKEND", "local")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Loaded once and kept resident for the process lifetime -- reloading
    # per request would be unusably slow (10-20s just for weights), same
    # reasoning as demo_server.py's DemoState.
    if _BACKEND_CHOICE == "mock-remote":
        app.state.model_backend = MockRemoteBackend()
    else:
        app.state.model_backend = LocalQwenBackend()
    yield


app = FastAPI(title="Neuron Tool", lifespan=lifespan)

for tab in _tabs:
    app.include_router(tab.router, prefix=f"/tabs/{tab.slug}")
    app.mount(f"/tabs/{tab.slug}/static", StaticFiles(directory=tab.static_dir), name=f"{tab.slug}-static")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="shared-static")


@app.get("/api/backend-info")
def backend_info() -> JSONResponse:
    return JSONResponse({
        "backend": _BACKEND_CHOICE,
        "is_mock": _BACKEND_CHOICE == "mock-remote",
        "note": "demo stub, not real inference" if _BACKEND_CHOICE == "mock-remote" else "LocalQwenBackend, real inference",
    })


@app.get("/", response_class=HTMLResponse)
def shell() -> str:
    backend_badge = (
        '<span class="backend-badge mock">MOCK-REMOTE BACKEND — synthetic data, not a real prediction</span>'
        if _BACKEND_CHOICE == "mock-remote"
        else '<span class="backend-badge local">local backend · real inference</span>'
    )
    nav_links = "".join(f'<a href="/tabs/{tab.slug}/" class="nav-link">{tab.title}</a>' for tab in _tabs)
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
<link rel="stylesheet" href="/static/shell.css">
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
  .backend-badge {{
    display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.03em;
    padding: 4px 10px; border-radius: 999px; margin-bottom: 20px; font-family: "IBM Plex Mono", monospace;
  }}
  .backend-badge.local {{ background: var(--good-soft); color: var(--good); }}
  .backend-badge.mock {{ background: rgba(255, 90, 90, 0.14); color: #ff8080; }}
</style>
</head>
<body>
<nav class="tool-nav">
  <span class="tool-brand">Neuron Tool</span>
  {nav_links}
</nav>
<main>
  <p class="eyebrow">Internal diagnostic tool</p>
  <h1>Pick a tab to get started</h1>
  <p class="lead">Each tab is its own self-contained feature. See <code>docs/neuron-tool-architecture.md</code> for how to add one.</p>
  {backend_badge}
  {tab_cards}
</main>
</body>
</html>"""


def main() -> None:
    uvicorn.run("tool.app:app", host="localhost", port=PORT, reload=True)


if __name__ == "__main__":
    main()
