"""Open the consolidated saved presentation without loading a model."""

from __future__ import annotations

import argparse
import json
import tempfile
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from .serve_demo import make_server

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DELIVERABLES = PROJECT_ROOT.parent / "Chicago Capstone Deliverables"
DEFAULT_SITE = DELIVERABLES / "2026-10-02-unified" / "site"
DEFAULT_AUTH = DELIVERABLES / "2026-10-02-followup" / "live" / "auth.json"
PRESENTATION_ASSETS = Path(__file__).with_name("demo_assets")


def open_aggregate(site: Path) -> int:
    """Use the existing portable entry page or render the same safe bundled story."""
    index = site / "index.html"
    if not index.is_file():
        try:
            payload = json.loads((PRESENTATION_ASSETS / "presentation.json").read_text())
            data = (
                json.dumps(payload, ensure_ascii=False, allow_nan=False)
                .replace("<", "\\u003c")
                .replace("\u2028", "\\u2028")
                .replace("\u2029", "\\u2029")
            )
            template = (PRESENTATION_ASSETS / "workbench.html").read_text()
            if "__DATA__" not in template:
                raise ValueError("presentation template has no data placeholder")
            rendered = (
                template.replace("__DATA__", data)
                .replace("__PRESENT_STYLE__", (PRESENTATION_ASSETS / "present.css").read_text())
                .replace("__PRESENT_SCRIPT__", (PRESENTATION_ASSETS / "present.js").read_text())
            )
            # Keep the file available after this process exits and the browser starts.
            index = Path(tempfile.mkdtemp(prefix="vlm-saved-presentation-")) / "index.html"
            index.write_text(rendered, encoding="utf-8")
        except (OSError, ValueError):
            print("Saved presentation unavailable. Use ./demo --site /path/to/authorized/site.")
            return 1
    print(
        "Opening the aggregate-only fallback. Open Start Demo.command to show actual "
        "photographs and all recorded viewers, with the authorized site and private login "
        "available."
    )
    if not webbrowser.open(index.resolve().as_uri() + "#demo/read"):
        print(f"Open this file in your browser: {index.resolve()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=DEFAULT_SITE)
    parser.add_argument("--auth-file", type=Path, default=DEFAULT_AUTH)
    parser.add_argument(
        "--aggregate-only", action="store_true", help="open the portable view without private cases"
    )
    args = parser.parse_args(argv)
    site = args.site.expanduser().resolve()
    if args.aggregate_only or not (site / "index.html").is_file() or not (site / "assets").is_dir():
        return open_aggregate(site)
    try:
        auth = args.auth_file.expanduser().resolve(strict=True)
        if auth.is_relative_to(site) or auth.stat().st_mode & 0o077:
            raise ValueError("private login must be outside the site with permissions 0600")
        credentials = json.loads(auth.read_text())
        if not isinstance(credentials, dict) or not all(
            isinstance(credentials.get(key), str) for key in ("username", "password")
        ):
            raise ValueError("private login requires username and password strings")
        server = make_server(site, credentials["username"], credentials["password"], port=0)
    except (OSError, ValueError):
        print("Local private login unavailable; opening the aggregate-only fallback.")
        return open_aggregate(site)
    with server:
        url = f"http://127.0.0.1:{server.server_port}/#demo/read"
        print(f"Full saved demo: {url}\nUse your existing private login. Press Ctrl+C to close.")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
