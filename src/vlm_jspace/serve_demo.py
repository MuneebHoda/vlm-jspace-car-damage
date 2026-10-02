"""Serve saved findings on localhost with authentication for every file."""

from __future__ import annotations

import argparse
import base64
import hmac
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO


def make_server(
    directory: Path, username: str, password: str, port: int = 8130
) -> ThreadingHTTPServer:
    root = directory.resolve(strict=True)
    if not (root / "index.html").is_file() or not (root / "assets").is_dir():
        raise ValueError("Expected a completed findings demo with index.html and assets")
    if not username or ":" in username or not password:
        raise ValueError("Nonempty username and password required; username cannot contain ':'")
    expected = b"Basic " + base64.b64encode(f"{username}:{password}".encode())

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(root), **kwargs)

        def send_head(self) -> BinaryIO | None:
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), expected):
                self.send_response(401)
                self.send_header(
                    "WWW-Authenticate", 'Basic realm="CarDD findings", charset="UTF-8"'
                )
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            path = Path(self.translate_path(self.path)).resolve()
            if path not in (root, root / "index.html") and not (
                path.is_relative_to(root / "assets") and path.is_file()
            ):
                self.send_error(404)
                return None
            return super().send_head()

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Robots-Tag", "noindex, nofollow, noarchive")
            self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--auth-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8130)
    args = parser.parse_args()
    auth = args.auth_file.resolve(strict=True)
    if auth.is_relative_to(args.directory.resolve()) or auth.stat().st_mode & 0o077:
        raise ValueError("Credentials must be outside the web root with mode0600")
    credentials = json.loads(auth.read_text())
    with make_server(
        args.directory, credentials["username"], credentials["password"], args.port
    ) as s:
        print(f"Authenticated findings server: http://127.0.0.1:{s.server_port}", flush=True)
        try:
            s.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
