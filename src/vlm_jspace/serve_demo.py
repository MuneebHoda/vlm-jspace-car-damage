"""Serve authenticated saved and live views for the unified research workbench."""

from __future__ import annotations

import argparse
import base64
import gzip
import hmac
import http.client
import io
import json
import re
import select
import shutil
import socket
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import quote, unquote, urlsplit

UPLOAD_LIMIT = 12 * 1024 * 1024


def make_server(
    directory: Path,
    username: str,
    password: str,
    port: int = 8130,
    *,
    assessment_port: int | None = None,
    assessment_cache_roots: tuple[Path, ...] | None = None,
) -> ThreadingHTTPServer:
    root = directory.resolve(strict=True)
    if not (root / "index.html").is_file() or not (root / "assets").is_dir():
        raise ValueError("Expected a completed findings demo with index.html and assets")
    if not (root / "index.html").resolve().is_relative_to(root):
        raise ValueError("The entry page must remain inside the web root")
    if not username or ":" in username or not password:
        raise ValueError("Nonempty username and password required; username cannot contain ':'")
    if assessment_port is not None and not 1 <= assessment_port <= 65535:
        raise ValueError("Assessment port must be a loopback TCP port")
    expected = b"Basic " + base64.b64encode(f"{username}:{password}".encode())
    cache_roots = tuple(
        path.resolve()
        for path in (
            assessment_cache_roots
            if assessment_cache_roots is not None
            else (
                Path(tempfile.gettempdir()) / "gradio",
                *Path(tempfile.gettempdir()).glob("vlm-demo-export-*"),
            )
        )
    )

    class Handler(SimpleHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(root), **kwargs)

        def authenticated(self) -> bool:
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), expected):
                self.close_connection = True
                self.send_response(401)
                self.send_header(
                    "WWW-Authenticate", 'Basic realm="CarDD findings", charset="UTF-8"'
                )
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            return True

        def parse_request(self) -> bool:
            if not super().parse_request() or not self.authenticated():
                return False
            lengths = self.headers.get_all("Content-Length", [])
            if (
                self.headers.get("Transfer-Encoding")
                or len(lengths) > 1
                or (lengths and not lengths[0].isdigit())
            ):
                self.close_connection = True
                self.send_error(400, "A single bounded Content-Length is required")
                return False
            self.body_length = int(lengths[0]) if lengths else 0
            if self.command in {"GET", "HEAD"} and self.body_length:
                self.close_connection = True
                self.send_error(400, "GET and HEAD requests cannot contain a body")
                return False
            if self.body_length > UPLOAD_LIMIT:
                self.close_connection = True
                self.send_error(413, "Assessment upload exceeds 12 MiB")
                return False
            return True

        def handle_expect_100(self) -> bool:
            return self.authenticated() and super().handle_expect_100()

        def do_GET(self) -> None:
            if self.assessment_request():
                self.proxy_assessment()
            else:
                super().do_GET()

        def do_HEAD(self) -> None:
            if self.assessment_request():
                self.proxy_assessment()
            else:
                super().do_HEAD()

        def do_POST(self) -> None:
            if self.assessment_request():
                self.proxy_assessment()
            else:
                self.send_error(405, "Saved evidence is read-only")

        do_DELETE = do_POST

        def assessment_request(self) -> bool:
            path = urlsplit(self.path).path
            return assessment_port is not None and (
                path == "/assessment" or path.startswith("/assessment/")
            )

        def proxy_assessment(self) -> None:
            assert assessment_port is not None
            parsed = urlsplit(self.path)
            path = parsed.path
            for _ in range(3):
                decoded = unquote(path)
                if decoded == path:
                    break
                path = decoded
            host = self.headers.get("Host", "")
            if (
                parsed.scheme
                or parsed.netloc
                or parsed.fragment
                or not re.fullmatch(
                    r"[A-Za-z0-9.\-]+(?::[0-9]+)?|\[[0-9A-Fa-f:]+\](?::[0-9]+)?", host
                )
                or any(part in {".", ".."} for part in path.split("/"))
                or "\\" in path
                or any(ord(character) < 32 for character in path)
                or not (path == "/assessment" or path.startswith("/assessment/"))
            ):
                self.send_error(400, "Invalid assessment path or host")
                return
            if path == "/assessment":
                self.send_response(307)
                self.send_header("Location", "/assessment/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            scheme = "https" if self.headers.get("X-Forwarded-Proto") == "https" else "http"
            origin = f"{scheme}://{host}"
            if self.headers.get("Origin") not in (None, origin):
                self.send_error(403, "Assessment requests must use the same origin")
                return
            upstream_path = path[len("/assessment") :]
            if upstream_path.startswith("/gradio_api/proxy"):
                self.send_error(403, "Remote file proxies are unavailable")
                return
            for prefix in ("/gradio_api/file=", "/gradio_api/file/"):
                if upstream_path.startswith(prefix):
                    requested_file = Path(upstream_path[len(prefix) :])
                    file = requested_file.resolve()
                    if (
                        not requested_file.is_absolute()
                        or not file.is_file()
                        or not any(file.is_relative_to(p) for p in cache_roots)
                    ):
                        self.send_error(403, "Only assessment cache files can be downloaded")
                        return
            if self.command == "POST" and "Content-Length" not in self.headers:
                self.send_error(411, "Content-Length is required")
                return
            if (
                self.command == "POST"
                and upstream_path.rstrip("/") == "/gradio_api/upload"
                and shutil.disk_usage(root).free - self.body_length - 16 * 1024**2 < 2 * 1024**3
            ):
                self.close_connection = True
                self.send_error(507, "Upload would exceed demo disk reserve")
                return
            body = self.rfile.read(self.body_length) if self.body_length else None
            headers = {
                key: self.headers[key]
                for key in ("Content-Type", "Accept", "User-Agent", "Range")
                if key in self.headers
            }
            headers["Accept-Encoding"] = "identity"
            target = quote(upstream_path, safe="/:@=+")
            if parsed.query:
                target += "?" + parsed.query
            upstream = http.client.HTTPConnection("127.0.0.1", assessment_port, timeout=300)
            sent = False
            try:
                method = (
                    "GET"
                    if self.command == "HEAD" and upstream_path in ("/", "/config")
                    else self.command
                )
                upstream.request(method, target, body=body, headers=headers)
                response = upstream.getresponse()
                content_type = response.getheader("Content-Type", "")
                stream = content_type.startswith("text/event-stream")
                rewrite = stream or "json" in content_type or "text/html" in content_type
                old = f"http://127.0.0.1:{assessment_port}".encode()
                new = (origin + "/assessment").encode()
                data = None if stream else response.read()
                if data is not None and rewrite:
                    data = data.replace(old, new)
                    if "text/html" in content_type:
                        data = re.sub(rb'((?:src|href)=["\'])(/(?!/))', rb"\1/assessment\2", data)
                        data = data.replace(
                            b"</head>",
                            b'<link rel="stylesheet" href="/assets/shared.css">'
                            b'<script defer src="/assets/embedded.js"></script></head>',
                            1,
                        )
                self.send_response(response.status)
                for key, value in response.getheaders():
                    if key.lower() not in {
                        "content-length",
                        "transfer-encoding",
                        "connection",
                        "cache-control",
                        "expires",
                        "pragma",
                        "access-control-allow-origin",
                        "access-control-allow-credentials",
                    }:
                        if key.lower() == "location":
                            value = value.replace(old.decode(), new.decode())
                            if value.startswith("/"):
                                value = "/assessment" + value
                        self.send_header(key, value)
                self.send_header("Connection", "close")
                self.close_connection = True
                if data is not None:
                    content_length = (
                        response.getheader("Content-Length", "0")
                        if self.command == "HEAD" and method == "HEAD"
                        else str(len(data))
                    )
                    self.send_header("Content-Length", content_length)
                self.end_headers()
                sent = True
                if self.command == "HEAD":
                    return
                if data is not None:
                    self.wfile.write(data)
                else:
                    # Idle upstream reads otherwise hide an abandoned browser's EOF.
                    # Shutdown wakes read1 and releases that session's queue reader.
                    with socket.fromfd(
                        response.fileno(), socket.AF_INET, socket.SOCK_STREAM
                    ) as sock:
                        stopped = threading.Event()

                        def close_abandoned_stream() -> None:
                            while not stopped.wait(0.1):
                                try:
                                    readable, _, _ = select.select([self.connection], [], [], 0)
                                    if not readable or self.connection.recv(1, socket.MSG_PEEK):
                                        continue
                                except (OSError, ValueError):
                                    pass
                                try:
                                    sock.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass
                                return

                        watcher = threading.Thread(target=close_abandoned_stream, daemon=True)
                        watcher.start()
                        try:
                            pending = b""
                            while chunk := response.read1(64 * 1024):
                                pending += chunk
                                lines = pending.split(b"\n")
                                pending = lines.pop()
                                for line in lines:
                                    self.wfile.write(line.replace(old, new) + b"\n")
                                self.wfile.flush()
                                if len(pending) > UPLOAD_LIMIT:
                                    raise ValueError("Assessment event exceeds the response limit")
                            if pending:
                                self.wfile.write(pending.replace(old, new))
                            self.wfile.flush()
                        finally:
                            stopped.set()
                            watcher.join(timeout=1)
            except (OSError, http.client.HTTPException, ValueError):
                if not sent:
                    self.send_error(502, "Live assessment service is unavailable")
            finally:
                upstream.close()

        def send_head(self) -> BinaryIO | None:
            path = Path(self.translate_path(self.path)).resolve()
            sidecar = path.with_name(path.name + ".gz").resolve()
            fallback = (
                path.suffix in {".html", ".json", ".md", ".csv"}
                and not path.exists()
                and sidecar.is_file()
            )
            if path not in (root, root / "index.html") and not (
                path.is_relative_to(root / "assets")
                and (path.is_file() or (fallback and sidecar.is_relative_to(root / "assets")))
            ):
                self.send_error(404)
                return None
            if fallback:
                compressed = any(
                    value.strip().split(";")[0] == "gzip"
                    and not re.search(r";\s*q=0(?:\.0*)?\s*(?:;|$)", value)
                    for value in self.headers.get("Accept-Encoding", "").split(",")
                )
                data = sidecar.read_bytes()
                if not compressed:
                    data = gzip.decompress(data)
                self.send_response(200)
                self.send_header("Content-Type", self.guess_type(str(path)))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Vary", "Accept-Encoding")
                if compressed:
                    self.send_header("Content-Encoding", "gzip")
                self.end_headers()
                return io.BytesIO(data)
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
    parser.add_argument("--assessment-port", type=int)
    args = parser.parse_args()
    auth = args.auth_file.resolve(strict=True)
    if auth.is_relative_to(args.directory.resolve()) or auth.stat().st_mode & 0o077:
        raise ValueError("Credentials must be outside the web root with mode0600")
    credentials = json.loads(auth.read_text())
    with make_server(
        args.directory,
        credentials["username"],
        credentials["password"],
        args.port,
        assessment_port=args.assessment_port,
    ) as s:
        print(f"Authenticated findings server: http://127.0.0.1:{s.server_port}", flush=True)
        try:
            s.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
