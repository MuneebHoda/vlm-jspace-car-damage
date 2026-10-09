from __future__ import annotations

import base64
import gzip
import json
import socket
import struct
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

import pytest

from vlm_jspace.serve_demo import UPLOAD_LIMIT, make_server


def test_demo_authentication_covers_assets_and_rejects_file_escape(tmp_path: Path) -> None:
    root = tmp_path / "site"
    assets = root / "assets"
    assets.mkdir(parents=True)
    (root / "index.html").write_text("saved findings")
    (assets / "photo.jpg").write_bytes(b"private photo fixture")
    secret = tmp_path / "auth.json"
    secret.write_text("private credentials")
    (assets / "escape.json").symlink_to(secret)
    server = make_server(root, "presenter", "test-password", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    header = "Basic " + base64.b64encode(b"presenter:test-password").decode()
    try:
        for method in ("GET", "HEAD"):
            for path in ("/", "/index.html", "/assets/photo.jpg"):
                for credentials in (None, "Basic wrong"):
                    request = urllib.request.Request(url + path, method=method)
                    if credentials:
                        request.add_header("Authorization", credentials)
                    with pytest.raises(urllib.error.HTTPError) as caught:
                        urllib.request.urlopen(request)
                    assert caught.value.code == 401
                    assert caught.value.headers["Cache-Control"] == "no-store"
                request = urllib.request.Request(
                    url + path, method=method, headers={"Authorization": header}
                )
                with urllib.request.urlopen(request) as response:
                    assert response.status == 200
                    assert response.headers["X-Robots-Tag"] == "noindex, nofollow, noarchive"
        for path in ("/assets/", "/auth.json", "/../auth.json", "/assets/escape.json"):
            request = urllib.request.Request(url + path, headers={"Authorization": header})
            with pytest.raises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request)
            assert caught.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    (root / "index.html").unlink()
    (root / "index.html").symlink_to(secret)
    with pytest.raises(ValueError, match="entry page"):
        make_server(root, "presenter", "test-password", port=0)


def test_assessment_proxy_preserves_auth_uploads_streaming_and_cache_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site"
    assets = site / "assets"
    assets.mkdir(parents=True)
    (site / "index.html").write_text("unified saved evidence")
    for suffix in ("html", "json", "md", "csv"):
        (assets / f"saved.{suffix}.gz").write_bytes(gzip.compress(b"private saved evidence"))
    cache = tmp_path / "gradio-cache"
    cache.mkdir()
    cached_file = cache / "output.png"
    cached_file.write_bytes(b"cached photograph")
    secret = tmp_path / "private.json"
    secret.write_text("outside approved caches")
    (cache / "escape.png").symlink_to(secret)
    (assets / "escape.html.gz").symlink_to(secret)
    calls: list[tuple[str, str, bytes, dict[str, str]]] = []
    release = threading.Event()
    abandoned_stream_closed = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            self.reply()

        do_POST = do_GET
        do_DELETE = do_GET
        do_HEAD = do_GET

        def reply(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            calls.append((self.command, self.path, body, dict(self.headers)))
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if self.path.startswith("/gradio_api/queue/data"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                if "session_hash=abandoned" in self.path:
                    self.wfile.write(b"data: connected\n\n")
                    self.wfile.flush()
                    self.connection.settimeout(2)
                    try:
                        if self.connection.recv(1) == b"":
                            abandoned_stream_closed.set()
                    except TimeoutError:
                        pass
                    self.close_connection = True
                    return
                data = (
                    "data: "
                    + json.dumps({"url": origin + "/file", "token": "损伤"}, ensure_ascii=False)
                    + "\n\n"
                ).encode()
                for chunk in (data[:22], data[22:-5], data[-5:]):
                    self.wfile.write(chunk)
                    self.wfile.flush()
                release.wait(timeout=5)
                self.wfile.write(b"data: done\n\n")
                self.wfile.flush()
                self.close_connection = True
                return
            if self.path.startswith(("/gradio_api/file=", "/gradio_api/file/")):
                content_type = "image/png"
                data = cached_file.read_bytes()
            elif self.path == "/":
                content_type = "text/html"
                data = (
                    '<html><head><link href="/manifest.json">'
                    f'<script>window.gradio_config = {{"root":"{origin}"}};</script>'
                    '</head><body><script src="./assets/app.js"></script></body></html>'
                ).encode()
            else:
                content_type = "application/json"
                data = json.dumps(
                    {
                        "root": origin,
                        "url": origin + "/gradio_api/file=" + str(cached_file),
                        "received_bytes": len(body),
                    }
                ).encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    server = make_server(
        site,
        "presenter",
        "test-password",
        port=0,
        assessment_port=upstream.server_port,
        assessment_cache_roots=(cache,),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    auth = "Basic " + base64.b64encode(b"presenter:test-password").decode()

    def request(path: str, method: str = "GET", **kwargs: object) -> urllib.request.Request:
        return urllib.request.Request(
            url + path, method=method, headers={"Authorization": auth}, **kwargs
        )

    try:
        for method in ("GET", "HEAD", "POST", "DELETE", "PUT", "OPTIONS"):
            for path in ("/", "/assessment/config", "/assessment/gradio_api/upload"):
                with pytest.raises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(urllib.request.Request(url + path, method=method))
                assert error.value.code == 401
        assert not calls
        for suffix in ("html", "json", "md", "csv"):
            for coding in ("identity", "gzip", "gzip;q=0", "gzip;q=0.5"):
                req = request(f"/assets/saved.{suffix}")
                req.add_header("Accept-Encoding", coding)
                with urllib.request.urlopen(req) as response:
                    data = response.read()
                    assert response.headers["Cache-Control"] == "no-store"
                    if coding in ("gzip", "gzip;q=0.5"):
                        assert response.headers["Content-Encoding"] == "gzip"
                        data = gzip.decompress(data)
                    else:
                        assert response.headers.get("Content-Encoding") is None
                    assert data == b"private saved evidence"
        with urllib.request.urlopen(request("/assessment/")) as response:
            html = response.read().decode()
            assert url + "/assessment" in html
            assert 'href="/assessment/manifest.json"' in html
            assert 'src="./assets/app.js"' in html
            assert "/assets/shared.css" in html and "/assets/embedded.js" in html
        with urllib.request.urlopen(request("/assessment/config")) as response:
            config = json.load(response)
            assert config["root"] == url + "/assessment"
            assert config["url"].startswith(url + "/assessment/gradio_api/file=")
        with urllib.request.urlopen(request("/assessment/config", "HEAD")) as response:
            assert response.read() == b"" and int(response.headers["Content-Length"]) > 0
        upload = (
            b"--boundary\r\nContent-Disposition: form-data; name=file\r\n"
            b"\r\nbytes\r\n--boundary--\r\n"
        )
        req = request("/assessment/gradio_api/upload", "POST", data=upload)
        req.add_header("Content-Type", "multipart/form-data; boundary=boundary")
        with urllib.request.urlopen(req) as response:
            assert json.load(response)["received_bytes"] == len(upload)
        assert calls[-1][2] == upload
        assert calls[-1][3]["Content-Type"] == "multipart/form-data; boundary=boundary"
        assert all("Authorization" not in headers for _, _, _, headers in calls)
        with monkeypatch.context() as patch:
            from types import SimpleNamespace

            patch.setattr(
                "vlm_jspace.serve_demo.shutil.disk_usage",
                lambda path: SimpleNamespace(free=2 * 1024**3 + 16 * 1024**2),
            )
            recorded_before_rejection = len(calls)
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(req)
            assert error.value.code == 507
            assert "Upload would exceed demo disk reserve" in error.value.read().decode()
            assert len(calls) == recorded_before_rejection
        with urllib.request.urlopen(
            request("/assessment/gradio_api/stream/id/close", "DELETE")
        ) as response:
            assert response.status == 200
        for prefix in ("/gradio_api/file=", "/gradio_api/file/"):
            with urllib.request.urlopen(
                request("/assessment" + prefix + quote(str(cached_file), safe=""))
            ) as response:
                assert response.status == 200
                expected_length = response.headers["Content-Length"]
            with urllib.request.urlopen(
                request("/assessment" + prefix + quote(str(cached_file), safe=""), "HEAD")
            ) as response:
                assert response.read() == b""
                assert response.headers["Content-Length"] == expected_length
            for file in (
                secret,
                cache / "escape.png",
                Path("/home/cc/jspace-data/CarDD/private.jpg"),
            ):
                with pytest.raises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(
                        request("/assessment" + prefix + quote(str(file), safe=""))
                    )
                assert error.value.code == 403
        for path, status in (
            ("/assessment/%252e%252e/private.json", 400),
            ("/assessment/gradio_api/proxy=https://elsewhere.invalid", 403),
            ("/assets/escape.html", 404),
        ):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request(path))
            assert error.value.code == status
        for headers, data, status in (
            ({"Host": "user@elsewhere.invalid"}, None, 400),
            ({"Origin": "https://elsewhere.invalid"}, None, 403),
            ({"Content-Length": str(UPLOAD_LIMIT + 1)}, b"", 413),
        ):
            req = request("/assessment/config", "POST" if data is not None else "GET", data=data)
            for key, value in headers.items():
                req.add_header(key, value)
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(req)
            assert error.value.code == status
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request("/index.html", data=b"x"))
        assert error.value.code == 400
        with urllib.request.urlopen(
            request("/assessment/gradio_api/queue/data?session_hash=abandoned"), timeout=2
        ) as response:
            assert response.readline() == b"data: connected\n"
            assert response.readline() == b"\n"
        assert abandoned_stream_closed.wait(timeout=1), "Aborted SSE must close its upstream reader"
        abandoned_stream_closed.clear()
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=2) as connection:
            connection.sendall(
                (
                    "GET /assessment/gradio_api/queue/data?session_hash=abandoned-reset "
                    "HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{server.server_port}\r\nAuthorization: {auth}\r\n\r\n"
                ).encode()
            )
            received = b""
            while b"data: connected\n\n" not in received:
                chunk = connection.recv(4096)
                assert chunk
                received += chunk
            connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        assert abandoned_stream_closed.wait(timeout=1), "Reset SSE must close its upstream reader"
        with urllib.request.urlopen(
            request("/assessment/gradio_api/queue/data?session_hash=fixture"), timeout=2
        ) as response:
            first = response.readline().decode()
            assert url + "/assessment/file" in first and "损伤" in first
            assert response.readline() == b"\n"
            release.set()
            assert response.read() == b"data: done\n\n"
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)
        upstream_thread.join(timeout=5)
