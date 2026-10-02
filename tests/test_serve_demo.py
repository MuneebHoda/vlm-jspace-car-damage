from __future__ import annotations

import base64
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from vlm_jspace.serve_demo import make_server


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
