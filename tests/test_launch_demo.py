from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vlm_jspace import launch_demo


def _site(root: Path) -> Path:
    site = root / "site"
    (site / "assets").mkdir(parents=True)
    (site / "index.html").write_text("saved aggregate presentation")
    return site


def test_default_server_uses_saved_assets_loopback_ephemeral_port_and_existing_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    site = _site(tmp_path)
    auth = tmp_path / "login.json"
    auth.write_text(json.dumps({"username": "presenter", "password": "fixture-secret"}))
    auth.chmod(0o600)
    calls: list[tuple[Path, str, str, dict[str, object]]] = []
    opened: list[str] = []
    closed: list[bool] = []

    class SavedServer:
        server_port = 54321

        def __enter__(self) -> SavedServer:
            return self

        def __exit__(self, *_args: object) -> None:
            closed.append(True)

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

    def make_server(directory: Path, username: str, password: str, **kwargs: object) -> SavedServer:
        calls.append((directory, username, password, kwargs))
        return SavedServer()

    monkeypatch.setattr(launch_demo, "make_server", make_server)
    monkeypatch.setattr(launch_demo.webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(launch_demo, "DEFAULT_SITE", site)
    monkeypatch.setattr(launch_demo, "DEFAULT_AUTH", auth)

    assert launch_demo.main([]) == 0
    assert calls == [(site, "presenter", "fixture-secret", {"port": 0})]
    assert opened == ["http://127.0.0.1:54321/#demo/read"]
    assert closed == [True]
    output = capsys.readouterr().out
    assert "Full saved demo" in output and "aggregate-only fallback" not in output
    assert "fixture-secret" not in output


@pytest.mark.parametrize("private_login", ["missing", "public_permissions", "inside_site"])
def test_unavailable_or_unsafe_private_login_opens_existing_aggregate_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    private_login: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    site = _site(tmp_path)
    auth = site / "login.json" if private_login == "inside_site" else tmp_path / "login.json"
    if private_login != "missing":
        auth.write_text(json.dumps({"username": "presenter", "password": "fixture-secret"}))
        auth.chmod(0o644 if private_login == "public_permissions" else 0o600)
    opened: list[str] = []
    monkeypatch.setattr(launch_demo.webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(
        launch_demo,
        "make_server",
        lambda *_args, **_kwargs: pytest.fail("private server must not start"),
    )

    assert launch_demo.main(["--site", str(site), "--auth-file", str(auth)]) == 0
    assert opened == [(site / "index.html").as_uri() + "#demo/read"]
    output = capsys.readouterr().out
    assert "aggregate-only fallback" in output and "Open Start Demo.command" in output


def test_missing_site_uses_same_template_and_safely_embeds_bundled_aggregate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = tmp_path / "source-assets"
    assets.mkdir()
    payload = {"aggregate": {"description": "</script>\u2028saved evidence"}}
    (assets / "presentation.json").write_text(json.dumps(payload))
    (assets / "workbench.html").write_text(
        "<html><style>__PRESENT_STYLE__</style>"
        '<script type="application/json" id="data">__DATA__</script>'
        "<script>__PRESENT_SCRIPT__</script></html>"
    )
    (assets / "present.css").write_text(".presentation{color:navy}")
    (assets / "present.js").write_text("window.presentationReady=true;")
    rendered = tmp_path / "temporary-presentation"
    rendered.mkdir()
    opened: list[str] = []
    monkeypatch.setattr(launch_demo, "PRESENTATION_ASSETS", assets)
    monkeypatch.setattr(launch_demo.tempfile, "mkdtemp", lambda **_kwargs: str(rendered))
    monkeypatch.setattr(launch_demo.webbrowser, "open", lambda url: opened.append(url) or True)

    assert launch_demo.main(["--site", str(tmp_path / "missing-site")]) == 0
    html = (rendered / "index.html").read_text()
    assert "__DATA__" not in html and "\\u003c/script>" in html and "\\u2028" in html
    assert "__PRESENT_" not in html
    assert ".presentation{color:navy}" in html and "window.presentationReady=true;" in html
    assert opened == [(rendered / "index.html").as_uri() + "#demo/read"]


def test_missing_both_artifacts_explains_recovery_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(launch_demo, "PRESENTATION_ASSETS", tmp_path / "missing-source")
    assert launch_demo.main(["--site", str(tmp_path / "missing-site")]) == 1
    assert "Saved presentation unavailable" in capsys.readouterr().out


@pytest.mark.parametrize("artifact_source", ["existing_site", "bundled_fallback"])
def test_cold_aggregate_start_never_imports_a_model_or_opens_a_network_socket(
    tmp_path: Path, artifact_source: str
) -> None:
    site = _site(tmp_path) if artifact_source == "existing_site" else tmp_path / "missing-site"
    source = Path(__file__).resolve().parents[1] / "src"
    script = f"""
import builtins
import socket
from pathlib import Path
from urllib.parse import unquote, urlsplit
original_import = builtins.__import__
def offline_import(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'transformers', 'PIL', 'gradio'):
        raise AssertionError('Model dependency imported: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = offline_import
from vlm_jspace import launch_demo
def no_socket(*args, **kwargs):
    raise AssertionError('Network socket opened')
socket.socket = no_socket
opened = []
launch_demo.webbrowser.open = lambda url: opened.append(url) or True
assert launch_demo.main(['--site', {str(site)!r}, '--aggregate-only']) == 0
assert len(opened) == 1 and opened[0].endswith('#demo/read')
index = Path(unquote(urlsplit(opened[0]).path))
assert index.is_file()
text = index.read_text()
assert '__DATA__' not in text and '__PRESENT_STYLE__' not in text
assert '__PRESENT_SCRIPT__' not in text
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_both_daily_launchers_are_executable_and_work_from_another_directory(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ("demo", "Start Demo.command"):
        launcher = root / name
        assert os.access(launcher, os.X_OK)
        result = subprocess.run(
            [str(launcher), "--help"], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
        assert "--aggregate-only" in result.stdout
