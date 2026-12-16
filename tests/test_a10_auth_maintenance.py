"""No authentication or OS jobs: bounded existing-login maintenance checks."""

from __future__ import annotations

import base64
import importlib.util
import json
import plistlib
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest


@pytest.fixture
def maintenance(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "a10_auth_test", scripts / "chameleon_a10_auth_maintenance.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.operator, "ROOT", tmp_path)
    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(module, "now", lambda: module.NOT_BEFORE + timedelta(seconds=1))
    return module


@pytest.mark.parametrize(
    "boundary,offset,status",
    [
        ("NOT_BEFORE", -1, "waiting"),
        ("DEADLINE", 0, "deadline_reached"),
        ("DEADLINE", 366 * 86400, "deadline_reached"),
    ],
)
def test_outside_fixed_dates_never_authenticates(
    maintenance, monkeypatch, boundary, offset, status
):
    monkeypatch.setattr(
        maintenance, "now", lambda: getattr(maintenance, boundary) + timedelta(seconds=offset)
    )
    monkeypatch.setattr(
        maintenance, "cached_refresh_only", lambda: pytest.fail("outside approved dates")
    )
    result = maintenance.run()
    assert result["status"] == status and result["authentication_attempted"] is False
    assert not (maintenance.operator.ROOT / maintenance.STATE).exists()


def test_success_saves_only_safe_expiry_metadata(maintenance, monkeypatch):
    calls = []
    expiry = maintenance.now() + timedelta(hours=8)
    conn = Obj(
        session=Obj(
            auth=Obj(get_access=lambda _: Obj(expires=expiry)), get_token=lambda: "SECRET-TOKEN"
        )
    )
    monkeypatch.setattr(maintenance, "cached_refresh_only", lambda: calls.append("cached-only"))
    monkeypatch.setattr(
        maintenance.operator,
        "connect",
        lambda: (conn, "unused-image-endpoint", "unused-resource-endpoint"),
    )
    monkeypatch.setattr(
        maintenance, "cached_expiry", lambda: (maintenance.now() + timedelta(hours=24)).isoformat()
    )
    value = maintenance.run()
    assert calls == ["cached-only"] and value["success"] and not value["login_required"]
    assert value["token_expires_at"] == expiry.isoformat()
    saved = (maintenance.operator.ROOT / maintenance.STATE).read_text()
    assert "SECRET-TOKEN" not in saved and "endpoint" not in saved
    assert json.loads(saved) == value


def test_failure_never_prints_exception_text_or_starts_interactive_login(
    maintenance, monkeypatch, capsys
):
    monkeypatch.setattr(maintenance, "cached_refresh_only", lambda: None)
    monkeypatch.setattr(
        maintenance.operator,
        "connect",
        lambda: (_ for _ in ()).throw(RuntimeError("SECRET token/password/device URL")),
    )
    monkeypatch.setattr(sys, "argv", ["auth-maintenance"])
    assert maintenance.main() == 1
    value = json.loads(capsys.readouterr().out)
    assert value["login_required"] and value["success"] is False
    assert "SECRET" not in json.dumps(value)
    assert value["token_expires_at"] is None


def test_cached_only_override_has_no_device_flow_fallback(maintenance, monkeypatch, capsys):
    cached, saved = ["CACHED-SECRET"], []

    class Plugin:
        scope = "openid"
        _last_token_response = {"refresh_token": "ROTATED-SECRET"}

        def _get_access_token(self, session, payload):
            assert payload == {
                "grant_type": "refresh_token",
                "refresh_token": "CACHED-SECRET",
                "scope": "openid",
            }
            return "ACCESS-SECRET"

        def _get_keystone_token(self, session, token):
            assert token == "ACCESS-SECRET"
            return "authentication-response"

    plugin = Obj(
        ChameleonDeviceAuth=Plugin,
        REFRESH_TOKEN_CACHE="private-cache",
        _load_refresh_token=lambda _: cached[0],
        _save_refresh_token=lambda _, token: saved.append(token),
        access=Obj(create=lambda **kw: kw["resp"]),
    )
    monkeypatch.setattr(maintenance, "disable_interactive_login", lambda: None)
    monkeypatch.setattr(maintenance.importlib, "import_module", lambda _: plugin)
    maintenance.cached_refresh_only()
    assert Plugin().get_unscoped_auth_ref(None) == "authentication-response"
    assert saved == ["ROTATED-SECRET"]
    cached[0] = None
    with pytest.raises(RuntimeError, match="existing cached login"):
        Plugin().get_unscoped_auth_ref(None)
    assert capsys.readouterr().out == ""


def test_cached_jwt_expiry_extracts_metadata_without_returning_token(maintenance, monkeypatch):
    expected = maintenance.now() + timedelta(hours=24)
    payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {"exp": int(expected.timestamp()), "ignored-secret": "never returned"}
            ).encode()
        )
        .decode()
        .rstrip("=")
    )
    plugin = Obj(
        REFRESH_TOKEN_CACHE="private",
        _load_refresh_token=lambda _: "header." + payload + ".secret-signature",
    )
    monkeypatch.setattr(maintenance.importlib, "import_module", lambda _: plugin)
    assert maintenance.cached_expiry() == expected.isoformat()


def test_launch_agent_is_hourly_one_shot_and_helper_installs_nothing(maintenance, tmp_path):
    assert maintenance.DEADLINE == maintenance.operator.date(
        maintenance.operator.SUNDAY_END
    ) + timedelta(minutes=10)
    value = maintenance.make_launch_agent(
        ["/approved/python", "/reviewed/auth.py"], tmp_path, tmp_path / "logs"
    )
    value = plistlib.loads(plistlib.dumps(value))
    assert value["RunAtLoad"] is True and value["StartInterval"] == 3600
    assert value["ProgramArguments"] == ["/approved/python", "/reviewed/auth.py"]
    assert "KeepAlive" not in value and not (tmp_path / "logs").exists()


def test_owned_hourly_agent_cleans_itself_after_deadline_without_auth(
    maintenance, monkeypatch, tmp_path
):
    monkeypatch.setattr(maintenance.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(maintenance, "now", lambda: maintenance.DEADLINE)
    path = tmp_path / "owned-auth.plist"
    monkeypatch.setattr(maintenance, "LAUNCH_AGENT", path)
    value = maintenance.make_launch_agent(
        [maintenance.sys.executable, str(Path(maintenance.__file__).resolve())],
        maintenance.operator.REPO,
        tmp_path / "logs",
    )
    path.write_bytes(plistlib.dumps(value))
    preserved = {
        tmp_path / name: b"preserve" for name in ("auth-state.json", "cache.json", "auth.log")
    }
    for item, content in preserved.items():
        item.write_bytes(content)
    calls = []
    monkeypatch.setattr(
        maintenance.subprocess,
        "run",
        lambda argv, **kw: calls.append((argv, kw)) or Obj(returncode=0),
    )
    monkeypatch.setattr(
        maintenance.operator, "connect", lambda: pytest.fail("no SDK calls after deadline")
    )
    result = maintenance.run()
    assert result["auth_job_plist_removed"] is True and not result["cleanup_unconfirmed"]
    assert not path.exists() and all(
        item.read_bytes() == content for item, content in preserved.items()
    )
    assert calls[0][0] == [
        "/bin/launchctl",
        "bootout",
        f"gui/{maintenance.os.getuid()}/{maintenance.LABEL}",
    ]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("Label", "foreign.agent"),
        ("WorkingDirectory", "/foreign/project"),
        ("ProgramArguments", ["/other/python", "/other/script.py"]),
    ],
)
def test_foreign_agent_is_untouched_and_reported_without_auth(
    maintenance, monkeypatch, tmp_path, field, bad
):
    monkeypatch.setattr(maintenance.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(maintenance, "now", lambda: maintenance.DEADLINE)
    path = tmp_path / "foreign.plist"
    monkeypatch.setattr(maintenance, "LAUNCH_AGENT", path)
    value = maintenance.make_launch_agent(
        [maintenance.sys.executable, str(Path(maintenance.__file__).resolve())],
        maintenance.operator.REPO,
        tmp_path / "logs",
    )
    value[field] = bad
    data = plistlib.dumps(value)
    path.write_bytes(data)
    monkeypatch.setattr(
        maintenance.subprocess,
        "run",
        lambda *_a, **_kw: pytest.fail("foreign agent must not be booted out"),
    )
    monkeypatch.setattr(
        maintenance.operator, "connect", lambda: pytest.fail("no SDK calls after deadline")
    )
    result = maintenance.run()
    assert result["cleanup_unconfirmed"] and not result["auth_job_plist_removed"]
    assert path.read_bytes() == data
