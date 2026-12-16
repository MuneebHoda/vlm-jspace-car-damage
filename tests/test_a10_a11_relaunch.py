"""Tests for Nova startup data and redacted launch diagnostics."""

import base64
import gzip
from types import SimpleNamespace

import pytest

from scripts.chameleon_a10_a11_relaunch import NOVA_LIMIT, compress_user_data, launch_diagnostic


def test_oversized_cloud_config_round_trips_below_nova_limit():
    raw = b"#cloud-config\n" + b'{"write_files":[{"content":"' + b"x" * 50_000 + b'"}]}'
    original = base64.b64encode(raw).decode("ascii")
    assert len(original) > NOVA_LIMIT
    compressed = compress_user_data(original)
    assert len(compressed) <= NOVA_LIMIT
    assert gzip.decompress(base64.b64decode(compressed, validate=True)) == raw


def test_still_oversized_or_wrong_format_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="cloud-config"):
        compress_user_data(base64.b64encode(b"wrong format").decode("ascii"))
    monkeypatch.setattr(gzip, "compress", lambda *_a, **_k: b"x" * NOVA_LIMIT)
    with pytest.raises(ValueError, match="65535"):
        compress_user_data(base64.b64encode(b"#cloud-config\n{}").decode("ascii"))


def test_provider_error_saves_request_id_and_category_without_echoing_payload():
    request_id = "req-8336d43d-0b4d-4ebe-b1c9-d78283335e4c"
    error = RuntimeError("payload: secret-token")
    error.details = "user_data: secret-token is too long"
    error.response = SimpleNamespace(
        status_code=400, headers={"x-openstack-request-id": request_id}
    )
    record = launch_diagnostic(error)
    assert record["http_status"] == 400
    assert record["request_id"] == request_id
    assert record["provider_reason"] == "user_data_validation"
    assert "secret-token" not in str(record)
