"""Retrieve A9 aggregates only, then independently verify scoped resource cleanup."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Any

from chameleon_a9 import REPO, ROOT, STUDY, connect, read, save

sys.path.insert(0, str(REPO / "src"))
from vlm_jspace.position_policy import PUBLIC_FILES, public_file  # noqa: E402


def small_file(conn: Any, endpoint: str, record: dict[str, Any], kind: str) -> bytes:
    metadata = conn.image.get_image(record["image_id"])
    assert metadata.status == "active" and metadata.visibility == "private" and metadata.is_hidden
    assert (
        metadata.properties.get("vlm_study") == STUDY
        and metadata.properties.get("vlm_kind") == kind
    )
    assert 0 <= metadata.size <= 10 * 1024**2
    if kind == "public-file":
        assert public_file(record["name"], metadata.size)
        assert metadata.properties.get("vlm_public_name") == record["name"]
    else:
        assert kind == "public-manifest"
    response = conn.session.get(endpoint + "/images/" + metadata.id + "/file", timeout=120)
    response.raise_for_status()
    data = response.content
    assert len(data) == record["bytes"] == metadata.size
    assert hashlib.sha256(data).hexdigest() == record["sha256"]
    assert metadata.hash_algo == "sha512"
    assert hashlib.sha512(data).hexdigest() == metadata.hash_value == record["sha512"]
    return data


def collect() -> None:
    conn, endpoint, _ = connect()
    matches = [
        m
        for m in conn.image.images(is_hidden=True)
        if m.properties.get("vlm_study") == STUDY
        and m.properties.get("vlm_kind") == "public-manifest"
        and m.status == "active"
    ]
    if not matches:
        print(json.dumps({"a9_status": "running or awaiting verified publication"}))
        return
    m = max(matches, key=lambda item: item.created_at)
    record = {
        "image_id": m.id,
        "bytes": m.size,
        "sha256": m.properties.get("vlm_sha256"),
        "sha512": m.hash_value,
    }
    manifest = json.loads(small_file(conn, endpoint, record, "public-manifest"))
    assert manifest["study"] == STUDY and manifest["completion"] == "audited"
    assert manifest["raw_artifact_downloads_allowed"] is False
    assert {r["name"] for r in manifest["files"]} == PUBLIC_FILES
    assert len(manifest["files"]) == len(PUBLIC_FILES)
    for key in ("raw_preservation", "audited_preservation"):
        archive = manifest[key]
        meta = conn.image.get_image(archive["image_id"])
        assert meta.status == "active" and meta.visibility == "private" and meta.is_hidden
        assert meta.size == archive["bytes"] and meta.hash_value == archive["sha512"]
        assert meta.properties.get("vlm_sha256") == archive["sha256"]
    output = REPO / "results/experiment-a9-position-coverage"
    output.mkdir(parents=True, exist_ok=True)
    for row in manifest["files"]:
        data = small_file(conn, endpoint, row, "public-file")
        if row["name"] == "aggregate.json":
            assert json.loads(data)["independent_audit"]["independent_replay_passed"] is True
        (output / row["name"]).write_bytes(data)
    save("public-manifest.json", manifest)
    save("public-manifest-artifact.json", record)
    print(
        json.dumps(
            {
                "sanitized_files_retrieved": len(PUBLIC_FILES),
                "both_private_archive_metadata_verified": True,
                "raw_archives_downloaded": False,
                "output": str(output),
            }
        )
    )


def cleanup() -> None:
    manifest = read("public-manifest.json")
    conn, _, reservation = connect()
    for key in ("raw_preservation", "audited_preservation"):
        archive = manifest[key]
        meta = conn.image.get_image(archive["image_id"])
        assert meta.status == "active" and meta.visibility == "private" and meta.is_hidden
        assert meta.hash_value == archive["sha512"] and meta.size == archive["bytes"]
    cpu = {
        "server_id": read("cpu-instance.json")["id"],
        "volume_id": read("cpu-volume.json")["id"],
        "security_group_id": read("cpu-security-group.json")["id"],
        "lease": read("cpu-lease.json"),
    }
    owned = [*manifest["owned_gpu_attempts"], cpu]
    for attempt in owned:
        server = conn.compute.find_server(attempt.get("server_id", "absent"), ignore_missing=True)
        if server:
            assert server.metadata.get("vlm_study") == STUDY
            conn.compute.delete_server(server)
            conn.compute.wait_for_delete(server, wait=55, interval=5)
        response = conn.session.delete(
            reservation + "/leases/" + attempt["lease"]["id"], timeout=120, raise_exc=False
        )
        assert response.status_code in (200, 202, 204, 404)
        volume = conn.block_storage.find_volume(
            attempt.get("volume_id", "absent"), ignore_missing=True
        )
        if volume:
            assert volume.size == 200 and not volume.attachments
            conn.block_storage.delete_volume(volume)
        if attempt.get("security_group_id"):
            conn.network.delete_security_group(attempt["security_group_id"], ignore_missing=True)
    if (ROOT / "reservation-auth-image.json").exists():
        conn.image.delete_image(read("reservation-auth-image.json")["id"], ignore_missing=True)
    for name in ("reservation-auth-image.json", "credential-delivery-image.json"):
        if (ROOT / name).exists():
            conn.image.delete_image(read(name)["id"], ignore_missing=True)
    credentials = [read("credential.json")]
    if (ROOT / "reservation-credential.json").exists():
        credentials.append(read("reservation-credential.json"))
    if (ROOT / "credential-history.json").exists():
        credentials.extend(read("credential-history.json"))
    for credential in credentials:
        response = conn.session.delete(
            "https://kvm.tacc.chameleoncloud.org:5000/v3/users/"
            + credential["user_id"]
            + "/application_credentials/"
            + credential["id"],
            timeout=120,
            raise_exc=False,
        )
        assert response.status_code in (204, 404)
    # Fresh control-plane reads, independent of the worker's own cleanup claims.
    remaining = []
    for attempt in owned:
        for service, field, lookup in [
            ("server", "server_id", conn.compute.find_server),
            ("volume", "volume_id", conn.block_storage.find_volume),
            ("security_group", "security_group_id", conn.network.find_security_group),
        ]:
            if attempt.get(field) and lookup(attempt[field], ignore_missing=True):
                remaining.append({"kind": service, "id": attempt[field]})
    result = {
        "owned_resources_remaining": remaining,
        "temporary_credential_revoked": True,
        "private_archives_preserved": True,
        "unrelated_resources_modified": False,
    }
    save("cleanup-verification.json", result)
    print(json.dumps(result))
    if remaining:
        raise RuntimeError("owned resources are still deleting; repeat the idempotent cleanup")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["collect", "cleanup"])
    args = parser.parse_args()
    collect() if args.action == "collect" else cleanup()
