"""CPU operator tests use fake SDK objects and temporary ledgers only."""

from __future__ import annotations

import base64
import gzip
import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest


@pytest.fixture
def operator(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/chameleon_a10_cpu.py"
    spec = importlib.util.spec_from_file_location("a10_cpu_operator_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path / "cpu-ledger")
    monkeypatch.setattr(module, "now", lambda: datetime(2026, 11, 13, 18, 0, tzinfo=UTC))
    return module


def record(identity, digest="a" * 64):
    return {"id": identity, "bytes": 1, "sha256": digest, "sha512": "b" * 128}


def setup(op, monkeypatch):
    approved = {**op.APPROVAL, "authorization_source": "User separately approved CPU preparation."}
    op.save("approval.json", approved)
    paths = {}
    for prefix in ("cpu_worker", "shared_worker"):
        path = op.ROOT / (prefix + ".py")
        path.write_text("print('synthetic worker')\n")
        paths[prefix + "_path"] = str(path)
        paths[prefix + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    op.save(
        "staged.json",
        {
            "study": op.STUDY,
            "role": op.ROLE,
            "code": record("code", op.CODE),
            "archives": {name: record(name, digest) for name, digest in op.ARCHIVES.items()},
            **paths,
        },
    )
    lease = {
        "id": "cpu-lease",
        "name": op.NAME,
        "status": "ACTIVE",
        "start_date": "2026-11-13T17:00:00.000000",
        "end_date": "2026-11-13T19:00:00.000000",
        "reservations": [
            {
                "id": "generated-cpu-flavor",
                "flavor_id": "generated-cpu-flavor",
                "resource_type": "flavor:instance",
                "amount": 1,
                "resource_properties": json.dumps(
                    {
                        "id": "6",
                        "name": "m1.xxlarge",
                        "vcpus": 16,
                        "ram": 32768,
                        "disk": 40,
                        "extra_specs": {},
                    }
                ),
            }
        ],
        "trust_id": "NEVER_PRINT_PROVIDER_TRUST",
    }
    calls = []

    def server(identity):
        return Obj(
            id=identity,
            name=op.NAME,
            status="ACTIVE",
            metadata={"vlm_study": op.STUDY, "vlm_role": op.ROLE, "vlm_lease_id": lease["id"]},
            attached_volumes=[],
        )

    conn = Obj(
        compute=Obj(
            servers=lambda: [],
            get_flavor=lambda _: Obj(name="m1.xxlarge", vcpus=16, ram=32768, disk=40),
            get_server=server,
            create_server=lambda **spec: (
                calls.append(("create_server", spec)) or server("cpu-server")
            ),
        ),
        session=Obj(
            auth=Obj(get_access=lambda _: Obj(expires=op.now() + timedelta(days=1))),
            get_token=lambda: "EXISTING-TOKEN",
        ),
        image=Obj(get_image=lambda _: Obj(status="active")),
        network=Obj(
            get_network=lambda _: Obj(id=op.NETWORK),
            create_security_group=lambda **kw: (
                calls.append(("create_group", kw)) or Obj(id="cpu-sg", **kw)
            ),
            security_group_rules=lambda **_: [Obj(direction="egress")],
        ),
    )
    monkeypatch.setattr(op, "connect", lambda: (conn, "https://images/v2", "https://reservation"))
    monkeypatch.setattr(op, "verify_image", lambda *_, **__: None)

    def api(conn, endpoint, method, suffix, body=None):
        calls.append((method, suffix, body))
        if suffix == "/leases" and method == "GET":
            return {"leases": [{"name": "existing-future-GPU-lease", "id": "gpu-lease"}]}
        return {"lease": lease}

    monkeypatch.setattr(op, "lease_api", api)
    return conn, lease, calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("approved", False),
        ("gpu_count", 1),
        ("max_cpu_hours", 3),
        ("max_service_units", 0.9),
        ("vcpu_count", 32),
        ("model_inference_allowed", True),
        ("producer_source_sha256", "different"),
    ],
)
def test_approval_is_separate_cpu_only_and_finite(operator, monkeypatch, field, value):
    setup(operator, monkeypatch)
    operator.save("approval.json", {**operator.read("approval.json"), field: value})
    with pytest.raises(ValueError, match="explicit separate"):
        operator.approval()


def test_stage_reuses_existing_images_and_pins_both_worker_scripts(operator, monkeypatch, tmp_path):
    conn, _, calls = setup(operator, monkeypatch)
    previous = operator.read("staged.json")
    approval_path = tmp_path / "approval.json"
    approval_path.write_text(json.dumps(operator.read("approval.json")))
    gpu_path = tmp_path / "gpu-staged.json"
    gpu_path.write_text(
        json.dumps(
            {
                "code": previous["code"],
                "archives": {**previous["archives"], "train": record("never-fetch-train")},
                "worker_sha256": previous["shared_worker_sha256"],
            }
        )
    )
    (operator.ROOT / "staged.json").unlink()
    verified = []
    monkeypatch.setattr(operator, "verify_image", lambda conn, item: verified.append(item["id"]))
    args = Obj(
        approval=approval_path,
        gpu_staged=gpu_path,
        worker=Path(previous["cpu_worker_path"]),
        shared_worker=Path(previous["shared_worker_path"]),
    )
    result = operator.stage(args)
    assert verified == ["code", "a6", "a8", "a9"] and calls == []
    assert set(result["archives"]) == {"a6", "a8", "a9"}
    assert result["code"] == previous["code"]
    assert operator.scoped().ROOT == operator.ROOT
    assert operator.GPU_ROOT != operator.ROOT
    args.worker.write_text("changed worker")
    with pytest.raises(ValueError, match="immutable"):
        operator.stage(args)


def test_reserve_one_two_hour_cpu_attempt_while_future_gpu_lease_exists(operator, monkeypatch):
    _, _, calls = setup(operator, monkeypatch)
    operator.reserve()
    posts = [call for call in calls if call[0] == "POST"]
    assert len(posts) == 1
    body = posts[0][2]
    assert operator.provider_date(body["end_date"]) - operator.provider_date(
        body["start_date"]
    ) == timedelta(hours=2)
    assert body["reservations"] == [
        {
            "resource_type": "flavor:instance",
            "flavor_id": "6",
            "amount": 1,
            "affinity": "None",
            "before_end": "",
        }
    ]
    operator.reserve()
    assert sum(call[0] == "POST" for call in calls) == 1


def test_expiring_token_or_unrelated_server_blocks_reservation(operator, monkeypatch):
    conn, _, calls = setup(operator, monkeypatch)
    conn.session.auth.get_access = lambda _: Obj(expires=operator.now() + timedelta(hours=2))
    with pytest.raises(ValueError, match="outlive"):
        operator.reserve()
    conn.compute.servers = lambda: [Obj(name="unrelated")]
    with pytest.raises(RuntimeError, match="project server"):
        operator.reserve()
    assert not any(call[0] == "POST" for call in calls)


def test_generated_flavor_is_verified_and_used_for_nova(operator, monkeypatch):
    _, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    result = operator.launch()
    assert result["id"] == "cpu-server"
    spec = next(call[1] for call in calls if call[0] == "create_server")
    assert spec["flavor_id"] == "generated-cpu-flavor"
    assert spec["block_device_mapping_v2"][0]["volume_size"] == 200
    assert spec["block_device_mapping_v2"][0]["delete_on_termination"] is False
    assert "key_name" not in spec and spec["networks"] == [{"uuid": operator.NETWORK}]
    cloud = json.loads(base64.b64decode(spec["user_data"]).decode().split("\n", 1)[1])
    cfg = json.loads(cloud["write_files"][0]["content"])
    assert cfg["token"] == "EXISTING-TOKEN" and cfg["gpu_count"] == 0
    assert cfg["max_cpu_hours"] == 2 and cfg["max_service_units"] == 0.6
    assert set(cfg["archives"]) == {"a6", "a8", "a9"}
    assert all("credential" not in key for key in cfg)
    assert {Path(item["path"]).name for item in cloud["write_files"]} == {
        "a10-cpu-cloud.json",
        "chameleon_a10_cpu_worker.py",
        "chameleon_a10_worker.py",
    }
    assert any("--unit=a10-cpu-hard-stop" in command for command in cloud["runcmd"])
    assert any("poweroff" in command for command in cloud["runcmd"])
    assert "EXISTING-TOKEN" not in (operator.ROOT / "launch-intent.json").read_text()


@pytest.mark.parametrize(
    "extra_specs,allowed",
    [
        ({"trait:CUSTOM_GPU": "forbidden"}, True),
        ({"trait:CUSTOM_GPU": "required"}, False),
        ({"trait:CUSTOM_GPU": "forbidden", "pci_passthrough:alias": "h100:1"}, False),
    ],
)
def test_cpu_flavor_allows_explicit_gpu_forbidden_trait_only(
    operator, monkeypatch, extra_specs, allowed
):
    _, lease, calls = setup(operator, monkeypatch)
    properties = json.loads(lease["reservations"][0]["resource_properties"])
    properties["extra_specs"] = extra_specs
    lease["reservations"][0]["resource_properties"] = json.dumps(properties)
    if allowed:
        operator.verify_lease(lease, active=True)
    else:
        with pytest.raises(ValueError, match="generated flavor"):
            operator.verify_lease(lease, active=True)
    assert calls == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("flavor_id", "6"),
        ("amount", 2),
        ("resource_properties", '{"id":"6","name":"gpu","vcpus":16,"ram":32768,"disk":40}'),
        (
            "resource_properties",
            '{"id":"6","name":"m1.xxlarge","vcpus":16,"ram":32768,"disk":40,"extra_specs":{"trait:CUSTOM_GPU":"required"}}',
        ),
    ],
)
def test_wrong_live_reservation_cannot_launch(operator, monkeypatch, field, value):
    _, lease, calls = setup(operator, monkeypatch)
    lease["reservations"][0][field] = value
    operator.save("lease.json", lease)
    with pytest.raises(ValueError, match="generated flavor"):
        operator.launch()
    assert not any(call[0] == "create_server" for call in calls)


def test_oversized_cloudinit_is_rejected_before_launch_intent_or_server_post(operator, monkeypatch):
    _, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    monkeypatch.setattr(operator, "cloudinit", lambda *_: "A" * 65536)
    with pytest.raises(ValueError, match="65535-byte limit"):
        operator.launch()
    assert not any(call[0] == "create_server" for call in calls)
    assert not (operator.ROOT / "launch-intent.json").exists()


def test_unresolved_intent_and_error_lease_never_create_replacements(operator, monkeypatch):
    _, lease, calls = setup(operator, monkeypatch)
    operator.save("reservation-intent.json", {"name": operator.NAME})
    with pytest.raises(RuntimeError, match="replacement"):
        operator.reserve()
    lease["status"] = "ERROR"
    operator.save("lease.json", lease)
    assert operator.reserve()["status"] == "ERROR"
    with pytest.raises(ValueError, match="two-hour"):
        operator.launch()
    assert not any(call[0] in ("POST", "create_server") for call in calls)


def test_launch_reinvoke_adopts_only_same_owned_cpu_and_refuses_ingress(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    conn.network.security_group_rules = lambda **_: [Obj(direction="ingress")]
    with pytest.raises(ValueError, match="no ingress"):
        operator.launch()
    assert not any(call[0] == "create_server" for call in calls)
    operator.save("launch-intent.json", {"name": operator.NAME})
    server = conn.compute.get_server("same-cpu")
    conn.compute.servers = lambda: [server]
    assert operator.launch()["id"] == "same-cpu"
    conn.compute.servers = lambda: []
    with pytest.raises(RuntimeError, match="no replacement"):
        operator.launch()


def test_definite_rejected_request_reconciliation_creates_no_reservation(operator, monkeypatch):
    _, _, calls = setup(operator, monkeypatch)
    intent = {"name": operator.NAME}
    operator.save("reservation-intent.json", intent)
    proof = {
        "method": "POST",
        "path": "/leases",
        "http_status": 400,
        "request": intent,
        "request_id": "req-rejected-cpu",
    }
    operator.save("reservation-rejection.json", proof)
    assert operator.reconcile_rejected()["reservation_created"] is False
    assert not (operator.ROOT / "reservation-intent.json").exists()
    assert [call[0] for call in calls] == ["GET"]
    operator.save("reservation-intent.json", intent)
    operator.save("reservation-rejection.json", {**proof, "http_status": 503})
    with pytest.raises(ValueError, match="definite HTTP400"):
        operator.reconcile_rejected()


def manifest(op, *, completed=False):
    return {
        "study": op.STUDY,
        "role": op.ROLE,
        "lease_id": "cpu-lease",
        "status": "completed" if completed else "partial",
        "producer_source_sha256": op.SOURCE,
        "config_sha256": op.CONFIG,
        "raw_artifact_downloads_allowed": False,
        "model_inference_performed": False,
        "gpu_count": 0,
        "max_cpu_hours": 2,
        "max_service_units": 0.6,
        "derived_preservation": record("derived"),
        "aggregate_bundle": record("aggregate"),
        "files": [],
        "prepared_manifest_sha256": "c" * 64 if completed else None,
    }


def test_completed_result_requires_prepared_manifest_hash(operator, monkeypatch):
    conn, lease, _ = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    value = manifest(operator, completed=True)
    value["prepared_manifest_sha256"] = None
    with pytest.raises(ValueError, match="prepared manifest hash"):
        operator.verify_preservation(conn, value)


def test_live_generated_flavor_cannot_rebind_saved_lease(operator, monkeypatch):
    _, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    lease["reservations"][0]["id"] = "different-generated-id"
    lease["reservations"][0]["flavor_id"] = "different-generated-id"
    with pytest.raises(ValueError, match="binding changed"):
        operator.launch()
    assert not any(call[0] == "create_server" for call in calls)


def test_collector_rejects_private_names_before_bundle_download(operator, monkeypatch, tmp_path):
    conn, lease, _ = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    image = Obj(
        id="manifest",
        size=1,
        hash_value="b" * 128,
        status="active",
        properties={
            "vlm_study": operator.STUDY,
            "vlm_lease_id": lease["id"],
            "vlm_kind": "cpu-derived-manifest",
            "vlm_sha256": "a" * 64,
        },
    )
    conn.image.images = lambda **_: [image]
    value = {**manifest(operator), "files": [{"name": "a8-perphoto-private.jsonl"}]}
    downloads = []
    monkeypatch.setattr(
        operator,
        "small_download",
        lambda conn, endpoint, record, kind, limit: (
            downloads.append(kind) or json.dumps(value).encode()
        ),
    )
    with pytest.raises(ValueError, match="unexpected"):
        operator.collect(tmp_path / "output")
    assert downloads == ["cpu-derived-manifest"]


def test_collector_checks_all_aggregate_members_then_writes(operator, monkeypatch, tmp_path):
    conn, lease, _ = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    conn.image.images = lambda **_: [
        Obj(
            id="manifest",
            size=1,
            hash_value="b" * 128,
            status="active",
            properties={
                "vlm_study": operator.STUDY,
                "vlm_lease_id": lease["id"],
                "vlm_kind": "cpu-derived-manifest",
                "vlm_sha256": "a" * 64,
            },
        )
    ]
    content, stream = b'{"photos":200}', io.BytesIO()
    files = []
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name in sorted(operator.PUBLIC):
            item = tarfile.TarInfo(name)
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
            files.append(
                {"name": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            )
    value = {
        **manifest(operator, completed=True),
        "files": files,
        "technical_diagnostics": {"phase": "completed"},
    }
    monkeypatch.setattr(
        operator,
        "small_download",
        lambda conn, endpoint, record, kind, limit: (
            json.dumps(value).encode() if kind == "cpu-derived-manifest" else stream.getvalue()
        ),
    )
    result = operator.collect(tmp_path / "output")
    assert result["aggregate_files"] == 8 and result["raw_archives_downloaded"] is False
    assert len(list((tmp_path / "output").iterdir())) == 8
    assert operator.read("result-manifest.json")["technical_diagnostics"] == {"phase": "completed"}


def test_cleanup_requires_verified_private_payload_and_positive_volume_identity(
    operator, monkeypatch
):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    operator.save("result-manifest.json", manifest(operator))
    operator.save("instance.json", {"id": "cpu-server"})
    monkeypatch.setattr(
        operator,
        "verify_image",
        lambda *_, **__: (_ for _ in ()).throw(ValueError("preservation unavailable")),
    )
    with pytest.raises(ValueError, match="preservation"):
        operator.cleanup()
    assert calls == []
    monkeypatch.setattr(operator, "verify_image", lambda *_, **__: None)
    conn.compute.find_server = lambda *_, **__: None
    with pytest.raises(RuntimeError, match="boot-volume identity unknown"):
        operator.cleanup()
    assert calls == []


def test_cleanup_deletes_only_positively_owned_cpu_resources(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    operator.save("result-manifest.json", manifest(operator))
    operator.save("instance.json", {"id": "cpu-server"})
    operator.save(
        "volume.json",
        {
            "id": "cpu-boot",
            "server_id": "cpu-server",
            "size": 200,
            "study": operator.STUDY,
            "role": operator.ROLE,
            "lease_id": lease["id"],
            "ownership_proof": "live_owned_server_attachment",
        },
    )
    operator.save("security-group.json", {"id": "cpu-sg"})
    conn.compute.find_server = lambda *_, **__: None
    alive = {"volume": True, "group": True}

    def delete_volume(volume):
        calls.append(("delete_volume", volume.id))
        alive["volume"] = False

    def delete_group(group, **_):
        calls.append(("delete_group", group.id))
        alive["group"] = False

    conn.block_storage = Obj(
        find_volume=lambda *_, **__: (
            Obj(id="cpu-boot", size=200, attachments=[]) if alive["volume"] else None
        ),
        delete_volume=delete_volume,
    )
    conn.network.find_security_group = lambda *_, **__: (
        Obj(
            id="cpu-sg",
            name=operator.NAME + "-outbound",
            description=operator.STUDY + ":" + operator.ROLE,
        )
        if alive["group"]
        else None
    )
    conn.network.delete_security_group = delete_group
    conn.session.delete = lambda *_, **__: Obj(status_code=204)
    conn.session.get = lambda *_, **__: Obj(status_code=404)
    result = operator.cleanup()
    assert result["owned_resources_remaining"] is False and result["lease_inactive"] is True
    assert calls == [("delete_volume", "cpu-boot"), ("delete_group", "cpu-sg")]


def test_reservation_cli_does_not_print_provider_trust_or_lease_payload(
    operator, monkeypatch, capsys
):
    _, lease, _ = setup(operator, monkeypatch)
    monkeypatch.setattr(operator, "reserve", lambda _: lease)
    monkeypatch.setattr(sys, "argv", ["cpu-operator", "reserve"])
    assert operator.main() == 0
    output = capsys.readouterr().out
    assert "NEVER_PRINT_PROVIDER_TRUST" not in output and "resource_properties" not in output
    assert json.loads(output)["lease_id"] == lease["id"]


def setup_enrichment(op, monkeypatch):
    conn, lease, calls = setup(op, monkeypatch)
    op.save("lease.json", lease)
    op.save("instance.json", {"id": "cpu-server", "name": op.NAME})
    op.save(
        "volume.json",
        {
            "id": "cpu-boot",
            "server_id": "cpu-server",
            "size": 200,
            "study": op.STUDY,
            "role": op.ROLE,
            "lease_id": lease["id"],
            "ownership_proof": "live_owned_server_attachment",
        },
    )
    op.save("security-group.json", {"id": "cpu-sg"})
    original = manifest(op, completed=True)
    op.save("result-manifest.json", original)
    source_record = record("original-manifest")
    monkeypatch.setattr(op, "source_publications", lambda *_: (original, source_record))
    volume = Obj(
        id="cpu-boot", size=200, status="in-use", attachments=[{"server_id": "cpu-server"}]
    )
    servers = {
        "cpu-server": Obj(
            id="cpu-server",
            name=op.NAME,
            status="ACTIVE",
            metadata={"vlm_study": op.STUDY, "vlm_role": op.ROLE, "vlm_lease_id": lease["id"]},
            attached_volumes=[{"id": "cpu-boot"}],
        )
    }
    conn.compute.servers = lambda: list(servers.values())
    conn.compute.get_server = lambda identity: servers[identity]
    conn.compute.find_server = lambda identity, **_: servers.get(identity)

    def delete_server(server):
        calls.append(("delete_server", server.id))
        del servers[server.id]
        volume.attachments, volume.status = [], "available"

    def create_server(**spec):
        assert servers == {}, "the original CPU must be gone before the new server POST"
        calls.append(("create_server", spec))
        server = Obj(
            id="enrichment-server",
            name=spec["name"],
            status="ACTIVE",
            metadata=spec["metadata"],
            attached_volumes=[{"id": "cpu-boot"}],
        )
        servers[server.id] = server
        volume.attachments, volume.status = [{"server_id": server.id}], "in-use"
        return server

    conn.compute.delete_server = delete_server
    conn.compute.create_server = create_server
    conn.compute.wait_for_delete = lambda *_, **__: None
    conn.block_storage = Obj(
        get_volume=lambda identity: (
            volume if identity == "cpu-boot" else pytest.fail("unrelated volume read")
        ),
        find_volume=lambda *_a, **_kw: volume,
        delete_volume=lambda _: pytest.fail("handoff must retain the same volume"),
    )
    conn.network.get_security_group = lambda _: Obj(
        id="cpu-sg", name=op.NAME + "-outbound", description=op.STUDY + ":" + op.ROLE
    )
    worker, label = op.ROOT / "audit-worker.py", op.ROOT / "label-code.py"
    worker.write_text("print('synthetic audit worker')\n")
    label.write_text("print('synthetic label helper')\n")
    code_record = {
        "id": "label-code",
        "sha256": hashlib.sha256(label.read_bytes()).hexdigest(),
        "sha512": hashlib.sha512(label.read_bytes()).hexdigest(),
        "bytes": label.stat().st_size,
    }
    code_record_path = op.ROOT / "label-code-record.json"
    code_record_path.write_text(json.dumps(code_record))
    args = Obj(audit_worker=worker, label_code=label, label_code_record=code_record_path)
    return conn, lease, calls, servers, volume, args, original, source_record


def test_enrichment_handoff_reuses_volume_and_lease_and_preserves_original_ledgers(
    operator, monkeypatch
):
    conn, lease, calls, servers, _, args, _, _ = setup_enrichment(operator, monkeypatch)
    originals = {
        name: (operator.ROOT / name).read_bytes()
        for name in (
            "lease.json",
            "instance.json",
            "volume.json",
            "staged.json",
            "result-manifest.json",
            "security-group.json",
        )
    }
    staged = operator.stage_enrichment(args)
    assert staged["label_code"]["id"] == "label-code"
    result = operator.enrich()
    assert result["id"] == "enrichment-server" and result["boot_volume_recorded"] is True
    spec = next(call[1] for call in calls if call[0] == "create_server")
    assert spec["flavor_id"] == lease["reservations"][0]["flavor_id"]
    assert spec["block_device_mapping_v2"] == [
        {
            "boot_index": 0,
            "uuid": "cpu-boot",
            "source_type": "volume",
            "destination_type": "volume",
            "delete_on_termination": False,
        }
    ]
    assert "key_name" not in spec and len(servers) == 1
    assert [call[0] for call in calls if call[0] in ("delete_server", "create_server")] == [
        "delete_server",
        "create_server",
    ]
    assert not any(call[0] in ("POST", "create_group", "delete_volume") for call in calls)
    document = json.loads(
        gzip.decompress(base64.b64decode(spec["user_data"])).decode().split("\n", 1)[1]
    )
    cfg = json.loads(document["write_files"][0]["content"])
    assert cfg["lease_ends_at"] == operator.provider_date(lease["end_date"]).isoformat()
    assert cfg["label_code"]["id"] == "label-code" and cfg["role"] == "cpu_enrichment"
    assert "chameleon_a10_label_audit.py" not in {
        Path(item["path"]).name for item in document["write_files"]
    }
    assert all(
        (operator.ROOT / name).read_bytes() == content for name, content in originals.items()
    )
    assert operator.enrich()["id"] == result["id"]
    assert sum(call[0] == "create_server" for call in calls) == 1
    servers.clear()
    with pytest.raises(RuntimeError, match="no replacement"):
        operator.enrich()


def test_enrichment_requires_fifteen_minutes_before_retiring_original(operator, monkeypatch):
    _, lease, calls, _, _, args, _, _ = setup_enrichment(operator, monkeypatch)
    monkeypatch.setattr(
        operator, "now", lambda: operator.provider_date(lease["end_date"]) - timedelta(minutes=14)
    )
    with pytest.raises(ValueError, match="15 minutes"):
        operator.stage_enrichment(args)
    assert not any(call[0] in ("delete_server", "create_server") for call in calls)


def test_original_cpu_publication_checks_every_safe_aggregate_before_handoff(operator, monkeypatch):
    conn, lease, _ = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    content, stream, files = b"safe aggregate", io.BytesIO(), []
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name in sorted(operator.PUBLIC):
            item = tarfile.TarInfo(name)
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
            files.append(
                {"name": name, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
            )
    original = {**manifest(operator, completed=True), "files": files}
    operator.save("result-manifest.json", original)
    conn.image.images = lambda **_: [
        Obj(
            id="original-manifest",
            size=1,
            hash_value="b" * 128,
            status="active",
            properties={
                "vlm_kind": "cpu-derived-manifest",
                "vlm_study": operator.STUDY,
                "vlm_lease_id": lease["id"],
                "vlm_sha256": "a" * 64,
            },
        )
    ]
    downloads = []

    def download(conn, endpoint, record, kind, limit):
        downloads.append(kind)
        return (
            json.dumps(original).encode() if kind == "cpu-derived-manifest" else stream.getvalue()
        )

    monkeypatch.setattr(operator, "small_download", download)
    assert operator.source_publications(conn, "https://images/v2")[0] == original
    assert downloads == ["cpu-derived-manifest", "cpu-aggregate"]
    original["files"][0]["sha256"] = "0" * 64
    operator.save("result-manifest.json", original)
    with pytest.raises(ValueError, match="aggregate hash differs"):
        operator.source_publications(conn, "https://images/v2")


def test_enrichment_code_or_publication_failure_cannot_retire_original(operator, monkeypatch):
    _, _, calls, _, _, args, _, _ = setup_enrichment(operator, monkeypatch)
    operator.stage_enrichment(args)
    args.audit_worker.write_text("changed audit worker")
    with pytest.raises(ValueError, match="code changed"):
        operator.enrich()
    assert not any(call[0] in ("delete_server", "create_server") for call in calls)
    monkeypatch.setattr(
        operator,
        "source_publications",
        lambda *_: (_ for _ in ()).throw(ValueError("private original unavailable")),
    )
    with pytest.raises(ValueError, match="private original"):
        operator.enrich()
    assert not any(call[0] in ("delete_server", "create_server") for call in calls)


def test_enrichment_cloudinit_size_is_checked_before_handoff(operator, monkeypatch):
    _, _, calls, _, _, args, _, _ = setup_enrichment(operator, monkeypatch)
    monkeypatch.setattr(
        operator,
        "enrichment_cloudinit",
        lambda *_: (_ for _ in ()).throw(ValueError("user-data limit")),
    )
    with pytest.raises(ValueError, match="user-data limit"):
        operator.stage_enrichment(args)
    assert not (operator.ROOT / "enrichment-staged.json").exists()
    assert not any(call[0] in ("delete_server", "create_server") for call in calls)


def enrichment_manifest(op):
    staged = op.read("enrichment-staged.json")
    return {
        "study": op.STUDY,
        "role": op.ENRICHMENT_ROLE,
        "lease_id": staged["lease_id"],
        "source_cpu_manifest": staged["source_cpu_manifest"],
        "source_cpu_archive": staged["source_cpu_archive"],
        "prepared_manifest_sha256": staged["prepared_manifest_sha256"],
        "helper_sha256": staged["label_code_sha256"],
        "producer_source_sha256": op.SOURCE,
        "config_sha256": op.CONFIG,
        "model_inference_performed": False,
        "raw_artifact_downloads_allowed": False,
        "status": "completed",
        "private_archive": record("enriched-private"),
        "aggregate": record("enriched-aggregate"),
    }


def test_enrichment_collection_downloads_only_manifest_and_plain_aggregate(
    operator, monkeypatch, tmp_path
):
    conn, lease, _, _, _, args, _, _ = setup_enrichment(operator, monkeypatch)
    operator.stage_enrichment(args)
    value = enrichment_manifest(operator)
    conn.image.images = lambda **_: [
        Obj(
            id="label-manifest",
            size=1,
            hash_value="b" * 128,
            status="active",
            properties={
                "vlm_study": operator.STUDY,
                "vlm_lease_id": lease["id"],
                "vlm_kind": "cpu-label-audit-manifest",
                "vlm_sha256": "a" * 64,
            },
        )
    ]
    downloads = []
    monkeypatch.setattr(
        operator,
        "small_download",
        lambda conn, endpoint, record, kind, limit: (
            downloads.append(kind)
            or (
                json.dumps(value).encode()
                if kind == "cpu-label-audit-manifest"
                else b'{"photo_count":200}'
            )
        ),
    )
    result = operator.collect_enrichment(tmp_path / "enriched")
    assert result["private_payload_downloaded"] is False
    assert downloads == ["cpu-label-audit-manifest", "cpu-label-audit-aggregate"]
    assert [path.name for path in (tmp_path / "enriched").iterdir()] == [
        "label-audit-aggregate.json"
    ]


def test_enrichment_cleanup_is_blocked_without_new_private_preservation(operator, monkeypatch):
    _, _, calls, _, _, args, _, _ = setup_enrichment(operator, monkeypatch)
    operator.stage_enrichment(args)
    operator.save("enrichment-result-manifest.json", enrichment_manifest(operator))
    monkeypatch.setattr(
        operator,
        "verify_image",
        lambda *_, **__: (_ for _ in ()).throw(ValueError("new private audit unavailable")),
    )
    with pytest.raises(ValueError, match="new private audit"):
        operator.cleanup_enrichment()
    assert not any(call[0] in ("delete_server", "delete_volume") for call in calls)


def test_enrichment_cleanup_deletes_only_new_server_same_volume_original_group_and_lease(
    operator, monkeypatch
):
    conn, lease, calls, servers, volume, args, _, _ = setup_enrichment(operator, monkeypatch)
    operator.stage_enrichment(args)
    operator.enrich()
    calls.clear()
    operator.save("enrichment-result-manifest.json", enrichment_manifest(operator))
    alive = {"volume": True, "group": True}
    conn.block_storage.find_volume = lambda *_, **__: volume if alive["volume"] else None

    def delete_volume(value):
        calls.append(("delete_volume", value.id))
        alive["volume"] = False

    def delete_group(value, **_):
        calls.append(("delete_group", value.id))
        alive["group"] = False

    conn.block_storage.delete_volume = delete_volume
    conn.network.find_security_group = lambda *_, **__: (
        conn.network.get_security_group("cpu-sg") if alive["group"] else None
    )
    conn.network.delete_security_group = delete_group
    conn.session.delete = lambda url, **_: (
        calls.append(("delete_lease", url)) or Obj(status_code=204)
    )
    conn.session.get = lambda *_, **__: Obj(status_code=404)
    result = operator.cleanup_enrichment()
    assert not result["owned_resources_remaining"] and result["lease_inactive"]
    assert servers == {}
    assert calls == [
        ("delete_server", "enrichment-server"),
        ("delete_volume", "cpu-boot"),
        ("delete_lease", "https://reservation/leases/" + lease["id"]),
        ("delete_group", "cpu-sg"),
    ]


def setup_publication_repair(op, monkeypatch):
    conn, lease, calls, servers, volume, args, _, _ = setup_enrichment(op, monkeypatch)
    op.stage_enrichment(args)
    op.enrich()
    calls.clear()
    worker = op.ROOT / "publication-worker.py"
    worker.write_text("print('publication only; no scientific recomputation')\n")
    preserved = record("preserved-label-archive")
    preserved_path = op.ROOT / "preserved-label-record.json"
    preserved_path.write_text(json.dumps(preserved))

    def create_server(**spec):
        assert not servers
        calls.append(("create_server", spec))
        server = Obj(
            id="repair-server",
            name=spec["name"],
            status="ACTIVE",
            metadata=spec["metadata"],
            attached_volumes=[{"id": "cpu-boot"}],
        )
        servers[server.id] = server
        volume.attachments, volume.status = [{"server_id": server.id}], "in-use"
        return server

    conn.compute.create_server = create_server
    return (
        conn,
        lease,
        calls,
        servers,
        volume,
        Obj(repair_worker=worker, existing_private_record=preserved_path),
    )


def test_publication_repair_adopts_preserved_archive_and_retains_all_previous_ledgers(
    operator, monkeypatch
):
    _, lease, calls, servers, _, args = setup_publication_repair(operator, monkeypatch)
    old = {path.name: path.read_bytes() for path in operator.ROOT.glob("enrichment-*.json")}
    operator.stage_publication_repair(args)
    result = operator.publication_repair()
    assert result["id"] == "repair-server" and result["boot_volume_recorded"]
    spec = next(call[1] for call in calls if call[0] == "create_server")
    assert spec["block_device_mapping_v2"] == [
        {
            "boot_index": 0,
            "uuid": "cpu-boot",
            "source_type": "volume",
            "destination_type": "volume",
            "delete_on_termination": False,
        }
    ]
    assert spec["flavor_id"] == lease["reservations"][0]["flavor_id"]
    document = json.loads(
        gzip.decompress(base64.b64decode(spec["user_data"])).decode().split("\n", 1)[1]
    )
    cfg = json.loads(document["write_files"][0]["content"])
    assert cfg["existing_private_archive"]["id"] == "preserved-label-archive"
    assert cfg["export_caps"] == operator.EXPORT_CAPS and cfg["publication_only"] is True
    assert cfg["lease_ends_at"] == operator.provider_date(lease["end_date"]).isoformat()
    assert document["write_files"][0]["path"] == "/root/a10-publication-repair.json"
    assert [call[0] for call in calls if call[0] in ("delete_server", "create_server")] == [
        "delete_server",
        "create_server",
    ]
    assert not any(call[0] in ("POST", "create_group", "delete_volume") for call in calls)
    assert all((operator.ROOT / name).read_bytes() == data for name, data in old.items())
    assert operator.publication_repair()["id"] == result["id"]
    assert sum(call[0] == "create_server" for call in calls) == 1
    servers.clear()
    with pytest.raises(RuntimeError, match="no replacement"):
        operator.publication_repair()


def test_publication_repair_requires_private_preservation_and_codefit_before_retirement(
    operator, monkeypatch
):
    _, _, calls, _, _, args = setup_publication_repair(operator, monkeypatch)
    monkeypatch.setattr(
        operator,
        "verify_image",
        lambda *_, **__: (_ for _ in ()).throw(ValueError("preserved archive unavailable")),
    )
    with pytest.raises(ValueError, match="preserved archive"):
        operator.stage_publication_repair(args)
    assert not any(call[0] in ("delete_server", "create_server") for call in calls)
    monkeypatch.setattr(operator, "verify_image", lambda *_, **__: None)
    operator.stage_publication_repair(args)
    args.repair_worker.write_text("modified publishing code")
    with pytest.raises(ValueError, match="worker changed"):
        operator.publication_repair()
    assert not any(call[0] in ("delete_server", "create_server") for call in calls)


def repair_manifest(op, content):
    staged = op.read("publication-repair-staged.json")
    uncompressed = {
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "sha512": hashlib.sha512(content).hexdigest(),
    }
    compressed = gzip.compress(content, mtime=0)
    aggregate = {
        "id": "repair-aggregate",
        "bytes": len(compressed),
        "sha256": hashlib.sha256(compressed).hexdigest(),
        "sha512": hashlib.sha512(compressed).hexdigest(),
    }
    return {
        "study": op.STUDY,
        "role": "cpu_enrichment_publication",
        "lease_id": staged["lease_id"],
        "source_cpu_manifest": staged["source_cpu_manifest"],
        "source_cpu_archive": staged["source_cpu_archive"],
        "prepared_manifest_sha256": staged["prepared_manifest_sha256"],
        "helper_sha256": staged["label_code_sha256"],
        "producer_source_sha256": op.SOURCE,
        "config_sha256": op.CONFIG,
        "model_inference_performed": False,
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "raw_artifact_downloads_allowed": False,
        "publication_only": True,
        "scientific_measurements_recomputed": False,
        "aggregate_encoding": "gzip",
        "export_caps": op.EXPORT_CAPS,
        "private_archive": staged["existing_private_archive"],
        "status": "completed",
        "aggregate": aggregate,
        "aggregate_uncompressed": uncompressed,
        "files": [{"name": "label-audit-aggregate.json", "encoding": "gzip", **uncompressed}],
    }, compressed


def test_publication_repair_collects_bounded_compressed_approved_aggregate_only(
    operator, monkeypatch, tmp_path
):
    conn, lease, _, _, _, args = setup_publication_repair(operator, monkeypatch)
    operator.stage_publication_repair(args)
    content = json.dumps({"synthetic_aggregate": "0" * (10 * 1024**2 + 1)}).encode()
    value, compressed = repair_manifest(operator, content)
    conn.image.images = lambda **_: [
        Obj(
            id="repair-manifest",
            size=1,
            hash_value="b" * 128,
            status="active",
            properties={
                "vlm_kind": "cpu-label-repair-manifest",
                "vlm_study": operator.STUDY,
                "vlm_lease_id": lease["id"],
                "vlm_sha256": "a" * 64,
            },
        )
    ]
    downloads = []
    monkeypatch.setattr(
        operator,
        "small_download",
        lambda conn, endpoint, record, kind, limit: (
            downloads.append(kind)
            or (json.dumps(value).encode() if kind == "cpu-label-repair-manifest" else compressed)
        ),
    )
    result = operator.collect_publication_repair(tmp_path / "safe")
    assert downloads == ["cpu-label-repair-manifest", "cpu-label-repair-aggregate"]
    assert result["private_payload_downloaded"] is False
    assert result["scientific_measurements_recomputed"] is False
    assert (tmp_path / "safe/label-audit-aggregate.json").read_bytes() == content


def test_publication_repair_rejects_overcap_or_private_encoded_filename(operator, monkeypatch):
    conn, _, _, _, _, args = setup_publication_repair(operator, monkeypatch)
    operator.stage_publication_repair(args)
    value, _ = repair_manifest(operator, b'{"photos":200}')
    value["aggregate_uncompressed"]["bytes"] = operator.EXPORT_CAPS["uncompressed_bytes"] + 1
    with pytest.raises(ValueError, match="bounded safe aggregate"):
        operator.verify_publication_repair(conn, value)
    value, _ = repair_manifest(operator, b'{"photos":200}')
    value["files"][0]["name"] = "perphoto-private.jsonl"
    with pytest.raises(ValueError, match="bounded safe aggregate"):
        operator.verify_publication_repair(conn, value)


def test_publication_repair_cleanup_uses_current_proof_and_only_same_volume(operator, monkeypatch):
    conn, lease, calls, servers, volume, args = setup_publication_repair(operator, monkeypatch)
    operator.stage_publication_repair(args)
    operator.publication_repair()
    calls.clear()
    value, _ = repair_manifest(operator, b'{"photos":200}')
    operator.save("publication-repair-result-manifest.json", value)
    alive = {"volume": True, "group": True}
    conn.block_storage.find_volume = lambda *_, **__: volume if alive["volume"] else None

    def remove_volume(current):
        calls.append(("delete_volume", current.id))
        alive["volume"] = False

    def remove_group(current, **_):
        calls.append(("delete_group", current.id))
        alive["group"] = False

    conn.block_storage.delete_volume = remove_volume
    conn.network.find_security_group = lambda *_, **__: (
        conn.network.get_security_group("cpu-sg") if alive["group"] else None
    )
    conn.network.delete_security_group = remove_group
    conn.session.delete = lambda url, **_: (
        calls.append(("delete_lease", url)) or Obj(status_code=204)
    )
    conn.session.get = lambda *_, **__: Obj(status_code=404)
    result = operator.cleanup_enrichment(publication_repair=True)
    assert result["owned_resources_remaining"] is False and not servers
    assert calls == [
        ("delete_server", "repair-server"),
        ("delete_volume", "cpu-boot"),
        ("delete_lease", "https://reservation/leases/" + lease["id"]),
        ("delete_group", "cpu-sg"),
    ]
    assert (operator.ROOT / "publication-repair-cleanup.json").is_file()
    assert not (operator.ROOT / "enrichment-cleanup.json").exists()
