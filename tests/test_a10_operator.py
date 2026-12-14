"""Fake-SDK tests: never authenticate, allocate compute, or touch real ledgers."""

from __future__ import annotations

import base64
import gzip
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest


@pytest.fixture
def operator(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/chameleon_a10.py"
    spec = importlib.util.spec_from_file_location("a10_operator_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path / "ledger")
    monkeypatch.setattr(module, "now", lambda: datetime(2026, 11, 13, 18, 0, tzinfo=UTC))
    return module


def approved(op):
    return {
        "study": op.STUDY,
        "approved": True,
        "gpu_count": 1,
        "max_h100_hours": 4,
        "max_service_units": 16,
        "max_physical_assessments": 3232,
        "h100_service_units_per_hour": 4,
        "producer_source_sha256": op.SOURCE,
        "config_sha256": op.CONFIG,
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "authorization_source": "User explicitly approved this bounded GPU execution.",
    }


@pytest.mark.parametrize(
    "value",
    [
        "2026-11-15T23:30:00.000000",
        "2026-11-15 23:30",
        "2026-11-15T23:30:00Z",
        "2026-11-15T17:30:00-06:00",
    ],
)
def test_provider_dates_accept_naive_utc_and_normalize_explicit_offsets(operator, value):
    assert operator.provider_date(value) == operator.date(operator.SUNDAY_START)


def test_user_dates_still_require_explicit_timezone(operator):
    with pytest.raises(ValueError, match="timezone-aware"):
        operator.date("2026-11-15T23:30:00.000000")


def setup(op, monkeypatch):
    op.save("approval.json", approved(op))
    worker = op.ROOT / "worker.py"
    worker.write_text("print('synthetic worker')\n")
    import hashlib

    op.save(
        "staged.json",
        {
            "code": {"id": "code"},
            "archives": {},
            "worker_path": str(worker),
            "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
        },
    )
    lease = {
        "id": "lease",
        "name": op.NAME,
        "status": "ACTIVE",
        "start_date": "2026-11-13 17:00",
        "end_date": "2026-11-13 21:00",
        "reservations": [
            {
                "id": "reserved-h100",
                "flavor_id": "reserved-h100",
                "resource_type": "flavor:instance",
                "amount": 1,
                "resource_properties": json.dumps(
                    {
                        "id": op.FLAVOR,
                        "name": "g1.h100.pci.1",
                        "vcpus": 48,
                        "ram": 250000,
                        "disk": 40,
                        "extra_specs": {
                            "pci_passthrough:alias": "h100:1",
                            "trait:CUSTOM_GPU": "required",
                        },
                    }
                ),
            }
        ],
    }
    calls = []
    compute = Obj(
        servers=lambda: [],
        get_flavor=lambda _: Obj(name="g1.h100.pci.1"),
        get_server=lambda identity: Obj(
            id=identity,
            name=op.NAME,
            attached_volumes=[],
            metadata={"vlm_study": op.STUDY, "vlm_lease_id": "lease"},
        ),
        create_server=lambda **spec: (
            calls.append(("create_server", spec)) or Obj(id="server", name=op.NAME)
        ),
    )
    conn = Obj(
        compute=compute,
        session=Obj(
            auth=Obj(get_access=lambda _: Obj(expires=op.now() + timedelta(days=1))),
            get_token=lambda: "EXISTING-USER-TOKEN",
        ),
        network=Obj(
            create_security_group=lambda **kwargs: (
                calls.append(("group", kwargs)) or Obj(id="sg", name=kwargs["name"])
            ),
            security_group_rules=lambda **kwargs: [Obj(direction="egress")],
        ),
    )
    monkeypatch.setattr(op, "connect", lambda: (conn, "https://image/v2", "https://reservation"))
    monkeypatch.setattr(op, "verify_image", lambda *args, **kwargs: None)

    def api(conn, endpoint, method, suffix, body=None):
        calls.append((method, suffix, body))
        return {"lease": lease} if suffix != "/leases" or method == "POST" else {"leases": []}

    monkeypatch.setattr(op, "lease_api", api)
    return conn, lease, calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("approved", False),
        ("max_h100_hours", 5),
        ("max_service_units", 17),
        ("gpu_count", 2),
        ("producer_source_sha256", "different"),
    ],
)
def test_finite_approval_rejects_scope_expansion(operator, field, value):
    record = approved(operator)
    record[field] = value
    operator.save("approval.json", record)
    with pytest.raises(ValueError, match="explicit approval"):
        operator.approval()


def test_reserve_is_one_four_hour_request_and_requires_live_token(operator, monkeypatch):
    conn, _, calls = setup(operator, monkeypatch)
    operator.reserve()
    post = next(call for call in calls if call[0] == "POST")
    body = post[2]
    assert operator.provider_date(body["end_date"]) - operator.provider_date(
        body["start_date"]
    ) == timedelta(hours=4)
    assert body["reservations"] == [
        {
            "resource_type": "flavor:instance",
            "flavor_id": operator.FLAVOR,
            "amount": 1,
            "affinity": "None",
            "before_end": "",
        }
    ]
    assert (operator.ROOT / "reservation-intent.json").exists()
    operator.reserve()
    assert sum(call[0] == "POST" for call in calls) == 1


def test_explicit_future_start_keeps_one_four_hour_h100_request(operator, monkeypatch):
    _, _, calls = setup(operator, monkeypatch)
    operator.reserve("2026-11-14T06:00:00+00:00")
    body = next(call[2] for call in calls if call[0] == "POST")
    assert body["start_date"] == "2026-11-14 06:00"
    assert body["end_date"] == "2026-11-14 10:00"
    assert len(body["reservations"]) == 1 and body["reservations"][0]["amount"] == 1
    assert sum(call[0] == "POST" for call in calls) == 1


@pytest.mark.parametrize(
    "value",
    ["2026-11-13T17:59:00Z", "2026-11-13T18:00:30Z", "2026-11-14T12:01:00Z", "2026-11-14T06:00:00"],
)
def test_past_too_soon_too_late_or_naive_start_rejected_before_post(operator, monkeypatch, value):
    _, _, calls = setup(operator, monkeypatch)
    with pytest.raises(ValueError):
        operator.reserve(value)
    assert calls == [] and not (operator.ROOT / "reservation-intent.json").exists()


def test_future_start_still_requires_token_beyond_lease_end(operator, monkeypatch):
    conn, _, calls = setup(operator, monkeypatch)
    conn.session.auth.get_access = lambda _: Obj(expires=operator.now() + timedelta(hours=15))
    with pytest.raises(ValueError, match="outlive"):
        operator.reserve("2026-11-14T06:00:00Z")
    assert not any(call[0] == "POST" for call in calls)


def test_new_candidate_cannot_bypass_rejected_intent_reconciliation(operator, monkeypatch):
    _, _, calls = setup(operator, monkeypatch)
    rejection(operator)
    with pytest.raises(RuntimeError, match="reconcile"):
        operator.reserve("2026-11-14T06:00:00Z")
    assert calls == []


def test_expiring_static_token_prevents_reservation(operator, monkeypatch):
    conn, _, calls = setup(operator, monkeypatch)
    conn.session.auth.get_access = lambda _: Obj(expires=operator.now() + timedelta(hours=4))
    with pytest.raises(ValueError, match="outlive"):
        operator.reserve()
    assert not any(call[0] == "POST" for call in calls)


def test_unresolved_previous_reservation_never_retries(operator, monkeypatch):
    _, _, calls = setup(operator, monkeypatch)
    operator.save("reservation-intent.json", {"name": operator.NAME})
    with pytest.raises(RuntimeError, match="replacement"):
        operator.reserve()
    assert [call[0] for call in calls] == ["GET"]


def test_error_lease_and_live_server_cannot_create_replacement(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    lease["status"] = "ERROR"
    operator.save("lease.json", lease)
    operator.save("instance.json", {"id": "server"})
    conn.compute.servers = lambda: [
        Obj(
            id="server",
            name=operator.NAME,
            metadata={"vlm_study": operator.STUDY, "vlm_lease_id": "lease"},
        )
    ]
    assert operator.reserve()["status"] == "ERROR"
    with pytest.raises(ValueError, match="ACTIVE"):
        operator.launch()
    assert not any(call[0] in ("POST", "create_server") for call in calls)


def test_launch_has_no_ingress_no_floating_ip_and_hard_stop(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    result = operator.launch()
    assert result["id"] == "server"
    spec = next(call[1] for call in calls if call[0] == "create_server")
    assert spec["block_device_mapping_v2"][0]["volume_size"] == 200
    assert spec["block_device_mapping_v2"][0]["delete_on_termination"] is False
    assert spec["networks"] == [{"uuid": operator.NETWORK}]
    assert "key_name" not in spec
    cloud = json.loads(base64.b64decode(spec["user_data"]).decode().split("\n", 1)[1])
    cfg = json.loads(cloud["write_files"][0]["content"])
    assert cfg["token"] == "EXISTING-USER-TOKEN"
    assert cfg["max_h100_hours"] == 4 and cfg["max_service_units"] == 16
    assert all("credential" not in key for key in cfg)
    assert any("--unit=a10-hard-stop" in command for command in cloud["runcmd"])
    assert any(
        "--unit=a10-guest-poweroff" in command and "poweroff" in command
        for command in cloud["runcmd"]
    )
    assert any("--property=Restart=no" in command for command in cloud["runcmd"])
    assert "TOKEN" not in (operator.ROOT / "launch-intent.json").read_text()


def test_launch_reinvoke_recovers_same_server_without_second_attempt(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    operator.save("launch-intent.json", {"name": operator.NAME})
    conn.compute.servers = lambda: [
        Obj(
            id="same",
            name=operator.NAME,
            metadata={"vlm_study": operator.STUDY, "vlm_lease_id": "lease"},
        )
    ]
    assert operator.launch()["id"] == "same"
    assert not any(call[0] == "create_server" for call in calls)


def test_launch_lock_rejects_second_operator_before_any_sdk_call(operator, monkeypatch):
    import fcntl

    operator.ROOT.mkdir(parents=True)
    monkeypatch.setattr(operator, "connect", lambda: pytest.fail("locked launch must not call SDK"))
    with (operator.ROOT / "launch.lock").open("a+") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="single-launch lock"):
            operator.launch()


def test_launch_rejects_ingress_and_unrelated_project_compute(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    conn.compute.servers = lambda: [Obj(id="unrelated", name="other", metadata={})]
    with pytest.raises(RuntimeError, match="existing project compute"):
        operator.launch()
    conn.compute.servers = lambda: []
    conn.network.security_group_rules = lambda **kwargs: [Obj(direction="ingress")]
    with pytest.raises(ValueError, match="no ingress"):
        operator.launch()
    assert not any(call[0] == "create_server" for call in calls)


def test_cleanup_cannot_start_without_verified_private_raw_preservation(operator, monkeypatch):
    _, _, calls = setup(operator, monkeypatch)
    operator.save("result-manifest.json", {"status": "partial", "raw_preservation": {"id": "raw"}})
    monkeypatch.setattr(
        operator,
        "verify_image",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("archive not preserved")),
    )
    with pytest.raises(ValueError, match="not preserved"):
        operator.cleanup()
    assert calls == []


def test_archive_sha256_metadata_is_required(operator):
    record = {"id": "archive", "bytes": 5, "sha512": "sha512", "sha256": "sha256"}
    meta = Obj(
        status="active",
        visibility="private",
        is_hidden=True,
        size=5,
        hash_algo="sha512",
        hash_value="sha512",
        properties={},
    )
    with pytest.raises(ValueError, match="SHA256"):
        operator.verify_image(Obj(image=Obj(get_image=lambda _: meta)), record)


def test_null_primary_with_unavailable_matches_is_a_valid_completed_workload(operator):
    primary = {
        "planned_photos": 200,
        "photos": 199,
        "missing_photos": 1,
        "full_cohort_estimate": False,
        "mean": None,
        "ci95": None,
        "worst_case_full_cohort_bounds": [-0.1, 0.1],
    }
    assert operator.primary_estimable(primary) is False
    with pytest.raises(ValueError, match="null primary"):
        operator.primary_estimable({**primary, "mean": 0})


def test_partial_postanalysis_archive_must_be_verified(operator, monkeypatch):
    kinds = []
    monkeypatch.setattr(operator, "verify_image", lambda conn, record, *, kind: kinds.append(kind))
    operator.verify_preservation(
        None,
        {
            "status": "partial",
            "raw_preservation": {"id": "raw"},
            "partial_preservation": {"id": "later-logs"},
        },
    )
    assert kinds == ["raw-archive", "partial-archive"]


def test_collect_rejects_private_names_before_bundle_download(operator, monkeypatch, tmp_path):
    conn, lease, _ = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    meta = Obj(
        id="manifest",
        size=10,
        hash_value="sha512",
        status="active",
        properties={
            "vlm_study": operator.STUDY,
            "vlm_kind": "result-manifest",
            "vlm_lease_id": "lease",
        },
    )
    conn.image = Obj(images=lambda **kwargs: [meta])
    manifest = {
        "study": operator.STUDY,
        "raw_artifact_downloads_allowed": False,
        "producer_source_sha256": operator.SOURCE,
        "config_sha256": operator.CONFIG,
        "status": "partial",
        "raw_preservation": {"id": "raw"},
        "files": [{"name": "perphoto-private.jsonl"}],
        "aggregate_bundle": {"id": "forbidden"},
    }
    calls = []

    def download(conn, endpoint, record, kind, limit):
        calls.append(kind)
        return json.dumps(manifest).encode()

    monkeypatch.setattr(operator, "small_download", download)
    with pytest.raises(ValueError, match="unexpected"):
        operator.collect(tmp_path / "output")
    assert calls == ["result-manifest"]


def test_cleanup_requires_audited_archive_for_completed_claim(operator, monkeypatch):
    _, _, calls = setup(operator, monkeypatch)
    operator.save(
        "result-manifest.json",
        {
            "status": "completed",
            "raw_preservation": {"id": "raw"},
            "audited_preservation": {"id": "audit"},
            "scientific_workload_completed": True,
            "analysis_completed": True,
        },
    )
    kinds = []

    def verify(conn, record, *, kind=None):
        kinds.append(kind)
        if kind == "audited-archive":
            raise ValueError("audit not preserved")

    monkeypatch.setattr(operator, "verify_image", verify)
    with pytest.raises(ValueError, match="audit not preserved"):
        operator.cleanup()
    assert kinds == ["raw-archive", "audited-archive"] and calls == []


def test_cleanup_removes_only_owned_resources_and_checks_lease(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    operator.save("instance.json", {"id": "owned-server"})
    operator.save("volume.json", {"id": "owned-boot", "server_id": "owned-server"})
    operator.save("security-group.json", {"id": "owned-group"})
    operator.save("result-manifest.json", {"status": "partial", "raw_preservation": {"id": "raw"}})
    conn.compute.find_server = lambda *args, **kwargs: None
    alive = {"boot": True, "group": True}

    def remove_volume(volume):
        calls.append(("delete_volume", volume.id))
        alive["boot"] = False

    conn.block_storage = Obj(
        find_volume=lambda *args, **kwargs: (
            Obj(id="owned-boot", size=200, attachments=[]) if alive["boot"] else None
        ),
        delete_volume=remove_volume,
    )

    def remove_group(*args, **kwargs):
        alive["group"] = False
        calls.append(("delete_group", "owned-group"))

    conn.network.find_security_group = lambda *args, **kwargs: (
        Obj(name=operator.NAME + "-outbound", description=operator.STUDY)
        if alive["group"]
        else None
    )
    conn.network.delete_security_group = remove_group
    conn.session.delete = lambda *args, **kwargs: Obj(status_code=204)
    conn.session.get = lambda *args, **kwargs: Obj(status_code=404)
    result = operator.cleanup()
    assert result["owned_resources_remaining"] is False and result["lease_inactive"] is True
    assert result["scientific_status"] == "partial" and result["audited_archive_preserved"] is False
    assert calls == [("delete_volume", "owned-boot"), ("delete_group", "owned-group")]


def test_launch_records_positive_boot_attachment_before_first_status(operator, monkeypatch):
    conn, lease, _ = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    conn.compute.get_server = lambda identity: Obj(
        id=identity,
        name=operator.NAME,
        attached_volumes=[{"id": "owned-boot"}],
        metadata={"vlm_study": operator.STUDY, "vlm_lease_id": lease["id"]},
    )
    conn.block_storage = Obj(
        get_volume=lambda _: Obj(id="owned-boot", size=200, attachments=[{"server_id": "server"}])
    )
    result = operator.launch()
    assert result["boot_volume_recorded"] is True
    assert operator.read("volume.json")["ownership_proof"] == "live_owned_server_attachment"
    assert operator.read("volume.json")["server_id"] == "server"


def test_server_gone_before_status_blocks_cleanup_without_deleting_anything(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    operator.save("instance.json", {"id": "owned-server"})
    operator.save("result-manifest.json", {"status": "partial", "raw_preservation": {"id": "raw"}})
    conn.compute.find_server = lambda *args, **kwargs: None
    conn.block_storage = Obj(
        volumes=lambda: pytest.fail("must not infer ownership from arbitrary volumes")
    )
    with pytest.raises(RuntimeError, match="boot-volume identity is unknown"):
        operator.cleanup()
    assert calls == [] and not (operator.ROOT / "cleanup.json").exists()


def test_build_without_attachment_cannot_be_deleted_before_volume_is_identified(
    operator, monkeypatch
):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    operator.save("instance.json", {"id": "owned-server"})
    operator.save("result-manifest.json", {"status": "partial", "raw_preservation": {"id": "raw"}})
    server = Obj(id="owned-server", metadata={"vlm_study": operator.STUDY, "vlm_lease_id": "lease"})
    conn.compute.find_server = lambda *args, **kwargs: server
    conn.compute.delete_server = lambda *_: pytest.fail(
        "unknown boot identity must fail before deletion"
    )
    with pytest.raises(RuntimeError, match="boot-volume identity is unknown"):
        operator.cleanup()
    assert calls == []


def test_attachment_read_failure_preserves_single_launch_identity(operator, monkeypatch):
    conn, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    conn.compute.get_server = lambda _: (_ for _ in ()).throw(RuntimeError("provider read failed"))
    with pytest.raises(RuntimeError, match="provider read failed"):
        operator.launch()
    assert operator.read("instance.json")["id"] == "server"
    assert (operator.ROOT / "launch-intent.json").exists()
    with pytest.raises(RuntimeError, match="no replacement"):
        operator.launch()
    assert sum(call[0] == "create_server" for call in calls) == 1


def rejection(op, *, status=400):
    intent = {"name": op.NAME, "start_date": "2026-11-13 18:02", "end_date": "2026-11-13 22:02"}
    op.save("reservation-intent.json", intent)
    op.save(
        "reservation-rejection.json",
        {
            "method": "POST",
            "path": "/leases",
            "http_status": status,
            "request_id": "req-fake-400",
            "request": intent,
        },
    )
    return intent


def test_reconcile_definite_400_preserves_request_and_does_not_reserve(operator, monkeypatch):
    _, _, calls = setup(operator, monkeypatch)
    intent = rejection(operator)
    result = operator.reconcile_rejected()
    assert result["retry_permitted"] and not result["reservation_created"]
    assert not (operator.ROOT / "reservation-intent.json").exists()
    assert operator.read("reservation-rejected-0001.json")["request"] == intent
    assert [call[0] for call in calls] == ["GET"]


@pytest.mark.parametrize("status", [None, 500, 503, 200])
def test_ambiguous_or_accepted_request_cannot_be_reconciled(operator, monkeypatch, status):
    _, _, calls = setup(operator, monkeypatch)
    rejection(operator, status=status)
    with pytest.raises(ValueError, match="definite HTTP400"):
        operator.reconcile_rejected()
    assert (operator.ROOT / "reservation-intent.json").exists() and calls == []


def test_reconciliation_refuses_any_existing_server_or_accepted_lease(operator, monkeypatch):
    conn, _, calls = setup(operator, monkeypatch)
    rejection(operator)
    conn.compute.servers = lambda: [Obj(id="other-server")]
    with pytest.raises(RuntimeError, match="zero named leases"):
        operator.reconcile_rejected()
    assert (operator.ROOT / "reservation-intent.json").exists()
    operator.save("lease.json", {"id": "accepted", "status": "ERROR"})
    with pytest.raises(RuntimeError, match="never be replaced"):
        operator.reconcile_rejected()
    assert all(call[0] == "GET" for call in calls)


def test_http_error_capture_preserves_provider_reason_without_token_echo(operator):
    calls = []
    response = Obj(
        status_code=400,
        text='{"error_message":"Not enough hosts available; token=SUPERSECRET"}',
        headers={"x-openstack-request-id": "req-specific"},
    )
    conn = Obj(session=Obj(request=lambda *args, **kwargs: calls.append(kwargs) or response))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        operator.lease_api(conn, "https://reservation", "POST", "/leases", {"name": operator.NAME})
    saved = operator.read("reservation-rejection.json")
    assert "Not enough hosts" in saved["provider_diagnostic"]
    assert "SUPERSECRET" not in saved["provider_diagnostic"]
    assert calls[0]["raise_exc"] is False and saved["request_id"] == "req-specific"


def test_error_named_lease_blocks_reconciliation_even_without_local_lease_record(
    operator, monkeypatch
):
    _, _, _ = setup(operator, monkeypatch)
    rejection(operator)
    monkeypatch.setattr(
        operator,
        "lease_api",
        lambda *args, **kwargs: {
            "leases": [{"id": "previous", "name": operator.NAME, "status": "ERROR"}]
        },
    )
    with pytest.raises(RuntimeError, match="zero named leases"):
        operator.reconcile_rejected()
    assert (operator.ROOT / "reservation-intent.json").exists()


def ready_fixture(op, monkeypatch, tmp_path, *, status="completed"):
    import hashlib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    conn, _, calls = setup(op, monkeypatch)
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    staged = op.read("staged.json")
    staged.update(
        worker_path=str(scripts / "chameleon_a10_worker.py"), worker_sha256=op.SHARED_WORKER_SHA256
    )
    op.save("staged.json", staged)
    archive = {"id": "cpu-archive", "sha256": "a" * 64, "sha512": "b" * 128, "bytes": 1234}
    manifest = {
        "study": op.STUDY,
        "role": "cpu_preparation",
        "status": status,
        "producer_source_sha256": op.SOURCE,
        "config_sha256": op.CONFIG,
        "raw_artifact_downloads_allowed": False,
        "model_inference_performed": False,
        "test_split_used": False,
        "gpu_count": 0,
        "cpu_worker_count": 1,
        "vcpu_count": 16,
        "memory_gib": 32,
        "max_cpu_hours": 2,
        "max_service_units": 0.6,
        "prepared_manifest_sha256": "c" * 64,
        "derived_preservation": archive,
        "lease_id": "cpu-lease",
        "files": [
            {"name": name, "bytes": 1, "sha256": "d" * 64}
            for name in sorted(op.EXPECTED_AGGREGATES)
            if "-aggregate." in name and not name.startswith("remainder")
        ],
    }
    content = json.dumps(manifest).encode()
    record = {
        "id": "cpu-manifest",
        "sha256": hashlib.sha256(content).hexdigest(),
        "sha512": hashlib.sha512(content).hexdigest(),
        "bytes": len(content),
    }
    reuse = {"manifest": record, "archive": archive, "prepared_manifest_sha256": "c" * 64}
    path = tmp_path / "cpu-record.json"
    path.write_text(json.dumps(reuse))

    def metadata(conn, record):
        return Obj(
            properties={
                "vlm_study": op.STUDY,
                "vlm_lease_id": "cpu-lease",
                "vlm_kind": "cpu-derived-manifest"
                if record["id"] == "cpu-manifest"
                else "cpu-derived-archive",
            }
        )

    monkeypatch.setattr(op, "verify_image", metadata)
    conn.session.get_endpoint = lambda **kwargs: "https://image/v2"
    conn.session.get = lambda url, **kwargs: (
        calls.append(("GET-file", url)) or Obj(content=content, raise_for_status=lambda: None)
    )
    args = Obj(
        cpu_manifest_record=path,
        worker_wrapper=scripts / "chameleon_a10_ready_worker.py",
        worker_shared=scripts / "chameleon_a10_worker.py",
    )
    return conn, args, calls


def test_stage_ready_fetches_only_completed_cpu_manifest_and_preserves_original_staging(
    operator, monkeypatch, tmp_path
):
    conn, args, calls = ready_fixture(operator, monkeypatch, tmp_path)
    original = (operator.ROOT / "staged.json").read_bytes()
    ready = operator.stage_ready(args)
    assert ready["cpu_preparation"]["prepared_manifest_sha256"] == "c" * 64
    assert (operator.ROOT / "staged.json").read_bytes() == original
    assert [call for call in calls if call[0] == "GET-file"] == [
        ("GET-file", "https://image/v2/images/cpu-manifest/file")
    ]
    operator.verify_ready(conn)
    altered = tmp_path / "altered-wrapper.py"
    altered.write_text("different")
    ready["worker_wrapper_path"] = str(altered)
    with pytest.raises(ValueError, match="bytes changed"):
        operator.verify_ready(conn, ready)


def test_stage_ready_rejects_partial_cpu_result(operator, monkeypatch, tmp_path):
    _, args, _ = ready_fixture(operator, monkeypatch, tmp_path, status="partial")
    with pytest.raises(ValueError, match="CPU preparation is incomplete"):
        operator.stage_ready(args)
    assert not (operator.ROOT / "ready.json").exists()


def test_ready_cloudinit_writes_shared_module_and_wrapper_separately(operator):
    cfg = {
        "lease_ends_at": operator.SUNDAY_END,
        "cpu_preparation": {"prepared_manifest_sha256": "c" * 64},
    }
    data = json.loads(
        base64.b64decode(operator.cloudinit(cfg, "WRAPPER", "ORIGINAL-SHARED"))
        .decode()
        .split("\n", 1)[1]
    )
    files = {row["path"]: row["content"] for row in data["write_files"]}
    assert files["/root/a10-worker.py"] == "WRAPPER"
    assert files["/root/chameleon_a10_worker.py"] == "ORIGINAL-SHARED"
    assert json.loads(files["/root/a10-cloud.json"])["cpu_preparation"] == cfg["cpu_preparation"]


def test_stage_ready_binds_optional_label_code_without_downloading_it(
    operator, monkeypatch, tmp_path
):
    conn, args, calls = ready_fixture(operator, monkeypatch, tmp_path)
    code = {
        "id": "label-code",
        "sha256": operator.LABEL_AUDIT_SHA256,
        "sha512": "e" * 128,
        "bytes": 1234,
    }
    path = tmp_path / "label-code-record.json"
    path.write_text(json.dumps(code))
    args.label_audit_code_record = path
    original = operator.verify_image

    def metadata(conn, record):
        if record["id"] == "label-code":
            return Obj(
                properties={
                    "vlm_study": operator.STUDY,
                    "vlm_kind": "label-audit-code",
                    "vlm_lease_id": "cpu-lease",
                }
            )
        return original(conn, record)

    monkeypatch.setattr(operator, "verify_image", metadata)
    ready = operator.stage_ready(args)
    assert ready["label_audit_code"] == code
    assert all("label-code/file" not in call[1] for call in calls if call[0] == "GET-file")
    assert len(operator.required_aggregates()) == 11
    ready["label_audit_code"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="label-audit code"):
        operator.verify_ready(conn, ready)


def test_optional_label_aggregate_requires_all_five_reports_and_exact_scope(operator, monkeypatch):
    setup(operator, monkeypatch)
    code = {
        "id": "label-code",
        "sha256": operator.LABEL_AUDIT_SHA256,
        "sha512": "e" * 128,
        "bytes": 1234,
    }
    cpu = {"id": "cpu-manifest"}
    operator.save("ready.json", {"label_audit_code": code, "cpu_preparation": {"manifest": cpu}})
    value = {
        "study": operator.STUDY,
        "producer_source_sha256": operator.SOURCE,
        "config_sha256": operator.CONFIG,
        "test_split_used": False,
        "model_inference_performed": False,
        "new_conditions": ["natural_j", "natural_remainder", "matched_remainder", "matched_full"],
        "source_label_audit_code": code,
        "source_cpu_manifest": cpu,
        "reports": {
            name: {"model_inference_performed": False}
            for name in ("a8", "a9", "a8-on-a9-cohort", "a8-a9-matched", "remainder")
        },
    }
    operator.validate_label_audit(value)
    operator.validate_compressed_label_audit(gzip.compress(json.dumps(value).encode(), mtime=0))
    assert "label-audit-aggregate.json.gz" in operator.required_aggregates()
    assert "label-audit-aggregate.json" not in operator.PUBLIC
    value["reports"].pop("remainder")
    with pytest.raises(ValueError, match="source/cohort"):
        operator.validate_label_audit(value)
    with pytest.raises(ValueError, match="source/cohort"):
        operator.validate_compressed_label_audit(gzip.compress(json.dumps(value).encode()))


def test_compressed_label_export_is_bounded_before_json_or_output(operator, monkeypatch):
    called = []
    monkeypatch.setattr(operator, "validate_label_audit", lambda value: called.append(value))
    with pytest.raises(ValueError, match="compressed label aggregate"):
        operator.validate_compressed_label_audit(b"x" * (10 * 1024**2 + 1))
    bomb = gzip.compress(b"x" * (100 * 1024**2 + 1), mtime=0)
    with pytest.raises(ValueError, match="uncompressed label aggregate"):
        operator.validate_compressed_label_audit(bomb)
    assert called == []


def selected_sunday(op, path):
    record = {
        "study": op.STUDY,
        "approved": True,
        "start_at": op.SUNDAY_START,
        "end_at": op.SUNDAY_END,
        "max_h100_hours": 4,
        "max_service_units": 16,
        "authorization_source": "User selected Reserve Sunday's opening.",
    }
    path.write_text(json.dumps(record))
    return record


def test_generated_reservation_flavor_is_used_and_original_h100_binding_is_checked(
    operator, monkeypatch
):
    _, lease, calls = setup(operator, monkeypatch)
    operator.save("lease.json", lease)
    operator.launch()
    spec = next(call[1] for call in calls if call[0] == "create_server")
    assert spec["flavor_id"] == "reserved-h100" and spec["flavor_id"] != operator.FLAVOR
    changed = json.loads(json.dumps(lease))
    changed["reservations"][0]["flavor_id"] = "different-generated-flavor"
    with pytest.raises(ValueError, match="binding changed"):
        operator.reserved_flavor(changed, lease)
    properties = json.loads(changed["reservations"][0]["resource_properties"])
    properties["extra_specs"]["pci_passthrough:alias"] = "h100:2"
    changed["reservations"][0]["resource_properties"] = json.dumps(properties)
    with pytest.raises(ValueError, match="original full-H100"):
        operator.reserved_flavor(changed)


def test_public_lease_summary_excludes_provider_identity_fields(operator, monkeypatch):
    _, lease, _ = setup(operator, monkeypatch)
    lease.update(trust_id="PRIVATE_TRUST", user_id="PRIVATE_USER", project_id="PRIVATE_PROJECT")
    summary = operator.lease_summary(lease)
    assert summary["reserved_flavor_id"] == "reserved-h100" and summary["reservation_count"] == 1
    assert "PRIVATE_" not in json.dumps(summary)


def test_selected_sunday_can_be_booked_before_bootstrap_token_is_fresh(
    operator, monkeypatch, tmp_path
):
    _, _, calls = setup(operator, monkeypatch)
    path = tmp_path / "schedule.json"
    selected_sunday(operator, path)
    operator.reserve(operator.SUNDAY_START, path)
    body = next(call[2] for call in calls if call[0] == "POST")
    assert body["start_date"] == "2026-11-15 23:30"
    assert body["end_date"] == "2026-11-16 03:30"
    assert operator.read("schedule-approval.json")["approved"]
    assert sum(call[0] == "POST" for call in calls) == 1


def test_future_exception_requires_exact_window_and_explicit_schedule_approval(
    operator, monkeypatch, tmp_path
):
    _, _, calls = setup(operator, monkeypatch)
    path = tmp_path / "schedule.json"
    selected_sunday(operator, path)
    with pytest.raises(ValueError):
        operator.reserve(operator.SUNDAY_START)
    with pytest.raises(ValueError, match="only the approved Sunday"):
        operator.reserve("2026-11-15T23:31:00Z", path)
    record = json.loads(path.read_text())
    record["end_at"] = "2026-11-16T04:30:00Z"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="exact selected Sunday"):
        operator.reserve(operator.SUNDAY_START, path)
    assert calls == []


def test_sunday_launch_still_requires_token_outliving_lease(operator, monkeypatch, tmp_path):
    _, lease, calls = setup(operator, monkeypatch)
    lease.update(start_date="2026-11-15 23:30", end_date="2026-11-16 03:30")
    operator.save("lease.json", lease)
    monkeypatch.setattr(
        operator, "now", lambda: operator.date(operator.SUNDAY_START) + timedelta(minutes=1)
    )
    conn, _, _ = operator.connect()
    conn.session.auth.get_access = lambda _: Obj(expires=operator.date("2026-11-16T03:59:00Z"))
    with pytest.raises(ValueError, match="outlive"):
        operator.launch()
    assert not any(call[0] == "create_server" for call in calls)


def unlaunched_sunday(op, monkeypatch, tmp_path):
    conn, lease, calls = setup(op, monkeypatch)
    path = tmp_path / "schedule.json"
    op.save("schedule-approval.json", selected_sunday(op, path))
    lease.update(start_date="2026-11-15 23:30", end_date="2026-11-16 03:30", status="PENDING")
    op.save("lease.json", lease)
    op.save(
        "reservation-intent.json",
        {**lease, "reservations": [{"flavor_id": op.FLAVOR, "amount": 1}]},
    )
    alive = {"lease": True}

    def get(url, **kwargs):
        calls.append(("GET-lease", url))
        return (
            Obj(status_code=200, raise_for_status=lambda: None, json=lambda: {"lease": lease})
            if alive["lease"]
            else Obj(status_code=404)
        )

    def delete(url, **kwargs):
        calls.append(("DELETE-lease", url))
        alive["lease"] = False
        return Obj(status_code=204)

    conn.session.get, conn.session.delete = get, delete
    return conn, lease, calls


def test_cancel_unlaunched_only_removes_exact_owned_future_lease(operator, monkeypatch, tmp_path):
    _, _, calls = unlaunched_sunday(operator, monkeypatch, tmp_path)
    operator.save("reservation-rejected-0001.json", {"preserved": True})
    result = operator.cancel_unlaunched()
    assert result["lease_inactive"] and result["volumes_modified"] is False
    assert [call[0] for call in calls] == ["GET-lease", "DELETE-lease", "GET-lease"]
    assert operator.read("reservation-rejected-0001.json") == {"preserved": True}
    operator.cancel_unlaunched()
    assert sum(call[0] == "DELETE-lease" for call in calls) == 1


@pytest.mark.parametrize("blocker", ["launch-intent.json", "instance.json", "volume.json"])
def test_cancel_unlaunched_refuses_existing_or_ambiguous_launch(
    operator, monkeypatch, tmp_path, blocker
):
    _, _, calls = unlaunched_sunday(operator, monkeypatch, tmp_path)
    operator.save(blocker, {"id": "possibly-created"})
    with pytest.raises(RuntimeError, match="ambiguous launch"):
        operator.cancel_unlaunched()
    assert calls == []


def test_cancel_unlaunched_refuses_existing_server_and_started_window(
    operator, monkeypatch, tmp_path
):
    conn, _, calls = unlaunched_sunday(operator, monkeypatch, tmp_path)
    conn.compute.servers = lambda: [Obj(id="unknown")]
    with pytest.raises(RuntimeError, match="servers are present"):
        operator.cancel_unlaunched()
    assert calls == []
    conn.compute.servers = lambda: []
    monkeypatch.setattr(operator, "now", lambda: operator.date(operator.SUNDAY_START))
    with pytest.raises(RuntimeError, match="only before"):
        operator.cancel_unlaunched()
    assert calls == []
