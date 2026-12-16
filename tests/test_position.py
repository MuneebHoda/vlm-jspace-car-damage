"""A9 analytic reductions, immutable configuration, and cloud-only artifact policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from vlm_jspace.position_prepare import remote_only
from vlm_jspace.position_study import (
    FROZEN,
    VARIANTS,
    CompletionBudget,
    load_config,
    position_sets,
    public_file,
    reduce_gradient,
    select_behavior,
)


@pytest.mark.parametrize("variant", VARIANTS)
def test_positional_reduction_matches_independent_causal_formula(variant):
    source = torch.arange(66, dtype=torch.float64).reshape(1, 22, 3).requires_grad_()
    a = torch.tensor([[1.0, 2.0, 4.0], [3.0, 5.0, 8.0], [6.0, 7.0, 9.0]], dtype=torch.float64)
    b = torch.tensor([[0.5, 0.1, 0.2], [0.3, 0.7, 0.4], [0.6, 0.9, 0.8]], dtype=torch.float64)
    target = source @ a + (source @ b).cumsum(1)
    positions, targets = position_sets(22, [17, 18], variant)
    expected = torch.tensor(
        [
            [
                sum(
                    float(a[j, i]) * int(s in targets)
                    + float(b[j, i]) * sum(t >= s for t in targets)
                    for s in positions
                )
                / len(positions)
                for j in range(3)
            ]
            for i in [0, 2]
        ],
        dtype=torch.float32,
    )
    actual = reduce_gradient(source, target, positions, targets, [0, 2])
    assert torch.allclose(actual, expected, rtol=0, atol=1e-6)


def test_future_source_cannot_affect_earlier_target():
    source = torch.randn(1, 22, 3, requires_grad=True)
    result = reduce_gradient(source, source.cumsum(1), [20], [17], [0, 1, 2])
    assert torch.equal(result, torch.zeros(3, 3))


def test_target_effects_are_summed_and_sources_are_averaged():
    source = torch.ones(1, 22, 2, requires_grad=True)
    actual = reduce_gradient(source, source.cumsum(1), [16, 17], [18, 19, 20], [0, 1])
    assert torch.equal(actual, torch.eye(2) * 3)


def test_pooled_transport_matches_existing_reference_with_real_hooks(monkeypatch):
    from types import SimpleNamespace

    from torch import nn

    import vlm_jspace.position_transport as positional
    from vlm_jspace.compact_transport import transport_rows

    class Causal(nn.Module):
        def forward(self, value):
            a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=value.dtype)
            b = torch.tensor([[0.2, 0.3], [0.5, 0.7]], dtype=value.dtype)
            return value @ a + (value @ b).cumsum(1)

    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(27)] + [Causal()])

        def forward(self, **kwargs):
            hidden = torch.arange(44, dtype=torch.float64).reshape(1, 22, 2)
            for layer in self.layers:
                hidden = layer(hidden)
            return hidden

    base = Base()
    wrapper = nn.Module()
    wrapper.model = base
    runtime = SimpleNamespace(
        model=wrapper,
        architecture=SimpleNamespace(decoder_blocks=base.layers),
        device=torch.device("cpu"),
    )
    prepared = SimpleNamespace(
        model_inputs={
            "input_ids": torch.ones(1, 22, dtype=torch.long),
            "attention_mask": torch.ones(1, 22),
        },
        on=lambda device: {},
    )
    monkeypatch.setattr(positional, "prefix_token_groups", lambda _: {"image": (17, 18)})
    expected, _ = transport_rows(runtime, prepared, [0, 1], deterministic_backward=True)
    actual, _ = positional.rows(runtime, prepared, "pooled_pooled", [0, 1], lambda: None)
    assert torch.allclose(actual, expected, rtol=0, atol=1e-6)
    assert all(not layer._forward_hooks for layer in base.layers)


@pytest.mark.parametrize(
    "images,variant", [([], "image_pooled"), ([0, 1], "image_prediction"), ([17], "unknown")]
)
def test_empty_or_invalid_position_rules_are_rejected(images, variant):
    with pytest.raises(ValueError):
        position_sets(22, images, variant)


def test_image_positions_preserve_original_valid_mask():
    assert position_sets(22, [14, 15, 16, 17, 21], "image_prediction") == ([16, 17], [21])


def test_behavior_selection_is_fixed_and_does_not_read_outcomes():
    entries = [
        {"base_image_id": f"train:{label}:{i}", "focal_class": label}
        for label, n in [("lamp broken", 80), ("dent", 60), ("scratch", 60)]
        for i in range(n)
    ]
    a = select_behavior(entries)
    assert a == select_behavior(list(reversed(entries))) and len(a) == 60
    with pytest.raises(ValueError):
        select_behavior(entries[:-1])


def test_elapsed_time_is_not_an_execution_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("time.monotonic", lambda: 10**12)
    budget = CompletionBudget(tmp_path, reserve_bytes=0)
    budget.check()
    (tmp_path / "cancel-requested").touch()
    with pytest.raises(RuntimeError, match="cancellation"):
        budget.check()


def test_frozen_config_has_nullable_caps_and_rejects_changes(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(FROZEN))
    assert load_config(path)["execution_budget_seconds"] is None
    path.write_text(json.dumps({**FROZEN, "k": 100}))
    with pytest.raises(ValueError, match="frozen"):
        load_config(path)


def test_repository_configuration_matches_frozen_design():
    root = Path(__file__).resolve().parents[1]
    assert load_config(root / "configs/experiment-a9-v1.json") == FROZEN


def test_local_mac_cannot_prepare_or_fetch_raw_artifacts(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    with pytest.raises(RuntimeError, match="Chameleon"):
        remote_only()
    from vlm_jspace.position_cloudio import credentials

    with pytest.raises(RuntimeError, match="Chameleon"):
        credentials()


@pytest.mark.parametrize(
    "name",
    [
        "results.tar.gz",
        "states.pt",
        "model.safetensors",
        "masks/target.png",
        "../aggregate.json",
        "photo.png",
        "generations.json",
    ],
)
def test_public_allowlist_blocks_raw_results(name):
    assert not public_file(name, 100)


def test_public_allowlist_accepts_only_small_reviewed_files():
    assert public_file("aggregate.json", 100)
    assert public_file("study.png", 1000)
    assert not public_file("aggregate.json", 11 * 1024**2)


def test_lease_deadlines_request_renewal_without_cancelling_work():
    from datetime import UTC, datetime, timedelta

    from vlm_jspace.position_policy import needs_extension, next_action

    start = datetime(2026, 11, 6, tzinfo=UTC)
    end = start + timedelta(hours=4)
    now = start + timedelta(hours=3)
    assert needs_extension(start, end, now, False, 7200)
    assert not needs_extension(start, end, now, True, 7200)
    assert not needs_extension(start, end + timedelta(hours=1), now, False, 7200)
    assert not needs_extension(start, end, now, False, 600)
    assert next_action({"gpu_instance_present": False}) == "resume_fixed_workload"
    assert next_action({"gpu_instance_present": True}) == "monitor"
    assert next_action({"raw_archive_verified": True}) == "audit_remote"
    assert next_action({"audited_archive_verified": True}) == "publish_public_and_cleanup"
    assert next_action({"scientific_error": True}) == "preserve_and_report"


def test_failed_cloud_upload_retries_without_an_elapsed_scientific_cap(tmp_path, monkeypatch):
    import hashlib
    import io
    from contextlib import nullcontext

    import vlm_jspace.position_cloudio as cloud

    path = tmp_path / "synthetic.txt"
    path.write_bytes(b"synthetic test payload")
    monkeypatch.setattr(cloud, "credentials", lambda: {"image_endpoint": "https://images"})
    monkeypatch.setattr(cloud.time, "sleep", lambda _: None)
    attempts = []

    def api(method, url, **kwargs):
        if method == "POST":
            return nullcontext(io.BytesIO(b'{"id":"private-image"}'))
        attempts.append(method)
        if len(attempts) < 3:
            raise OSError("temporary provider failure")
        return nullcontext(io.BytesIO(b""))

    monkeypatch.setattr(cloud, "api", api)
    monkeypatch.setattr(
        cloud,
        "metadata",
        lambda _: {
            "status": "active",
            "visibility": "private",
            "os_hidden": True,
            "os_hash_algo": "sha512",
            "os_hash_value": hashlib.sha512(path.read_bytes()).hexdigest(),
        },
    )
    assert cloud.publish(path, "test")["image_id"] == "private-image"
    assert len(attempts) == 3
