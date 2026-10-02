from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from vlm_jspace.artifacts import (
    CodeProvenance,
    ExecutionProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    stable_hash,
)
from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.steering import (
    AppliedAddition,
    SteeringError,
    _append_record,
    additive_delta,
    cpu_memory_feasibility,
    matched_random_delta,
    unit_direction,
)


class AddBlock(nn.Module):
    def __init__(self, amount: float) -> None:
        super().__init__()
        self.amount = amount

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.amount


def run(blocks: nn.ModuleList, hidden: Tensor) -> Tensor:
    for block in blocks:
        hidden = block(hidden)
    return hidden


def test_zero_strength_is_identity_and_hook_targets_one_layer_and_token() -> None:
    source = torch.tensor([[1.0, 2.0, 3.0]])
    zero, norm = additive_delta(source, torch.ones_like(source), 0)
    torch.testing.assert_close(zero, torch.zeros_like(zero))
    assert norm == 0

    blocks = nn.ModuleList([AddBlock(1), AddBlock(2)])
    hidden = torch.zeros(1, 3, 3)
    addition = AppliedAddition(position=1, delta=torch.tensor([[0.5, -0.5, 1.0]]), actual_norms=[])
    with scoped_decoder_residual_hooks(
        blocks,
        [ResidualHookSpec("targeted", 1, replacement=addition, capture=False)],
    ):
        assert not blocks[0]._forward_hooks and len(blocks[1]._forward_hooks) == 1
        changed = run(blocks, hidden)

    expected = torch.full_like(hidden, 3)
    expected[0, 1] += torch.tensor([0.5, -0.5, 1.0])
    torch.testing.assert_close(changed, expected)
    assert addition.actual_norms == pytest.approx([math.sqrt(1.5)])
    assert all(not block._forward_hooks for block in blocks)


def test_hook_cleanup_after_intervention_failure() -> None:
    blocks = nn.ModuleList([AddBlock(0)])
    bad = AppliedAddition(position=1, delta=torch.zeros(1, 2), actual_norms=[])

    with pytest.raises(SteeringError, match="match"):
        with scoped_decoder_residual_hooks(
            blocks, [ResidualHookSpec("bad", 0, replacement=bad, capture=False)]
        ):
            run(blocks, torch.zeros(1, 3, 4))

    assert not blocks[0]._forward_hooks


def test_seeded_random_controls_match_the_targeted_actual_norm() -> None:
    source = torch.linspace(-2, 2, 32, dtype=torch.bfloat16).reshape(1, -1)
    targeted, target_norm = additive_delta(source, torch.arange(1, 33), 5.0)
    first, first_norm = matched_random_delta(source, target_norm, seed=101)
    repeated, repeated_norm = matched_random_delta(source, target_norm, seed=101)
    different, different_norm = matched_random_delta(source, target_norm, seed=202)

    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    assert not torch.equal(first, different)
    assert first_norm == pytest.approx(target_norm, rel=0.02)
    assert repeated_norm == pytest.approx(target_norm, rel=0.02)
    assert different_norm == pytest.approx(target_norm, rel=0.02)
    assert torch.isfinite(targeted).all()


@pytest.mark.parametrize(
    "direction",
    [torch.zeros(4), torch.tensor([0.0, float("nan")]), torch.zeros(2, 2)],
)
def test_invalid_directions_are_rejected(direction: Tensor) -> None:
    with pytest.raises(SteeringError):
        unit_direction(direction)


def test_cpu_memory_preflight_reserves_headroom() -> None:
    gib = 1024**3
    blocked = cpu_memory_feasibility(7 * gib, 16 * gib)
    feasible = cpu_memory_feasibility(1 * gib, 16 * gib)

    assert blocked["feasible"] is False
    assert blocked["required_bytes"] == 14 * gib + (16 * gib) // 5
    assert feasible["feasible"] is True


def test_each_record_is_persisted_with_partial_metrics(tmp_path: Path) -> None:
    config = {"synthetic": False}
    now = datetime.now(UTC).isoformat()
    manifest = RunManifest(
        schema_version=1,
        run_id="incremental-demo",
        parent_run_ids=(),
        run_kind="exploratory",
        created_at_utc=now,
        updated_at_utc=now,
        command=("test",),
        config=config,
        config_hash=stable_hash(config),
        code=CodeProvenance(None, True, None),
        resources=ResourceProvenance(
            model_id="model",
            model_revision="revision",
            tokenizer_revision="revision",
            processor_revision="revision",
            lens_id=None,
            lens_hash=None,
            jspace_dictionary_id=None,
            jspace_dictionary_hash=None,
            dataset_manifest_hash=None,
            dataset_annotation_hash=None,
        ),
        execution=ExecutionProvenance(4, "float32", "test", "cpu", (1,), None, ("token",)),
        lens_fit=None,
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )
    store = RunStore(tmp_path)
    run_dir = store.create(manifest)
    records: list[dict[str, object]] = []
    started = time.perf_counter()
    first = {
        "image_identity": "validation:13",
        "condition": "baseline",
        "status": "completed",
        "output_valid": True,
        "target_hit": False,
        "error": None,
    }
    second = {**first, "condition": "targeted", "prediction_changed": False}

    _append_record(store, manifest.run_id, records, first, started, torch.device("cpu"))
    assert len((run_dir / "predictions.jsonl").read_text().splitlines()) == 1
    _append_record(store, manifest.run_id, records, second, started, torch.device("cpu"))

    assert len((run_dir / "predictions.jsonl").read_text().splitlines()) == 2
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["execution_status"] == "running"
    assert metrics["summary"]["record_count"] == 2
