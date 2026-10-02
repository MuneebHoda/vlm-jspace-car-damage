from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from vlm_jspace.artifacts import stable_hash
from vlm_jspace.followup_sparse import (
    REVISION,
    audit_sparse_pursuit,
    load_train_states,
    tensor_material_sha256,
)


def test_sparse_audit_checks_orientation_chunking_and_discloses_greedy_gap() -> None:
    audit = audit_sparse_pursuit()
    assert audit["passed"]
    gaps = [row["optimization_gap_l2"] for row in audit["tiny_exhaustive_examples"]]
    assert min(gaps) >= -1e-6
    assert max(gaps) > 0.01
    assert all(
        row["solver"]["all_corrections_converged"] for row in audit["tiny_exhaustive_examples"]
    )


def test_material_hash_detects_weight_dtype_shape_and_order_changes() -> None:
    value = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    original = tensor_material_sha256(value, chunk_rows=1)
    assert original == tensor_material_sha256(value, chunk_rows=3)
    assert original != tensor_material_sha256(value.reshape(4, 3))
    assert original != tensor_material_sha256(value.to(torch.bfloat16))
    assert original != tensor_material_sha256(value.flip(0))
    changed = value.clone()
    changed[0, 0] = 0.01
    assert original != tensor_material_sha256(changed)


def test_source_guard_rejects_validation_before_reading_captures(tmp_path: Path) -> None:
    run = tmp_path / "source"
    run.mkdir()
    (run / "manifest.json").write_text(
        json.dumps({"status": "completed", "resources": {"model_revision": REVISION}})
    )
    cohort = {"split": "validation", "seed": 17, "image_ids": ["validation:1"]}
    cohort["cohort_sha256"] = stable_hash(cohort)
    path = tmp_path / "cohort.json"
    path.write_text(json.dumps(cohort))
    with pytest.raises(ValueError, match="train ordering"):
        load_train_states(run, path, 1)
