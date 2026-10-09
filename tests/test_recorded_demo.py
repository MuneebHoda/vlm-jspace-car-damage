from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PIL import Image

from vlm_jspace.artifacts import (
    CodeProvenance,
    ExecutionProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    stable_hash,
)
from vlm_jspace.checkpoints import PINNED_QWEN_3B
from vlm_jspace.recorded_demo import build_recorded_page
from vlm_jspace.steering_demo import summarize_records


def _partial_run(root: Path, *, identity: str = "validation:13") -> None:
    config = {"demo_schema_version": 1, "synthetic": False}
    now = datetime.now(UTC).isoformat()
    manifest = RunManifest(
        schema_version=1,
        run_id="partial-steering",
        parent_run_ids=(),
        run_kind="exploratory",
        created_at_utc=now,
        updated_at_utc=now,
        command=("test",),
        config=config,
        config_hash=stable_hash(config),
        code=CodeProvenance(None, False, None),
        resources=ResourceProvenance(
            PINNED_QWEN_3B.model_id,
            PINNED_QWEN_3B.model_revision,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
        execution=ExecutionProvenance(
            4, "bfloat16", "pytorch", "cuda", (32,), None, ("final_user",)
        ),
        lens_fit=None,
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )
    base = {
        "image_identity": identity,
        "image_relative_path": "CarDD_COCO/val2017/000013.jpg",
        "dataset_split": "validation",
        "annotated_labels": ["dent"],
        "target_label": "dent",
        "target_presence": "present",
        "target_hit": False,
        "output_valid": False,
        "raw_response": "</script><script>alert('saved')</script>",
        "error": None,
    }
    records = [
        {**base, "condition": "baseline", "layer": None, "status": "completed"},
        {
            **base,
            "condition": "targeted",
            "layer": 32,
            "status": "failed",
            "error": "GPU failed at /private/research/model; password=fixture-secret",
        },
        {**base, "condition": "random", "layer": 32, "status": "not_run", "random_seed": 101},
    ]
    store = RunStore(root)
    store.create(manifest)
    store.write_jsonl(manifest.run_id, "predictions", records)
    store.write_metrics(manifest.run_id, {"summary": summarize_records(records)})
    store.finish(manifest.run_id, "interrupted", diagnostic="interrupted fixture")


def test_static_replay_preserves_partial_status_and_escapes_saved_payload(tmp_path: Path) -> None:
    _partial_run(tmp_path / "runs" / "demo")
    dataset = tmp_path / "dataset"
    photo = dataset / "CarDD_COCO/val2017/000013.jpg"
    photo.parent.mkdir(parents=True)
    Image.new("RGB", (1000, 500), "white").save(photo)
    assets = tmp_path / "site/recorded/assets"
    page, counts = build_recorded_page(
        tmp_path / "runs",
        tmp_path / "missing-restoration",
        tmp_path / "missing-text",
        dataset,
        assets,
    )
    match = re.search(
        r'<script type="application/json" id="recorded-data">(.*?)</script>', page, re.S
    )
    assert match is not None
    payload = json.loads(match.group(1))
    run = payload["steering"][0]
    assert run["status"] == "interrupted"
    assert {row[-1] for row in run["cases"][0]["rows"]} == {"completed", "failed", "not_run"}
    assert run["cases"][0]["rows"][0][2] == "</script><script>alert('saved')</script>"
    assert "</script><script>alert" not in page and "fixture-secret" not in page
    assert "/private/research" not in page
    assert counts["steering_records"] == 3 and counts["restoration_runs"] == 0
    assert "window.setRecordedView=function(view)" in page
    assert 'src="/assets/embedded.js"' in page
    thumbnail = next(assets.glob("*.jpg"))
    with Image.open(thumbnail) as opened:
        assert opened.size == (640, 320)
    assert thumbnail.read_bytes() != photo.read_bytes()


def test_static_replay_rejects_test_case_before_copying_photographs(tmp_path: Path) -> None:
    _partial_run(tmp_path / "runs", identity="test:13")
    assets = tmp_path / "assets"
    with pytest.raises(ValueError, match="validation images"):
        build_recorded_page(
            tmp_path / "runs", tmp_path / "none", tmp_path / "none", tmp_path / "dataset", assets
        )
    assert not list(assets.glob("*.jpg"))
