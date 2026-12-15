from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from vlm_jspace.artifacts import (
    CodeProvenance,
    ExecutionProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    stable_hash,
)
from vlm_jspace.jlens_view import comparison_rows, load_jlens_run, write_presentation_figure


def test_completed_cpu_jlens_artifact_renders_a_figure(tmp_path: Path) -> None:
    config = {"schema_version": 1}
    now = datetime.now(UTC).isoformat()
    manifest = RunManifest(
        schema_version=1,
        run_id="jlens-view-test",
        parent_run_ids=(),
        run_kind="engineering_smoke",
        created_at_utc=now,
        updated_at_utc=now,
        command=("test",),
        config=config,
        config_hash=stable_hash(config),
        code=CodeProvenance("1" * 40, False, None),
        resources=ResourceProvenance(
            model_id="example/text-model",
            model_revision="2" * 40,
            tokenizer_revision="2" * 40,
            processor_revision=None,
            lens_id="jlens@test:L1-to-L2",
            lens_hash="3" * 64,
            jspace_dictionary_id=None,
            jspace_dictionary_hash=None,
            dataset_manifest_hash=None,
            dataset_annotation_hash=None,
        ),
        execution=ExecutionProvenance(4, "float32", "pytorch", "cpu", (1,), 2, ("last",)),
        lens_fit=None,
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )
    tokens = [{"token": " The", "logit": 1.25}]
    readout = {
        "prompt_id": "eval-one",
        "input_token": ".",
        "token_position": 4,
        "ordinary_logit_lens": tokens,
        "jacobian_lens": tokens,
        "model_final": tokens,
    }
    metrics = {
        "total_elapsed_seconds": 1.5,
        "peak_process_rss_bytes": 1_000_000_000,
        "wrapper_upstream_max_abs_error": {"jacobian_lens": 0.0},
        "observer_noop_model_logits_max_abs_error": 0.0,
        "checkpoint_roundtrip_max_abs_error": 0.0,
    }
    store = RunStore(tmp_path)
    run_dir = store.create(manifest)
    store.write_jsonl(manifest.run_id, "readouts", [readout])
    store.write_metrics(manifest.run_id, metrics)
    store.finish(manifest.run_id, "completed")

    run = load_jlens_run(run_dir)
    figure = write_presentation_figure(run)

    assert len(comparison_rows(run)) == 3
    assert Image.open(figure).size == (1600, 900)
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "completed"
