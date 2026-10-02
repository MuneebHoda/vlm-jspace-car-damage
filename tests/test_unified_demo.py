from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vlm_jspace.artifacts import sha256_file
from vlm_jspace.unified_demo import build


def test_unified_bundle_preserves_evidence_and_excludes_qa_and_secrets(tmp_path: Path) -> None:
    research, followup = tmp_path / "research", tmp_path / "followup"
    research.mkdir()
    (research / "images").mkdir()
    (research / "demo/qa").mkdir(parents=True)
    (research / "index.html").write_text("<html><style></style><main>Saved case</main></html>")
    (research / "images/case.html").write_text("<html><style></style>All layers</html>")
    (research / "demo/qa/secret.json").write_text('{"password":"never-publish"}')
    (research / "LOGIN.txt").write_text("never-publish")
    (research / "metrics.json").write_text('{"measured":42}')
    (followup / "assets").mkdir(parents=True)
    (followup / "index.html").write_text("<html><head></head>Frozen case</html>")
    (followup / "assets/aggregate.json").write_text('{"test_split_used":false}')
    (followup / "demo-provenance.json").write_text(
        json.dumps(
            {
                "test_split_used": False,
                "aggregate_sha256": sha256_file(followup / "assets/aggregate.json"),
            }
        )
    )
    args = SimpleNamespace(
        research_report=research,
        followup_demo=followup,
        steering_artifacts=tmp_path / "no-steering",
        restoration_artifacts=tmp_path / "no-restoration",
        jlens_artifacts=tmp_path / "no-text",
        dataset_root=tmp_path / "no-dataset",
        output=tmp_path / "unified",
    )
    summary = build(args)
    assert summary["research_detail_pages"] == 1
    assert (
        gzip.decompress((args.output / "assets/research/images/case.html.gz").read_bytes())
        .decode()
        .endswith("All layers</html>")
    )
    assert json.loads(
        gzip.decompress((args.output / "assets/research/metrics.json.gz").read_bytes())
    ) == {"measured": 42}
    assert (
        "/assets/embedded.js"
        in gzip.decompress((args.output / "assets/followup/index.html.gz").read_bytes()).decode()
    )
    assert not any(
        "secret" in str(path) or path.name == "LOGIN.txt" for path in args.output.rglob("*")
    )
    catalog = json.loads((args.output / "file-sha256.json").read_text())
    assert all(sha256_file(args.output / path) == expected for path, expected in catalog.items())
    with pytest.raises(ValueError, match="new private"):
        build(args)
    args.output = tmp_path / "mismatch"
    (followup / "assets/aggregate.json").write_text('{"test_split_used":false,"changed":true}')
    with pytest.raises(ValueError, match="frozen aggregate"):
        build(args)
