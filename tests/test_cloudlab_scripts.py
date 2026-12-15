from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path


def test_cloudlab_scripts_are_valid_and_collect_only_review_material(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    scripts = sorted((root / "scripts" / "cloudlab").glob("*.sh"))
    for script in scripts:
        subprocess.run(["bash", "-n", script], check=True)

    artifacts = tmp_path / "artifacts"
    run = artifacts / "sample-run"
    preflight = artifacts / "sample-preflight"
    run.mkdir(parents=True)
    preflight.mkdir()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "sample-run",
                "path": str(tmp_path),
                "token": "hf_not-safe",
                "tokenizer_revision": "0123456789abcdef",
            }
        )
    )
    (run / "metrics.json").write_text(json.dumps({"accuracy": 0.5}))
    (run / "readouts.jsonl").write_text('{"private": "value"}\n{"private": "value"}\n')
    (run / "model.safetensors").write_bytes(b"weights")
    (run / ".env").write_text("PASSWORD=not-safe")
    (preflight / "environment-summary.json").write_text(
        json.dumps({"hostname": "private-host", "cuda_visible": True})
    )

    environment = os.environ | {
        "VLM_JSPACE_CLOUDLAB_ROOT": str(tmp_path),
        "VLM_JSPACE_ARTIFACT_ROOT": str(artifacts),
        "VLM_JSPACE_PYTHON": sys.executable,
    }
    subprocess.run(
        ["bash", root / "scripts/cloudlab/collect.sh", "sample-run", "sample-preflight"],
        cwd=root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    bundles = list((artifacts / "review-bundles").glob("*.tar.gz"))
    assert len(bundles) == 1
    with tarfile.open(bundles[0]) as archive:
        names = archive.getnames()
        assert all("safetensors" not in name and ".env" not in name for name in names)
        manifest_member = next(name for name in names if name.endswith("/manifest.json"))
        manifest = json.load(archive.extractfile(manifest_member))  # type: ignore[arg-type]
        jsonl_member = next(name for name in names if name.endswith("/jsonl-summary.json"))
        jsonl = json.load(archive.extractfile(jsonl_member))  # type: ignore[arg-type]
        contents = "\n".join(
            archive.extractfile(name).read().decode(errors="replace")  # type: ignore[union-attr]
            for name in names
            if archive.getmember(name).isfile()
        )
    assert manifest == {
        "path": "<redacted-path>",
        "run_id": "sample-run",
        "token": "<redacted>",
        "tokenizer_revision": "0123456789abcdef",
    }
    assert jsonl["files"][0]["records"] == 2
    assert str(tmp_path) not in contents
    assert "hf_not-safe" not in contents
    assert "private-host" not in contents
