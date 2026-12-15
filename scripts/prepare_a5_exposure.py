"""Freeze all verified A1–A4 training-photo exposure before fresh A5 recruitment."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from vlm_jspace.artifacts import sha256_file
from vlm_jspace.data.manifest import _inside_git_worktree
from vlm_jspace.restoration_early_run import freeze
from vlm_jspace.restoration_groups_run import load_config, load_exposure

A4_PRODUCER = "dd8724978d4f0cb5ab04707dab93cfec5d050f47"
A4_ARCHIVE = "6f2ece094e74209bc82d4817338759f5c8a31ff61ce1fc6951310cdcb729e60a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior-exposure", "a4-run", "a4-archive", "a4-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if _inside_git_worktree(args.output.resolve()):
        raise ValueError("private exposure identities must remain outside Git")
    old = load_exposure(
        args.prior_exposure, load_config(Path("configs/experiment-a4-v1-h100.json"))
    )
    run = args.a4_run
    protocol = json.loads((run / "protocol.json").read_text())
    audit = json.loads(args.a4_audit.read_text())
    if (
        sha256_file(args.a4_archive) != A4_ARCHIVE
        or protocol["code"]["git_commit"] != A4_PRODUCER
        or protocol["code"]["git_dirty"] is not False
        or not (run / "completed.json").exists()
        or not audit["independent_audit_passed"]
        or audit["producer_commit"] != A4_PRODUCER
        or sha256_file(args.prior_exposure) != protocol["exposure_source_sha256"]
    ):
        raise ValueError("A4 archive, immutable producer and completed audit must verify")
    for name, expected in protocol["source_sha256"].items():
        content = subprocess.check_output(["git", "show", f"{A4_PRODUCER}:src/vlm_jspace/{name}"])
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("A4 source hash mismatch")
    screens = {
        str(p.relative_to(run)): sha256_file(p) for p in sorted((run / "screen").glob("*.json"))
    }
    records = [json.loads((run / p).read_text()) for p in screens]
    excluded = set(old["excluded_original_images"]) | set(protocol["excluded_original_images"])
    excluded.update(r["base_image_id"] for r in records)
    cohort = json.loads((run / "selected.json").read_text())
    if not {r["base_image_id"] for r in cohort["pairs"]}.issubset(excluded):
        raise ValueError("scientific cohort not covered by exposure source")
    states = {}
    for directory in ("states", "engineering-states"):
        for p in (run / directory).glob("*.pt"):
            digest = sha256_file(p)
            if digest != json.loads(p.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("A4 native checksum mismatch")
            states[str(p.relative_to(run))] = digest
    if len(screens) != 100 or len(states) != 36 or len(excluded) != 291:
        raise ValueError("A4 completed inventory differs from frozen evidence")
    freeze(
        args.output,
        {
            "schema_version": 1,
            "study": "experiment-a5-exposure-source-v1",
            "model_revision": old["model_revision"],
            "train_annotation_sha256": old["train_annotation_sha256"],
            "checkpoint": json.loads((run / "checkpoint.json").read_text()),
            "prior_exposure_sha256": sha256_file(args.prior_exposure),
            "a4_archive_sha256": A4_ARCHIVE,
            "a4_producer_commit": A4_PRODUCER,
            "a4_audit_sha256": sha256_file(args.a4_audit),
            "a4_protocol_sha256": sha256_file(run / "protocol.json"),
            "a4_screen_sha256": screens,
            "a4_native_sha256": states,
            "engineering_image": protocol["engineering_image"],
            "excluded_original_images": sorted(excluded),
            "exposure_counts": {"a1_a2_a3": 240, "additional_a4": 51, "total": 291},
        },
    )
    print(
        json.dumps(
            {
                "excluded_training_photographs": len(excluded),
                "source_sha256": sha256_file(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
