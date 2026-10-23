"""Reverify immutable A1–A3 archives and freeze the private A4 exclusion source."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from vlm_jspace.artifacts import sha256_file
from vlm_jspace.data.manifest import _inside_git_worktree
from vlm_jspace.experiments import REVISION
from vlm_jspace.restoration_early_run import freeze
from vlm_jspace.restoration_groups_run import A3_ARCHIVE, A3_PRODUCER
from vlm_jspace.restoration_scope_run import load_config, load_exposure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "a1-archive",
        "a2-archive",
        "a3-archive",
        "a3-run",
        "prior-exposure",
        "a3-audit",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if _inside_git_worktree(args.output.resolve()):
        raise ValueError(
            "the exposure source contains private identities and must stay outside Git"
        )
    old = load_exposure(
        args.prior_exposure, load_config(Path("configs/experiment-a3-v1-a100.json"))
    )
    for path, expected in (
        (args.a1_archive, old["a1_archive_sha256"]),
        (args.a2_archive, old["a2_archive_sha256"]),
        (args.a3_archive, A3_ARCHIVE),
    ):
        if sha256_file(path) != expected:
            raise ValueError("prior archive checksum mismatch")
    run = args.a3_run
    protocol = json.loads((run / "protocol.json").read_text())
    audit = json.loads(args.a3_audit.read_text())
    if (
        not (run / "completed.json").is_file()
        or not audit["independent_audit_passed"]
        or audit["producer_commit"] != A3_PRODUCER
        or protocol["code"]["git_commit"] != A3_PRODUCER
        or protocol["code"]["git_dirty"] is not False
        or sha256_file(args.prior_exposure) != protocol["exposure_source_sha256"]
    ):
        raise ValueError("A3 must have a completed independent audit and immutable producer")
    for name, expected in protocol["source_sha256"].items():
        content = subprocess.check_output(["git", "show", f"{A3_PRODUCER}:src/vlm_jspace/{name}"])
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("A3 source code mismatch")
    screens = {
        str(p.relative_to(run)): sha256_file(p) for p in sorted((run / "screen").glob("*.json"))
    }
    records = [json.loads((run / p).read_text()) for p in screens]
    excluded = (
        set(old["excluded_original_images"])
        | set(protocol["excluded_original_images"])
        | {r["base_image_id"] for r in records}
    )
    states = {}
    for directory in ("states", "engineering-states"):
        for path in sorted((run / directory).glob("*.pt")):
            digest = sha256_file(path)
            if digest != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("A3 native state checksum mismatch")
            states[str(path.relative_to(run))] = digest
    if len(screens) != 146 or len(states) != 36 or len(excluded) != 240:
        raise ValueError("A1–A3 source inventory differs from the completed studies")
    freeze(
        args.output,
        {
            "schema_version": 1,
            "study": "experiment-a4-exposure-source-v1",
            "model_revision": REVISION,
            "train_annotation_sha256": old["train_annotation_sha256"],
            "prior_a1_a2_source_sha256": sha256_file(args.prior_exposure),
            "a1_archive_sha256": old["a1_archive_sha256"],
            "a2_archive_sha256": old["a2_archive_sha256"],
            "a3_archive_sha256": A3_ARCHIVE,
            "a3_producer_commit": A3_PRODUCER,
            "a3_checkpoint": json.loads((run / "checkpoint.json").read_text()),
            "a3_protocol_sha256": sha256_file(run / "protocol.json"),
            "a3_independent_reaudit_sha256": sha256_file(args.a3_audit),
            "a3_screen_file_sha256": screens,
            "a3_native_state_sha256_verified": states,
            "excluded_original_images": sorted(excluded),
            "exclusion_counts": {
                "prior_a1_a2": 166,
                "additional_a3_engineering_and_screening": 74,
                "total": 240,
            },
            "previous_records_for_planning_only": True,
        },
    )
    print(
        json.dumps(
            {"excluded_training_images": len(excluded), "source_sha256": sha256_file(args.output)}
        )
    )


if __name__ == "__main__":
    main()
