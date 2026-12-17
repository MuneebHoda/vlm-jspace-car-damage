"""Export three verified pilot pairs and one October validation reference for local replay."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from vlm_jspace.artifacts import atomic_write_json, redact_sensitive, sha256_file, stable_hash

from .evidence import CONTROLS, LOCAL_REPLAY, METHODS, READOUT_SOURCE, REVISION, concepts, read_json

PILOT_SHA256 = "167dd2e72fe69e2472e9d49325246c3fe9587f57528c631216df04f8d682c825"


def labels(row: dict[str, Any]) -> set[str]:
    return set(row["generation"]["predicted_labels"])


def pilot_cases(path: Path) -> list[dict[str, Any]]:
    if sha256_file(path) != PILOT_SHA256:
        raise ValueError("A8 pilot archive does not match its verified checkpoint")
    cells: dict[tuple[str, str], dict[str, Any]] = defaultdict(dict)
    pairs = {}
    metadata = {}
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("run-01/")
            if not member.isfile() or not (
                name in ("checkpoint.json", "pilot/completed.json")
                or re.fullmatch(r"pilot/(cells|pairs)/[0-9a-f]{64}\.json", name)
            ):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("Unreadable pilot JSON member")
            row = json.load(stream)
            if name.startswith("pilot/cells/"):
                key = (row["base_image_id"], row["prompt_id"])
                if (
                    not key[0].startswith("train:")
                    or row["condition"] in cells[key]
                    or row["status"] != "completed"
                    or not row["generation"]["parse_success"]
                ):
                    raise ValueError("Unexpected pilot cell")
                cells[key][row["condition"]] = row
            elif name.startswith("pilot/pairs/"):
                pairs[row["base_image_id"], row["prompt_id"]] = row
            else:
                metadata[name] = row
    if (
        metadata["checkpoint.json"]["revision"] != REVISION
        or metadata["pilot/completed.json"]["test_split_used"]
        or len(cells) != 48
        or len({key[0] for key in cells}) != 24
        or sum(map(len, cells.values())) != 624
    ):
        raise ValueError("Expected a complete pinned 7B pilot checkpoint")

    eligible = []
    for key, rows in sorted(cells.items()):
        pair = pairs[key]
        focal = pair["focal_class"]
        if focal in labels(rows["clean"]) - labels(rows["masked"]):
            eligible.append((key, rows, pair))

    chosen: dict[str, dict[str, Any]] = {}
    used = set()
    for case_id, title, method in (
        ("collateral", "Recovery with collateral labels", "svd_k25"),
        ("svd-gap", "SVD recovers the lamp", "svd_k25"),
        ("native", "Native restoration", "native"),
    ):
        for key, rows, pair in eligible:
            focal = pair["focal_class"]
            annotated = set(pair["labels"])
            after, before = labels(rows[method]), labels(rows["masked"])
            disagreements = after - before - annotated
            if key[0] in used or focal not in after:
                continue
            if case_id == "collateral" and (focal != "lamp broken" or not disagreements):
                continue
            if case_id == "svd-gap" and (
                focal != "lamp broken"
                or disagreements
                or any(focal in labels(rows[m]) for m in ("jspace_omp_k25", "jspace_ols_k25"))
            ):
                continue
            if case_id == "native" and (focal != "scratch" or "dent" not in annotated):
                continue
            outputs = {}
            for condition in ("clean", "masked", *METHODS):
                row = rows[condition]
                if (row["focal_class"], set(row["true_labels"])) != (focal, annotated):
                    raise ValueError("Pilot pair assessment lineage differs")
                application = row["application"]
                outputs[condition] = {
                    "labels": row["generation"]["predicted_labels"],
                    "text": redact_sensitive(row["generation"]["generated_text"]),
                    "valid": True,
                    "energy": application.get("applied_retained_energy"),
                    "error": application.get("applied_relative_error"),
                }
            chosen[case_id] = {
                "id": case_id,
                "title": title,
                "target": focal,
                "annotation": sorted(annotated),
                "prompt": key[1],
                "method": method,
                "mask_fraction": pair["mask"]["target_mask_fraction"],
                "token_positions": len(pair["site"]["positions"]),
                "outputs": outputs,
            }
            used.add(key[0])
            break
    return [chosen[key] for key in ("native", "svd-gap", "collateral")]


def embedded_json(site: Path, relative: str, hashes: dict[str, str], element_id: str) -> Any:
    path = site / relative
    if sha256_file(path) != hashes[relative]:
        raise ValueError("Saved demo file differs from its published package manifest")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        match = re.search(
            rf'<script[^>]*\bid=["\']?{element_id}["\']?(?=[\s>])[^>]*>(.*?)</script>',
            stream.read(),
            re.S,
        )
    if match is None:
        raise ValueError("Saved demo record could not be located")
    return json.loads(match[1])


def validation_reference(site: Path) -> dict[str, Any]:
    hashes = read_json(site / "file-sha256.json")
    demo = embedded_json(site, "assets/followup/index.html.gz", hashes, "evidence")
    if demo["aggregate"]["model_revision"] != REVISION:
        raise ValueError("Saved visual controls must use the pinned 7B revision")
    fixed = read_json(READOUT_SOURCE / "fixed-validation-interpretation.json")["fixed_matrix"]
    for case in demo["regions"]:
        if case["focal_class"] != "lamp broken" or not case["mask_metadata"]["control_matched"]:
            continue
        identity = case["identity"]
        page = f"assets/research/images/{stable_hash(identity)[:24]}.html.gz"
        if not identity.startswith("validation:") or page not in hashes:
            continue
        prompt = "closed_v1"
        rows = {condition: case["cells"].get(f"{prompt}:{condition}") for condition in CONTROLS}
        if not all(
            row and row["status"] == "completed" and row["parse_success"] for row in rows.values()
        ):
            continue
        if (
            "lamp broken" not in rows["clean"]["predicted_labels"]
            or "lamp broken" in rows["target_gray"]["predicted_labels"]
        ):
            continue
        readouts = []
        for row in embedded_json(site, page, hashes, "data"):
            if (
                row.get("record_type") != "readouts"
                or row["base_image_id"] != identity
                or row["model_revision"] != REVISION
                or row["method"] not in ("jacobian", "ordinary")
                or any(
                    row[field] != fixed[field]
                    for field in ("prompt_id", "position", "protocol", "condition", "split")
                )
                or (row["method"] == "jacobian" and row["lens_hash"] != fixed["lens_hash"])
            ):
                continue
            name = row["class_name"]
            readouts.append(
                {
                    "layer": row["layer"],
                    "method": row["method"],
                    "concept": name,
                    "pieces": concepts()[name]["phrases"][0]["tokens"],
                    "score": row["score"],
                    "rank": row["rank"],
                }
            )
        if (
            sorted({row["layer"] for row in readouts}) != fixed["source_layers"]
            or len({(r["layer"], r["method"], r["concept"]) for r in readouts}) != len(readouts)
            or len(readouts) != len(fixed["source_layers"]) * len(concepts()) * 2
        ):
            continue
        return {
            "target": case["focal_class"],
            "annotation": case["annotation_labels"],
            "mask_fraction": case["mask_metadata"]["target_mask_fraction"],
            "control_prompt": prompt,
            "readout_prompt": fixed["prompt_id"],
            "position": fixed["position"],
            "readouts": readouts,
            "outputs": {
                condition: {"labels": row["predicted_labels"], "valid": True}
                for condition, row in rows.items()
            },
            "source_hashes": [hashes[page], demo["aggregate"]["configuration_sha256"]],
        }
    raise ValueError("No matching validation case has all visual controls and measured layers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-archive", required=True, type=Path)
    parser.add_argument("--unified-site", required=True, type=Path)
    args = parser.parse_args()
    bundle = {
        "version": 1,
        "revision": REVISION,
        "pilot_sha256": PILOT_SHA256,
        "cases": pilot_cases(args.pilot_archive),
        "reference": validation_reference(args.unified_site),
    }
    atomic_write_json(LOCAL_REPLAY, bundle)
    print(f"Exported {len(bundle['cases'])} verified pilot pairs and one validation reference.")


if __name__ == "__main__":
    main()
