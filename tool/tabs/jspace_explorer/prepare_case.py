"""Prepare the verified photo, baseline answer and lamp readings for the local capstone."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from vlm_jspace.artifacts import atomic_write_json, stable_hash

from .evidence import A12_SOURCE, READOUT_SOURCE, REVISION, ROOT, read_json

BASELINE = "baseline-20261001T214015Z-e8b2a672"
READOUTS = "readouts-20261001T232453Z-d0af39c7"
IMAGE_ID = "train:63"
PROBE_BASELINE = "baseline-20261001T212817Z-b3557c0e"
PROBE_IMAGE_ID = "validation:3196"
VERIFIED_SCORES_SHA256 = "45eeb8ff5bc5b6686966419b8b312f920a671cd666ba227a5e157c81fac911e4"
PROMPT = "closed_v1"
LOCAL_PHOTO = ROOT / "runs/jspace-studio/presentation-photo.json"


def case_rows(path: Path, image_id: str = IMAGE_ID) -> Iterator[dict[str, Any]]:
    # The readout archive holds millions of JSON rows. Only parse this photo's candidates.
    needle = json.dumps(image_id).encode()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line in stream:
            if needle in line:
                row = json.loads(line)
                if row["base_image_id"] == image_id and row["image_id"] == image_id:
                    yield row


def load_photo(
    coco: Path, image_id: str, folder: str
) -> tuple[dict[str, Any], bytes, str, list[dict[str, Any]]]:
    annotations = read_json(coco / f"annotations/instances_{folder}.json")
    image_number = int(image_id.split(":")[1])
    images = [image for image in annotations["images"] if image["id"] == image_number]
    if len(images) != 1:
        raise ValueError("Expected one matching COCO photo")
    image = images[0]
    jpeg = (coco / folder / image["file_name"]).read_bytes()
    digest = hashlib.sha256(jpeg).hexdigest()
    categories = {category["id"]: category["name"] for category in annotations["categories"]}
    dimensions = [image["width"], image["height"]] * 2
    boxes = [
        {
            "label": categories[annotation["category_id"]],
            "bounds": [
                100 * value / size
                for value, size in zip(annotation["bbox"], dimensions, strict=True)
            ],
        }
        for annotation in annotations["annotations"]
        if annotation["image_id"] == image_number
    ]

    return image, jpeg, digest, boxes


def original_prediction(
    artifacts: Path, baseline_run: str, image_id: str, digest: str, boxes: list[dict[str, Any]]
) -> dict[str, Any]:
    predictions = [
        row
        for row in case_rows(artifacts / baseline_run / "predictions.jsonl", image_id)
        if row["prompt_id"] == PROMPT and row["condition"] == "original"
    ]
    if len(predictions) != 1:
        raise ValueError("Expected one original baseline answer for the presentation prompt")
    record = predictions[0]
    if (
        record["run_id"] != baseline_run
        or record["split"] != image_id.split(":")[0]
        or record["model_revision"] != REVISION
        or record["processor_revision"] != REVISION
        or record["image_sha256"] != digest
        or not record["parse_success"]
        or json.loads(record["generated_text"]) != {"labels": record["predicted_labels"]}
        or set(record["reference_labels"]) != {box["label"] for box in boxes}
    ):
        raise ValueError("The baseline answer does not match the photograph and annotations")

    return record


def prepare_probe_case(coco: Path, artifacts: Path, a12_dir: Path) -> dict[str, Any]:
    """Join the second photo to its frozen scoring role and direct-add decision."""
    public = read_json(A12_SOURCE / "probe-direct-add.json")
    plan = a12_dir / "plan-resumable"
    protocol = read_json(plan / "protocol.json")
    inventory = read_json(plan / "scoring.json")
    lock = read_json(a12_dir / "lock-historical/lock.json")
    capture = read_json(a12_dir / "historical-import/scoring/manifest.json")
    lock_body = {key: value for key, value in lock.items() if key != "lock_sha256"}
    annotation_bytes = (coco / "annotations/instances_val2017.json").read_bytes()
    cutoff = lock["threshold"]
    if (
        stable_hash(protocol) != public["protocol_sha256"]
        or hashlib.sha256(annotation_bytes).hexdigest()
        != protocol["annotation_sha256"]["validation"]
        or stable_hash(inventory) != protocol["roles"]["scoring"]["inventory_sha256"]
        or stable_hash(capture) != public["scoring_capture_sha256"]
        or capture["source_run"] != PROBE_BASELINE
        or capture["status"] != "completed"
        or capture["protocol_sha256"] != public["protocol_sha256"]
        or stable_hash(lock_body) != public["probe_lock_sha256"]
        or lock["lock_sha256"] != public["probe_lock_sha256"]
        or lock["protocol_sha256"] != public["protocol_sha256"]
        or lock["qualified"] is not True
        or public["gate"]["threshold"] != cutoff
    ):
        raise ValueError("Scoring inventory, original capture or probe lock differs from the study")

    score_bytes = (a12_dir / "probe-private-per-image-verified.jsonl").read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != VERIFIED_SCORES_SHA256:
        raise ValueError("Private scoring rows differ from the verified replay")
    scored = [
        row for line in score_bytes.splitlines() if (row := json.loads(line))["role"] == "scoring"
    ]
    members = {entry["identity"]: entry for entry in inventory}
    scores = {row["identity"]: row for row in scored}
    if (
        len(scored) != len(inventory)
        or len(scored) != len(scores)
        or len(scored) != public["n_photos"]
        or scores.keys() != members.keys()
        or PROBE_IMAGE_ID not in scores
    ):
        raise ValueError("Private scores do not cover the original scoring cohort")
    fired = set()
    for identity, row in scores.items():
        should_fire = "lamp broken" not in row["baseline"] and row["score"] >= cutoff
        if not math.isfinite(row["score"]) or row["fired"] is not should_fire:
            raise ValueError("A saved gate decision disagrees with the locked cutoff")
        if should_fire:
            fired.add(identity)
    recoveries = sum("lamp broken" in members[identity]["labels"] for identity in fired)
    if (
        len(fired) != public["gate"]["fired"]
        or recoveries != public["gate"]["annotated_recoveries"]
        or len(fired) - recoveries != public["gate"]["annotation_negative_additions"]
    ):
        raise ValueError("Scoring replay disagrees with the published additions")

    image, jpeg, digest, boxes = load_photo(coco, PROBE_IMAGE_ID, "val2017")
    baseline = read_json(artifacts / PROBE_BASELINE / "manifest.json")
    record = original_prediction(artifacts, PROBE_BASELINE, PROBE_IMAGE_ID, digest, boxes)
    member, row = members[PROBE_IMAGE_ID], scores[PROBE_IMAGE_ID]
    lamps = [box["bounds"] for box in boxes if box["label"] == "lamp broken"]
    if (
        baseline["run_id"] != PROBE_BASELINE
        or baseline["status"] != "completed"
        or baseline["config"]["prompts"][PROMPT] != protocol["capture"]["prompts"][PROMPT]
        or member["source_content_sha256"] != digest
        or member["relative_path"] != f"CarDD_COCO/val2017/{image['file_name']}"
        or member["original_size"] != [image["width"], image["height"]]
        or member["split"] != "validation"
        or set(member["labels"]) != set(record["reference_labels"])
        or row["baseline"] != record["predicted_labels"]
        or len(lamps) != 1
        or PROBE_IMAGE_ID not in fired
    ):
        raise ValueError("The scoring photograph, annotations and saved answer must match")
    return {
        "image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
        "imageId": PROBE_IMAGE_ID,
        "imageSha256": digest,
        "revision": REVISION,
        "promptId": PROMPT,
        "condition": "original",
        "referenceLabels": record["reference_labels"],
        "outputLabels": record["predicted_labels"],
        "editedLabels": [*record["predicted_labels"], "lamp broken"],
        "lampBounds": lamps[0],
        "score": row["score"],
        "cutoff": cutoff,
        "gateFired": row["fired"],
        "provenance": {
            "baselineRun": PROBE_BASELINE,
            "role": "scoring",
            "lockSha256": lock["lock_sha256"],
            "scoringCaptureSha256": public["scoring_capture_sha256"],
        },
    }


def prepare_case(
    coco: Path, artifacts: Path, output: Path = LOCAL_PHOTO, *, a12_dir: Path | None = None
) -> None:
    image, jpeg, digest, boxes = load_photo(coco, IMAGE_ID, "train2017")
    baseline = read_json(artifacts / BASELINE / "manifest.json")
    readouts = read_json(artifacts / READOUTS / "manifest.json")
    fixed = read_json(READOUT_SOURCE / "fixed-validation-interpretation.json")["fixed_matrix"]
    if (
        baseline["run_id"] != BASELINE
        or baseline["status"] != "completed"
        or readouts["run_id"] != READOUTS
        or readouts["status"] != "completed"
        or BASELINE not in readouts["parent_run_ids"]
        or readouts["config"]["model_revision"] != REVISION
        or fixed["lens_hash"] not in readouts["config"]["lens_hashes"]
    ):
        raise ValueError("Baseline and readout manifests do not match the pinned studies")
    record = original_prediction(artifacts, BASELINE, IMAGE_ID, digest, boxes)
    ranks = []
    for row in case_rows(artifacts / READOUTS / "readouts.jsonl.gz"):
        if (
            row["condition"],
            row["protocol"],
            row["prompt_id"],
            row["class_name"],
            row["method"],
            row["position"],
        ) != ("original", "closed_set", PROMPT, "lamp broken", "jacobian", "pre_generation"):
            continue
        if (
            row["run_id"] != READOUTS
            or row["source_run_id"] != BASELINE
            or row["source_stage"] != "baseline"
            or row["split"] != "train"
            or row["behavior_prompt_id"] != PROMPT
            or row["model_revision"] != REVISION
            or row["lens_hash"] != fixed["lens_hash"]
            or row["lens_prompts"] != fixed["lens_prompts"]
            or row["reference_labels"] != record["reference_labels"]
            or row["predicted_labels"] != record["predicted_labels"]
            or type(row["rank"]) is not int
            or row["rank"] < 1
        ):
            raise ValueError("Mismatched source or invalid rank in case readout")
        ranks.append({"layer": row["layer"], "rank": row["rank"]})
    ranks.sort(key=lambda entry: entry["layer"])
    if [entry["layer"] for entry in ranks] != fixed["source_layers"]:
        raise ValueError("Expected exactly one reading at each measured layer")

    image_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    if output.exists():
        photo = read_json(output)
        if photo.get("image") != image_url:
            raise ValueError("Existing presentation photo differs from the measured JPEG")
    else:
        (lamp,) = [box for box in boxes if box["label"] == "lamp broken"]
        photo = {
            "image": image_url,
            "source": f"CarDD TRAIN photo {image['id']:06}",
            "bounds": lamp["bounds"],
        }
    photo["caseRecord"] = {
        "imageId": IMAGE_ID,
        "imageSha256": digest,
        "revision": REVISION,
        "promptId": PROMPT,
        "condition": "original",
        "promptText": baseline["config"]["prompts"][PROMPT],
        "outputLabels": record["predicted_labels"],
        "referenceLabels": record["reference_labels"],
        "annotationBoxes": boxes,
        "layerRanks": ranks,
        "provenance": {
            "baselineRun": BASELINE,
            "readoutRun": READOUTS,
            "protocol": "closed_set",
            "position": "pre_generation",
            "method": "jacobian",
            "lensSha256": fixed["lens_hash"],
        },
    }
    if a12_dir is not None:
        photo["probeCase"] = prepare_probe_case(coco, artifacts, a12_dir)
    atomic_write_json(output, photo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cardd-coco", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--a12-dir", type=Path, help="Private A12 archive for the scoring example")
    args = parser.parse_args()
    prepare_case(args.cardd_coco, args.artifacts, a12_dir=args.a12_dir)
