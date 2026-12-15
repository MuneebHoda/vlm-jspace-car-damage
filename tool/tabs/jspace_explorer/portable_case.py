"""Rebuild the two capstone cases privately on another authorized CarDD computer."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from vlm_jspace.artifacts import atomic_write_json, stable_hash

from .evidence import ROOT, read_json
from .prepare_case import IMAGE_ID, LOCAL_PHOTO, PROBE_IMAGE_ID, load_photo

READINGS_FILE = "jspace-talk.local.json"
# Canonical digest of the complete archive-verified pair, including both JPEGs,
# annotations, output labels, layer readings, scoring decision and provenance.
PAIR_SHA256 = "31a12b57ea1f2095c4fa95d834ff25db26871d8b37b1e25cdf4a7fc6ecc6c938"


def pair_digest(pair: dict[str, Any]) -> str:
    # Older slides rounded this display-only box. The exact coordinates in
    # caseRecord.annotationBoxes are always checked and supply the restored box.
    return stable_hash({k: v for k, v in pair.items() if k != "bounds"})


def private_readings(pair: dict[str, Any]) -> dict[str, Any]:
    """Allow only model results and provenance in the presenter's local file."""
    if pair_digest(pair) != PAIR_SHA256:
        raise ValueError("Expected the two verified capstone cases")
    common = ("revision", "promptId", "condition", "outputLabels", "provenance")
    return {
        "caseRecord": {k: pair["caseRecord"][k] for k in (*common, "promptText", "layerRanks")},
        "probeCase": {k: pair["probeCase"][k] for k in (*common, "score", "cutoff", "gateFired")},
    }


def restore_cases(coco: Path, readings: Path) -> dict[str, Any]:
    pair = read_json(readings)
    for key, identity, folder in (
        ("caseRecord", IMAGE_ID, "train2017"),
        ("probeCase", PROBE_IMAGE_ID, "val2017"),
    ):
        image, jpeg, digest, boxes = load_photo(coco, identity, folder)
        record = pair[key]
        record["imageId"] = identity
        record["imageSha256"] = digest
        record["referenceLabels"] = list(dict.fromkeys(box["label"] for box in boxes))
        (lamp,) = [box["bounds"] for box in boxes if box["label"] == "lamp broken"]
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        if key == "caseRecord":
            pair.update(image=url, bounds=lamp, source=f"CarDD TRAIN photo {image['id']:06}")
            record["annotationBoxes"] = boxes
        else:
            record["referenceLabels"].sort()
            record.update(image=url, lampBounds=lamp)
            record["editedLabels"] = [*record["outputLabels"], "lamp broken"]
    if pair_digest(pair) != PAIR_SHA256:
        raise ValueError("The photos, annotations or readings differ from the verified cases")
    return pair


if __name__ == "__main__":
    atomic_write_json(ROOT / READINGS_FILE, private_readings(read_json(LOCAL_PHOTO)))
