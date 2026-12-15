"""The case export must never pair one photograph with another run's evidence."""

import base64
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from tool.tabs.jspace_explorer import portable_case as portable
from tool.tabs.jspace_explorer import prepare_case as case


@pytest.fixture
def case_inputs(tmp_path):
    jpeg = b"synthetic photo bytes"
    fixed = case.read_json(case.READOUT_SOURCE / "fixed-validation-interpretation.json")[
        "fixed_matrix"
    ]

    def write(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    image = tmp_path / "train2017/fixture.jpg"
    image.parent.mkdir()
    image.write_bytes(jpeg)
    write(
        tmp_path / "annotations/instances_train2017.json",
        {
            "images": [{"id": 63, "file_name": image.name, "width": 400, "height": 200}],
            "annotations": [{"image_id": 63, "category_id": 1, "bbox": [100, 20, 80, 40]}],
            "categories": [{"id": 1, "name": "lamp broken"}],
        },
    )
    write(
        tmp_path / case.BASELINE / "manifest.json",
        {
            "run_id": case.BASELINE,
            "status": "completed",
            "config": {"prompts": {case.PROMPT: "Look."}},
        },
    )
    write(
        tmp_path / case.READOUTS / "manifest.json",
        {
            "run_id": case.READOUTS,
            "status": "completed",
            "parent_run_ids": [case.BASELINE],
            "config": {"model_revision": case.REVISION, "lens_hashes": [fixed["lens_hash"]]},
        },
    )
    prediction = {
        "run_id": case.BASELINE,
        "model_revision": case.REVISION,
        "processor_revision": case.REVISION,
        "image_id": case.IMAGE_ID,
        "base_image_id": case.IMAGE_ID,
        "image_sha256": hashlib.sha256(jpeg).hexdigest(),
        "split": "train",
        "condition": "original",
        "prompt_id": case.PROMPT,
        "parse_success": True,
        "predicted_labels": ["dent"],
        "generated_text": '{"labels":["dent"]}',
        "reference_labels": ["lamp broken"],
    }
    write(tmp_path / case.BASELINE / "predictions.jsonl", prediction)
    rows = [
        {
            **prediction,
            "method": "jacobian",
            "position": "pre_generation",
            "protocol": "closed_set",
            "class_name": "lamp broken",
            "run_id": case.READOUTS,
            "source_run_id": case.BASELINE,
            "source_stage": "baseline",
            "behavior_prompt_id": case.PROMPT,
            "lens_hash": fixed["lens_hash"],
            "lens_prompts": fixed["lens_prompts"],
            "layer": layer,
            "rank": layer + 1,
        }
        for layer in fixed["source_layers"]
    ]
    with gzip.open(tmp_path / case.READOUTS / "readouts.jsonl.gz", "wt") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in reversed(rows))
    return tmp_path


def test_prepare_and_upgrade_local_case(case_inputs):
    output = case_inputs / "photo.json"
    case.prepare_case(case_inputs, case_inputs, output)
    photo = case.read_json(output)
    record = photo["caseRecord"]
    assert record["outputLabels"] == ["dent"]
    assert record["referenceLabels"] == ["lamp broken"]
    assert record["annotationBoxes"] == [{"label": "lamp broken", "bounds": [25, 10, 20, 20]}]
    assert record["layerRanks"][0] == {"layer": 0, "rank": 1}
    assert record["layerRanks"][-1] == {"layer": 26, "rank": 27}
    assert record["promptText"] == "Look."
    old = {"image": photo["image"], "bounds": [25, 10, 20, 20], "source": "Supplied slide"}
    output.write_text(json.dumps(old))
    case.prepare_case(case_inputs, case_inputs, output)
    assert case.read_json(output) == {**old, "caseRecord": record}


@pytest.mark.parametrize("problem", ["image", "layer", "lens", "source", "prediction"])
def test_invalid_case_preserves_previous_manifest(case_inputs: Path, problem):
    output = case_inputs / "photo.json"
    image = base64.b64encode(b"other" if problem == "image" else b"synthetic photo bytes").decode()
    original = json.dumps({"image": "data:image/jpeg;base64," + image, "source": "Existing"})
    output.write_text(original)
    path = case_inputs / case.READOUTS / "readouts.jsonl.gz"
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    if problem == "layer":
        rows = rows[:-1]
    elif problem == "lens":
        rows[0]["lens_hash"] = "wrong"
    elif problem == "source":
        rows[0]["source_run_id"] = "wrong"
    elif problem == "prediction":
        rows[0]["predicted_labels"] = []
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    with pytest.raises(ValueError):
        case.prepare_case(case_inputs, case_inputs, output)
    assert output.read_text() == original


@pytest.fixture
def probe_inputs(case_inputs, monkeypatch):
    root = case_inputs
    archive = root / "a12"
    public = root / "published"

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    image_file = root / "val2017/003196.jpg"
    image_file.parent.mkdir()
    image_file.write_bytes(b"second photo fixture")
    digest = hashlib.sha256(image_file.read_bytes()).hexdigest()
    annotations = root / "annotations/instances_val2017.json"
    write(
        annotations,
        {
            "images": [{"id": 3196, "file_name": image_file.name, "width": 100, "height": 50}],
            "categories": [{"id": 1, "name": "lamp broken"}, {"id": 2, "name": "dent"}],
            "annotations": [
                {"image_id": 3196, "category_id": 1, "bbox": [5, 10, 50, 15]},
                {"image_id": 3196, "category_id": 2, "bbox": [10, 5, 30, 10]},
            ],
        },
    )
    prediction = {
        **case.read_json(root / case.BASELINE / "predictions.jsonl"),
        "run_id": case.PROBE_BASELINE,
        "image_id": case.PROBE_IMAGE_ID,
        "base_image_id": case.PROBE_IMAGE_ID,
        "split": "validation",
        "image_sha256": digest,
        "reference_labels": ["dent", "lamp broken"],
    }
    write(root / case.PROBE_BASELINE / "predictions.jsonl", prediction)
    write(
        root / case.PROBE_BASELINE / "manifest.json",
        {
            "run_id": case.PROBE_BASELINE,
            "status": "completed",
            "config": {"prompts": {case.PROMPT: "Look."}},
        },
    )
    members = [
        {
            "identity": case.PROBE_IMAGE_ID,
            "source_content_sha256": digest,
            "relative_path": "CarDD_COCO/val2017/003196.jpg",
            "original_size": [100, 50],
            "labels": prediction["reference_labels"],
            "split": "validation",
        }
    ]
    write(archive / "plan-resumable/scoring.json", members)
    protocol = {
        "annotation_sha256": {"validation": hashlib.sha256(annotations.read_bytes()).hexdigest()},
        "roles": {"scoring": {"inventory_sha256": case.stable_hash(members)}},
        "capture": {"prompts": {case.PROMPT: "Look."}},
    }
    write(archive / "plan-resumable/protocol.json", protocol)
    protocol_hash = case.stable_hash(protocol)
    lock = {"threshold": 1.0, "qualified": True, "protocol_sha256": protocol_hash}
    lock["lock_sha256"] = case.stable_hash(lock)
    write(archive / "lock-historical/lock.json", lock)
    capture = {
        "source_run": case.PROBE_BASELINE,
        "status": "completed",
        "protocol_sha256": protocol_hash,
    }
    write(archive / "historical-import/scoring/manifest.json", capture)
    write(
        public / "probe-direct-add.json",
        {
            "gate": {
                "threshold": 1.0,
                "fired": 1,
                "annotated_recoveries": 1,
                "annotation_negative_additions": 0,
            },
            "n_photos": 1,
            "scoring_capture_sha256": case.stable_hash(capture),
            "protocol_sha256": protocol_hash,
            "probe_lock_sha256": lock["lock_sha256"],
        },
    )
    score_file = archive / "probe-private-per-image-verified.jsonl"

    def save_scores(rows):
        score_file.write_text("\n".join(map(json.dumps, rows)))
        monkeypatch.setattr(
            case, "VERIFIED_SCORES_SHA256", hashlib.sha256(score_file.read_bytes()).hexdigest()
        )

    row = {
        "identity": case.PROBE_IMAGE_ID,
        "role": "scoring",
        "score": 1.0,
        "fired": True,
        "baseline": ["dent"],
    }
    save_scores([{**row, "role": "calibration", "score": -2, "fired": False}, row])
    monkeypatch.setattr(case, "A12_SOURCE", public)
    return archive, row, save_scores


def test_export_keeps_original_and_attaches_held_out_case(case_inputs, probe_inputs):
    archive, _, _ = probe_inputs
    output = case_inputs / "photo.json"
    case.prepare_case(case_inputs, case_inputs, output)
    original = case.read_json(output)
    case.prepare_case(case_inputs, case_inputs, output, a12_dir=archive)
    both = case.read_json(output)
    probe = both.pop("probeCase")
    assert both == original
    assert probe["imageId"] == case.PROBE_IMAGE_ID != both["caseRecord"]["imageId"]
    assert base64.b64decode(probe["image"].split(",")[1]) == b"second photo fixture"
    assert probe["lampBounds"] == [5, 20, 50, 30]
    assert probe["outputLabels"] == ["dent"]
    assert probe["editedLabels"] == probe["referenceLabels"] == ["dent", "lamp broken"]
    assert probe["score"] == probe["cutoff"] == 1.0
    assert probe["gateFired"] is True
    case.prepare_case(case_inputs, case_inputs, output)
    assert case.read_json(output)["probeCase"] == probe


def test_presenter_file_pairs_readings_with_local_photos_only(
    case_inputs, probe_inputs, monkeypatch
):
    archive, _, _ = probe_inputs
    output = case_inputs / "photo.json"
    case.prepare_case(case_inputs, case_inputs, output, a12_dir=archive)
    original = case.read_json(output)
    monkeypatch.setattr(portable, "PAIR_SHA256", portable.pair_digest(original))
    readings = portable.private_readings(original)
    for record in readings.values():
        assert record.keys().isdisjoint(
            {
                "image",
                "imageId",
                "imageSha256",
                "bounds",
                "lampBounds",
                "referenceLabels",
                "annotationBoxes",
                "editedLabels",
            }
        )
    path = case_inputs / portable.READINGS_FILE
    path.write_text(json.dumps(readings))
    assert portable.restore_cases(case_inputs, path) == original

    readings["probeCase"]["score"] += 1
    path.write_text(json.dumps(readings))
    with pytest.raises(ValueError, match="differ"):
        portable.restore_cases(case_inputs, path)
    path.write_text(json.dumps(portable.private_readings(original)))
    (case_inputs / "train2017/fixture.jpg").write_bytes(b"different photo")
    with pytest.raises(ValueError, match="differ"):
        portable.restore_cases(case_inputs, path)


@pytest.mark.parametrize(
    "problem", ["photo", "box", "role", "duplicate", "lock", "baseline", "gate", "counts"]
)
def test_bad_probe_inputs_preserve_existing_export(case_inputs, probe_inputs, problem):
    archive, row, save_scores = probe_inputs
    output = case_inputs / "photo.json"
    case.prepare_case(case_inputs, case_inputs, output)
    original = output.read_bytes()
    if problem == "photo":
        (case_inputs / "val2017/003196.jpg").write_bytes(b"unrelated image")
    elif problem == "box":
        path = case_inputs / "annotations/instances_val2017.json"
        data = case.read_json(path)
        data["annotations"][0]["bbox"][0] += 5
        path.write_text(json.dumps(data))
    elif problem == "role":
        save_scores([{**row, "role": "calibration"}])
    elif problem == "duplicate":
        save_scores([row, row])
    elif problem == "lock":
        path = archive / "lock-historical/lock.json"
        path.write_text(json.dumps({**case.read_json(path), "threshold": 1.5}))
    elif problem == "baseline":
        save_scores([{**row, "baseline": ["scratch"]}])
    elif problem == "gate":
        save_scores([{**row, "fired": False}])
    elif problem == "counts":
        path = case.A12_SOURCE / "probe-direct-add.json"
        result = case.read_json(path)
        result["gate"]["annotated_recoveries"] = 0
        path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        case.prepare_case(case_inputs, case_inputs, output, a12_dir=archive)
    assert output.read_bytes() == original
