from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from vlm_jspace.artifacts import sha256_file, stable_hash
from vlm_jspace.checkpoints import PINNED_QWEN_7B
from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES
from vlm_jspace.followup_demo import _saved_cells, build_html, embed_json, run


def test_inert_evidence_json_cannot_be_terminated_by_tokenizer_text() -> None:
    payload = {"decoded_tokens": ['</script><img src=x onerror="alert(1)">', "\u2028"]}
    rendered = build_html(payload)
    embedded = re.search(r'id="evidence">(.*?)</script>', rendered, flags=re.S)
    assert embedded is not None
    assert json.loads(embedded.group(1)) == payload
    assert rendered.count("</script>") == 2
    assert "innerHTML" not in rendered
    assert "<" not in embed_json(payload)


def test_private_demo_retains_missing_frozen_cases_and_exports_aggregate_only(
    tmp_path: Path,
) -> None:
    report = tmp_path / "report"
    report.mkdir()
    aggregate = {
        "test_split_used": False,
        "probes": {},
        "sparse": {},
        "regions": {},
        "restoration": {},
        "primary_contrasts": [],
        "disclosures": [],
        "sources": {},
    }
    (report / "aggregate.json").write_text(json.dumps(aggregate))
    protocol = {
        "cohorts": {
            "region": {"image_ids": ["validation:1", "validation:2"]},
            "restoration": {"image_ids": ["validation:1"]},
            "development": {"image_ids": ["train:1", "train:2"]},
        },
        "region_focal_classes": {"validation:1": "lamp broken", "validation:2": "dent"},
    }
    protocol["protocol_sha256"] = stable_hash(protocol)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    args = SimpleNamespace(
        report=report,
        protocol=protocol_path,
        regions=None,
        restoration=None,
        sparse=None,
        dataset_root=None,
        manifest=None,
        output=tmp_path / "demo",
    )
    run(args)
    rendered = (args.output / "index.html").read_text()
    embedded = re.search(r'id="evidence">(.*?)</script>', rendered, flags=re.S)
    assert embedded is not None
    payload = json.loads(embedded.group(1))
    assert [case["identity"] for case in payload["regions"]] == ["validation:1", "validation:2"]
    assert all(not case["cells"] for case in payload["regions"])
    assert json.loads((args.output / "assets/aggregate.json").read_text()) == aggregate
    assert not list((args.output / "assets").glob("*.jpg"))
    provenance = json.loads((args.output / "demo-provenance.json").read_text())
    assert provenance["live_inference"] is False
    assert provenance["export_policy"] == "aggregate metrics and figures only"
    with pytest.raises(ValueError, match="new private"):
        run(args)


def test_saved_cases_require_pinned_revision_and_strip_generated_text(tmp_path: Path) -> None:
    row = {
        "base_image_id": "validation:1",
        "prompt_id": "closed_v1",
        "condition": "clean",
        "split": "validation",
        "cache": False,
        "model_revision": PINNED_QWEN_7B.model_revision,
        "status": "completed",
        "generated_text": "private untrusted text",
    }
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps(row) + "\n")
    saved = _saved_cells(tmp_path, {"validation:1"})
    assert "generated_text" not in saved["validation:1"]["closed_v1:clean"]
    row["model_revision"] = "another_model"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="pinned7B"):
        _saved_cells(tmp_path, {"validation:1"})


def test_same_model_different_run_manifest_cannot_mix_cases_with_aggregate(tmp_path: Path) -> None:
    report, sparse = tmp_path / "report", tmp_path / "sparse"
    report.mkdir()
    sparse.mkdir()
    manifest = {
        "model_revision": PINNED_QWEN_7B.model_revision,
        "status": "completed",
        "run_id": "A",
    }
    manifest_path = sparse / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    aggregate = {
        "test_split_used": False,
        "sources": {"sparse": {"manifest_sha256": sha256_file(manifest_path)}},
    }
    (report / "aggregate.json").write_text(json.dumps(aggregate))
    manifest["run_id"] = "B"
    manifest_path.write_text(json.dumps(manifest))
    args = SimpleNamespace(
        report=report,
        sparse=sparse,
        regions=None,
        restoration=None,
        dataset_root=None,
        manifest=None,
        protocol=tmp_path / "unused.json",
        output=tmp_path / "demo",
    )
    with pytest.raises(ValueError, match="aggregate source manifest"):
        run(args)


@pytest.mark.parametrize("stage", ["regions", "restoration"])
def test_intact_protocol_with_same_ids_cannot_relabel_saved_causal_cases(
    tmp_path: Path, stage: str
) -> None:
    report, source = tmp_path / "report", tmp_path / stage
    report.mkdir()
    source.mkdir()
    protocol = {
        "cohorts": {
            "region": {"image_ids": ["validation:1"]},
            "restoration": {"image_ids": ["validation:1"]},
            "development": {"image_ids": ["train:1"]},
        },
        "region_focal_classes": {"validation:1": "lamp broken"},
    }
    protocol["protocol_sha256"] = stable_hash(protocol)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    manifest_path = source / "manifest.json"
    manifest_path.write_text(
        json.dumps({"status": "running", "protocol_sha256": protocol["protocol_sha256"]})
    )
    (report / "aggregate.json").write_text(
        json.dumps(
            {
                "test_split_used": False,
                "sources": {stage: {"manifest_sha256": sha256_file(manifest_path)}},
            }
        )
    )
    args = SimpleNamespace(
        report=report,
        protocol=protocol_path,
        regions=source if stage == "regions" else None,
        restoration=source if stage == "restoration" else None,
        sparse=None,
        dataset_root=None,
        manifest=None,
        output=tmp_path / "valid-demo",
    )
    run(args)
    original_ids = protocol["cohorts"]
    protocol.pop("protocol_sha256")
    protocol["region_focal_classes"] = {"validation:1": "dent"}
    protocol["protocol_sha256"] = stable_hash(protocol)
    assert protocol["cohorts"] == original_ids
    protocol_path.write_text(json.dumps(protocol))
    args.output = tmp_path / "mismatched-demo"
    with pytest.raises(ValueError, match="supplied frozen protocol"):
        run(args)


def test_private_mask_photos_reject_changed_annotations_with_unchanged_pixels(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "CarDD"
    annotation_root = dataset / "CarDD_COCO/annotations"
    annotation_root.mkdir(parents=True)
    records = []
    for split, suffix in (("train", "train2017"), ("validation", "val2017")):
        image_path = dataset / "CarDD_COCO" / suffix / "one.png"
        image_path.parent.mkdir()
        Image.new("RGB", (10, 10), "blue").save(image_path)
        document = {
            "categories": [
                {"id": index, "name": name}
                for index, name in enumerate(EXPECTED_DAMAGE_CLASSES, start=1)
            ],
            "images": [{"id": 1, "file_name": "one.png", "width": 10, "height": 10}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 5,
                    "bbox": [1, 1, 2, 2],
                    "area": 4,
                    "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3]],
                    "iscrowd": 0,
                }
            ],
        }
        annotation_path = annotation_root / f"instances_{suffix}.json"
        annotation_path.write_text(json.dumps(document))
        records.append(
            {
                "identity": f"{split}:1",
                "split": split,
                "labels": ["lamp broken"],
                "relative_path": image_path.relative_to(dataset).as_posix(),
                "original_size": [10, 10],
                "eligible": True,
                "source_content_sha256": sha256_file(image_path),
                "source_annotation_sha256": sha256_file(annotation_path),
            }
        )
    manifest = {"test_policy": "frozen", "images": records}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    protocol = {
        "cohorts": {
            "region": {
                "image_ids": ["validation:1"],
                "source_manifest_sha256": stable_hash(manifest),
            },
            "restoration": {"image_ids": []},
            "development": {"image_ids": ["train:1"]},
        },
        "region_focal_classes": {"validation:1": "lamp broken"},
    }
    protocol["protocol_sha256"] = stable_hash(protocol)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    report = tmp_path / "report"
    report.mkdir()
    (report / "aggregate.json").write_text(json.dumps({"test_split_used": False}))
    args = SimpleNamespace(
        report=report,
        protocol=protocol_path,
        regions=None,
        restoration=None,
        sparse=None,
        dataset_root=dataset,
        manifest=manifest_path,
        output=tmp_path / "valid-demo",
    )
    run(args)
    assert (args.output / "assets/regions-0000-target_gray.jpg").exists()
    annotation_path = annotation_root / "instances_val2017.json"
    document = json.loads(annotation_path.read_text())
    document["annotations"][0].update(bbox=[4, 4, 2, 2], segmentation=[[4, 4, 6, 4, 6, 6, 4, 6]])
    annotation_path.write_text(json.dumps(document))
    assert sha256_file(dataset / records[1]["relative_path"]) == records[1]["source_content_sha256"]
    args.output = tmp_path / "tampered-demo"
    with pytest.raises(ValueError, match="frozen manifest differs from fresh CarDD annotations"):
        run(args)
    assert not list((args.output / "assets").glob("*.jpg"))
