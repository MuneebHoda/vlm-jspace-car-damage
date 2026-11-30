"""Synthetic-only A12 protocol, capture and matched-policy checks."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from vlm_jspace import a12, experiments
from vlm_jspace import a12_capture as capture
from vlm_jspace.a12_metrics import LAMP, calibrate, direct_add, label_matrix, paired_report
from vlm_jspace.artifacts import sha256_file, stable_hash
from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES
from vlm_jspace.data.cohort import create_cohort
from vlm_jspace.models import qwen_vl


@pytest.fixture
def development(tmp_path, monkeypatch):
    """Make small populations in the same audited-manifest shape as the private input."""
    monkeypatch.setattr(capture, "TRAIN_PHOTOS", 36)
    monkeypatch.setattr(capture, "VALIDATION_PHOTOS", 160)
    monkeypatch.setattr(capture, "WIDTH", 6)
    root = tmp_path / "dataset"
    rows = []
    subsets = {"engineering_smoke": [], "concept_discovery": [], "validation_tuning": []}
    for subset, split, start, size in (
        ("engineering_smoke", "train", 36, 6),
        ("concept_discovery", "train", 0, 36),
        ("validation_tuning", "validation", 0, 160),
    ):
        for index in range(start, start + size):
            identity = f"{split}:{index}"
            # Lamp is common enough to qualify a 20-fire threshold in the synthetic cal set.
            lamp = index % 3 != 0 if split == "train" else index % 2 == 0
            bits = (index % 15 + 1) | (16 if lamp else 0) | (32 if index % 2 else 0)
            relative = Path("CarDD_COCO") / capture.SPLIT_DIRS[split] / f"{index}.png"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.new("RGB", (2, 2), (bits, index, int(split == "train"))) as image:
                image.save(path)
            rows.append(
                {
                    "identity": identity,
                    "split": split,
                    "relative_path": relative.as_posix(),
                    "eligible": True,
                    "original_group_id": identity,
                    "source_content_sha256": sha256_file(path),
                    "source_annotation_sha256": capture.ANNOTATIONS[split],
                    "original_size": [2, 2],
                    "labels": [c for i, c in enumerate(EXPECTED_DAMAGE_CLASSES) if bits & (1 << i)],
                }
            )
            subsets[subset].append(identity)
    manifest = {"images": rows, "subsets": subsets}
    monkeypatch.setattr(
        capture,
        "HISTORICAL_IDS",
        {
            split: stable_hash(create_cohort(manifest, n, split)["image_ids"])
            for split, n in (("train", 36), ("validation", 160))
        },
    )
    return manifest, root


def test_frozen_split_groups_duplicates_and_preserves_steering_subset(development, tmp_path):
    manifest, _ = development
    first, second = [row for row in manifest["images"] if row["split"] == "validation"][:2]
    second["source_content_sha256"] = first["source_content_sha256"]
    train = next(row for row in manifest["images"] if row["identity"] == "train:0")
    # One smoke candidate is a duplicate of TRAIN. The other candidates still suffice.
    manifest["images"][0]["original_group_id"] = train["original_group_id"]
    plan = tmp_path / "plan"
    summary = capture.split_plan(manifest, plan)
    protocol = capture.load_plan(plan)
    partitions = {role: capture.load_role(plan, protocol, role) for role in capture.ROLE_PROMPTS}
    members = [{row["photo_group"] for row in rows} for rows in partitions.values()]
    assert sum(map(len, members)) == len(set.union(*members))
    validation = partitions["calibration"] + partitions["scoring"]
    grouped = [
        row for row in validation if row["identity"] in {first["identity"], second["identity"]}
    ]
    assert len({row["photo_group"] for row in grouped}) == 1
    assert all(abs(len(partitions[role]) - 80) <= 1 for role in ("calibration", "scoring"))
    assert summary["roles"]["engineering"]["photos"] == 4
    steering = [row for row in partitions["scoring"] if row["pilot"]]
    assert len({row["photo_group"] for row in steering}) == 64
    assert summary["steering_subset"]["lamp_stratified"]
    assert sum(LAMP in row["labels"] for row in steering) == 32

    reversed_input = deepcopy(manifest)
    reversed_input["images"].reverse()
    for row in reversed_input["images"]:
        row["generated_text"], row["probe_score"] = "unrelated output", 0.5
    second_plan = tmp_path / "other"
    capture.split_plan(reversed_input, second_plan)
    for role in partitions:
        assert (
            capture.load_role(second_plan, capture.load_plan(second_plan), role) == partitions[role]
        )


@pytest.mark.parametrize("kind", ["same_original", "same_bytes", "transitive", "test"])
def test_split_refuses_leakage(development, tmp_path, kind):
    manifest, _ = development
    train = next(row for row in manifest["images"] if row["identity"] == "train:0")
    validation = next(row for row in manifest["images"] if row["identity"] == "validation:0")
    if kind == "same_original":
        validation["original_group_id"] = train["original_group_id"]
    elif kind == "same_bytes":
        validation["source_content_sha256"] = train["source_content_sha256"]
    elif kind == "transitive":
        smoke = manifest["images"][0]
        smoke["source_content_sha256"] = validation["source_content_sha256"]
        smoke["original_group_id"] = train["original_group_id"]
    else:
        validation["split"], validation["identity"] = "test", "test:1"
    with pytest.raises(capture.A12Error, match="overlap|TEST"):
        capture.split_plan(manifest, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()


def test_historical_inventory_digest_is_required(development, tmp_path, monkeypatch):
    manifest, _ = development
    monkeypatch.setitem(capture.HISTORICAL_IDS, "train", stable_hash("different inventory"))
    with pytest.raises(capture.A12Error, match="historical capture"):
        capture.split_plan(manifest, tmp_path / "blocked")


def test_calibration_keeps_ties_and_uses_highest_threshold_on_equal_recall():
    target = np.array([True] * 17 + [False] * 4)
    scores = np.array([3.0] * 20 + [2.0])
    threshold, curve = calibrate(target, scores)
    assert [point["fired"] for point in curve] == [20, 21]
    assert all(point["qualifies"] for point in curve)
    assert threshold == 3.0
    assert calibrate(target[::-1], scores[::-1]) == (threshold, curve)
    target[:2] = False
    assert calibrate(target, scores)[0] is None
    assert calibrate(target[:19], scores[:19])[0] is None
    assert calibrate(np.array([True] * 16 + [False] * 4), scores[:20])[0] == 3.0
    assert calibrate(np.array([True] * 21), scores)[0] == 2.0
    assert calibrate(target[:0], scores[:0]) == (None, [])
    with pytest.raises(ValueError, match="finite"):
        calibrate(np.array([True]), np.array([float("inf")]))


def test_invalid_output_eligibility_and_matched_metrics():
    truth = label_matrix([[LAMP, "dent"], ["scratch"], [LAMP], [LAMP], [LAMP], []])
    baseline = [["dent"], ["scratch"], [LAMP], None, [], None]
    scores = np.array([0.8, 0.8, 1.2, 100, 0.1, 100])
    changed, fired = direct_add(baseline, scores, 0.8)
    assert changed == [["dent", LAMP], ["scratch", LAMP], [LAMP], None, [], None]
    assert fired.tolist() == [True, True, False, False, False, False]
    report = paired_report(
        truth,
        baseline,
        scores,
        ["same", "same", "a", "b", "c", "d"],
        0.8,
        pilot=[True, True, False, True, False, False],
    )
    gate, metrics = report["gate"], report["paired_metrics"]
    assert report["invalid_outputs"] == 2 and report["valid_omissions"] == 3
    assert report["n_photo_byte_groups"] == 5
    assert report["eligible_discrimination"]["auroc"] == 0.25
    assert report["eligible_discrimination"]["average_precision"] == pytest.approx(7 / 12)
    assert (
        gate["fired"] == 2
        and gate["annotated_recoveries"] == gate["annotation_negative_additions"] == 1
    )
    assert gate["precision"]["value"] == gate["omission_recall"]["value"] == 0.5
    assert gate["eligible_coverage"]["value"] == pytest.approx(2 / 3)
    assert gate["intervention_frequency"]["value"] == pytest.approx(1 / 3)
    assert metrics["lamp_precision"]["direct_add_minus_baseline"]["value"] == pytest.approx(-1 / 3)
    assert metrics["lamp_recall"]["direct_add_minus_baseline"]["value"] == 0.25
    assert metrics["micro_f1"]["baseline"]["value"] == pytest.approx(2 / 3)
    assert metrics["micro_f1"]["direct_add"]["value"] == pytest.approx(8 / 11)
    assert metrics["exact_match"]["baseline"]["value"] == pytest.approx(1 / 3)
    assert metrics["exact_match"]["direct_add_minus_baseline"] == {"value": 0, "ci95": [0, 0]}
    assert report["correct_nonlamp_labels_lost"] == report["new_unannotated_nonlamp_labels"] == 0
    assert report["frozen_steering_subset"]["gated_annotation_negative_suggestions"] == 1
    assert not report["frozen_steering_subset"]["meets_support_minima"]
    empty = paired_report(label_matrix([[]]), [None], np.array([0.0]), ["one"], None)
    assert empty["gate"]["precision"] == {"value": None, "ci95": None}
    assert empty["paired_metrics"]["exact_match"]["baseline"]["value"] == 0


@pytest.fixture
def synthetic_runtime(monkeypatch):
    calls = []

    class Runtime:
        def __init__(self, checkpoint, *, offline):
            assert checkpoint == capture.PINNED_QWEN_7B and offline
            self.processor = object()
            self.model_load_seconds = 0.0

        def assess_image(self, image, prompt):
            bits, index, train = image.getpixel((0, 0))
            calls.append((index, train, prompt))
            text = "bad JSON" if index == 1 else '{"labels":[]}'
            labels, parsed, error = experiments.parse_prediction(text)
            layers = (*experiments.source_layers(28), 27)
            state = torch.zeros((len(layers), len(experiments.POSITIONS), 6), dtype=torch.bfloat16)
            state[layers.index(22), experiments.POSITIONS.index("pre_generation")] = torch.tensor(
                [float(bool(bits & (1 << i))) for i in range(6)]
            )
            return {
                "prompt_id": prompt,
                "model_revision": experiments.REVISION,
                "processor_revision": experiments.REVISION,
                "decoding_config": experiments.DECODING,
                "prepared_input_sha256": stable_hash([bits, index, train, prompt]),
                "generated_text": text,
                "predicted_labels": labels,
                "parse_success": parsed,
                "parse_error": error,
                "latency_seconds": 0.01,
                "compact_activations": {
                    "protocol": "closed_set",
                    "model_revision": experiments.REVISION,
                    "processor_revision": experiments.REVISION,
                    "hook_location": experiments.HOOK_LOCATION,
                    "layers": layers,
                    "positions": experiments.POSITIONS,
                    "residuals": state,
                },
            }

    monkeypatch.setattr(capture, "ExperimentRuntime", Runtime)
    monkeypatch.setattr(capture, "processor_contract", lambda _: {})
    monkeypatch.setattr(capture, "verify_processor_contract", lambda _: None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return calls


def test_synthetic_capture_fit_seal_and_score(
    development, synthetic_runtime, tmp_path, monkeypatch
):
    manifest, dataset = development
    plan, inputs, lock = [tmp_path / name for name in ("plan", "captures", "locked")]
    capture.split_plan(manifest, plan)
    deadline = datetime.now(UTC) + timedelta(minutes=5)
    summary = capture.capture(plan, dataset, inputs, tuple(capture.ROLE_PROMPTS), deadline)
    assert summary["engineering"]["completed_cells"] == 8
    assert summary["train"]["completed_cells"] == 72
    assert summary["calibration"]["completed_cells"] + summary["scoring"]["completed_cells"] == 160
    assert len(synthetic_runtime) == 240
    assert not any(prompt == "closed_v2" for _, train, prompt in synthetic_runtime if not train)

    original_read = Path.read_text

    def forbid_scoring(path, *args, **kwargs):
        assert path.name != "scoring.json" and "scoring" not in path.parts
        return original_read(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", forbid_scoring)
        fitted = a12.fit(plan, inputs, lock)
    assert fitted["qualified"]
    frozen_lock = capture.read_json(lock / "lock.json")
    assert frozen_lock["training"]["feature_rows"] == 72
    assert [entry["regularization"] for entry in frozen_lock["train_only_cv"]] == list(
        a12.REGULARIZATIONS
    )
    assert frozen_lock["calibration"]["gate"]["fired"] >= 20
    assert frozen_lock["calibration"]["gate"]["precision"]["value"] >= 0.80

    a12.score(plan, inputs, lock, tmp_path / "report")
    report = capture.read_json(tmp_path / "report" / "report.json")
    assert report["n_photos"] == 80 and report["frozen_steering_subset"]["photos"] == 64
    assert all(prefix not in json.dumps(report) for prefix in ("train:", "validation:"))

    protocol = capture.load_plan(plan)
    row = capture.load_role(plan, protocol, "scoring")[0]
    store = capture.CellStore(inputs / "scoring" / "cells")
    vector_path = store.path([row["identity"], "closed_v1"]).with_suffix(".pt")
    vector = torch.load(vector_path, weights_only=True)
    torch.save(vector + 1, vector_path)
    with pytest.raises(capture.A12Error, match="material digest"):
        a12.score(plan, inputs, lock, tmp_path / "tampered")

    frozen_lock.update(qualified=False, threshold=None)
    frozen_lock.pop("lock_sha256")
    frozen_lock["lock_sha256"] = stable_hash(frozen_lock)
    (lock / "lock.json").write_text(json.dumps(frozen_lock))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", forbid_scoring)
        with pytest.raises(capture.A12Error, match="scoring stays sealed"):
            a12.score(plan, inputs, lock, tmp_path / "blocked")


@pytest.mark.parametrize("interruption", ["orphan_tensor", "committed_row"])
def test_capture_resumes_at_assessment_boundary(
    development,
    synthetic_runtime,
    tmp_path,
    monkeypatch,
    interruption,
):
    manifest, dataset = development
    plan, inputs = tmp_path / "plan", tmp_path / "captures"
    capture.split_plan(manifest, plan)
    deadline = datetime.now(UTC) + timedelta(minutes=5)

    role = inputs / "engineering"
    put, write = capture.CellStore.put, capture.atomic_write_json

    def interrupt(store, key, record):
        if interruption == "orphan_tensor" and len(synthetic_runtime) == 2:
            raise KeyboardInterrupt("synthetic interruption")
        cell = put(store, key, record)
        if interruption == "committed_row" and len(synthetic_runtime) == 1:
            raise KeyboardInterrupt("synthetic interruption")
        return cell

    def leave_running(path, value):
        if path == role / "manifest.json" and value["status"] == "interrupted":
            raise KeyboardInterrupt("synthetic interruption before final manifest write")
        write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(capture.CellStore, "put", interrupt)
        if interruption == "committed_row":
            patch.setattr(capture, "atomic_write_json", leave_running)
        with pytest.raises(KeyboardInterrupt, match="synthetic interruption"):
            capture.capture(plan, dataset, inputs, ["engineering"], deadline)

    partial = capture.read_json(role / "manifest.json")
    protocol_bytes = (inputs / "protocol.json").read_bytes()
    cells = role / "cells"
    (first,) = cells.glob("*.json")
    original = {path: path.read_bytes() for path in (first, first.with_suffix(".pt"))}
    if interruption == "orphan_tensor":
        assert partial["status"] == "interrupted" and partial["completed_cells"] == 1
        (orphan,) = set(cells.glob("*.pt")) - original.keys()
        orphan_bytes = orphan.read_bytes()
    else:
        assert partial["status"] == "running" and partial["completed_cells"] == 0
        cell = capture.read_json(first)
        assert partial["pending_cell_sha256"] == stable_hash(cell)
        write(first, cell | {"generated_text": cell["generated_text"] + " "})
        with pytest.raises(capture.A12Error, match="cell inventory digest"):
            capture.capture(plan, dataset, inputs, ["engineering"], deadline)
        assert len(synthetic_runtime) == 1
        first.write_bytes(original[first])

    new_deadline = deadline + timedelta(minutes=5)
    summary = capture.capture(plan, dataset, inputs, ["engineering"], new_deadline)
    assert summary["engineering"]["completed_cells"] == 8
    assert all(path.read_bytes() == content for path, content in original.items())
    assert (inputs / "protocol.json").read_bytes() == protocol_bytes
    assert synthetic_runtime.count(synthetic_runtime[0]) == 1
    assert len(set(synthetic_runtime)) == 8
    manifest = capture.read_json(role / "manifest.json")
    before, after = manifest["attempts"]
    assert before["deadline_utc"] == deadline.isoformat()
    assert before["status"] == "interrupted" and before["completed_cells"] == 1
    assert after["deadline_utc"] == new_deadline.isoformat()
    assert after["status"] == "completed" and after["reused_cells"] == 1
    if interruption == "orphan_tensor":
        assert before == partial["attempts"][0]
        assert after["orphan_tensor_at_start"] == orphan.name
        assert orphan.with_suffix(".pt.orphan-2").read_bytes() == orphan_bytes
        assert synthetic_runtime.count(synthetic_runtime[1]) == 2
    else:
        assert before["stop_reason"] == "unclean_interruption"
        assert len(synthetic_runtime) == 8

    manifest_bytes = (role / "manifest.json").read_bytes()
    monkeypatch.setattr(capture, "ExperimentRuntime", lambda *a, **kw: pytest.fail("model loaded"))
    assert capture.capture(plan, dataset, inputs, ["engineering"], new_deadline) == summary
    assert (role / "manifest.json").read_bytes() == manifest_bytes


@pytest.mark.parametrize("kind", ["protocol", "allowlist", "cell", "tensor", "missing_tensor"])
def test_resume_rejects_changed_protocol_or_committed_artifacts(
    development, synthetic_runtime, tmp_path, monkeypatch, kind
):
    manifest, dataset = development
    plan, inputs = tmp_path / "plan", tmp_path / "captures"
    capture.split_plan(manifest, plan)
    deadline = datetime.now(UTC) + timedelta(minutes=5)
    capture.capture(plan, dataset, inputs, ["engineering"], deadline)
    role = inputs / "engineering"
    manifest_bytes = (role / "manifest.json").read_bytes()
    cell = next((role / "cells").glob("*.json"))
    tensor = cell.with_suffix(".pt")
    if kind == "protocol":
        path = plan / "protocol.json"
        capture.atomic_write_json(path, capture.read_json(path) | {"scope": "changed"})
        message = "different frozen protocol"
    elif kind == "allowlist":
        path = plan / "engineering.json"
        capture.atomic_write_json(path, capture.read_json(path)[::-1])
        message = "private allowlist changed"
    elif kind == "cell":
        row = capture.read_json(cell)
        row["generated_text"] += " "  # Same parser output, different immutable row.
        capture.atomic_write_json(cell, row)
        message = "cell inventory digest"
    elif kind == "tensor":
        torch.save(torch.load(tensor, weights_only=True) + 1, tensor)
        message = "material digest"
    else:
        tensor.unlink()
        message = "missing or unexpected capture cell or tensor"

    monkeypatch.setattr(capture, "ExperimentRuntime", lambda *a, **kw: pytest.fail("model loaded"))
    with pytest.raises(capture.A12Error, match=message):
        capture.capture(plan, dataset, inputs, ["train", "engineering"], deadline)
    assert (role / "manifest.json").read_bytes() == manifest_bytes
    assert not (inputs / "train").exists()


def test_capture_cannot_follow_an_image_into_test(development, synthetic_runtime, tmp_path):
    manifest, dataset = development
    plan, inputs = tmp_path / "plan", tmp_path / "captures"
    capture.split_plan(manifest, plan)
    row = capture.load_role(plan, capture.load_plan(plan), "engineering")[0]
    image = dataset / row["relative_path"]
    protected = dataset / "CarDD_COCO" / "test2017" / "synthetic.png"
    protected.parent.mkdir()
    image.rename(protected)
    image.symlink_to(protected)
    deadline = datetime.now(UTC) + timedelta(minutes=5)
    with pytest.raises(ValueError, match="escapes the authorized dataset root"):
        capture.capture(plan, dataset, inputs, ["engineering"], deadline)
    assert not synthetic_runtime


def test_offline_loader_requests_cache_only_and_disables_tokens(monkeypatch):
    import sys

    calls = []
    model = torch.nn.Linear(1, 1)

    def load(identifier, **kwargs):
        calls.append((identifier, kwargs))
        return model

    stub = SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoProcessor=stub, Qwen2_5_VLForConditionalGeneration=stub),
    )
    checkpoint = capture.PINNED_QWEN_7B
    qwen_vl.load_qwen_processor(checkpoint, offline=True)
    qwen_vl.load_qwen_model(checkpoint, device="cpu", dtype=torch.bfloat16, offline=True)
    assert len(calls) == 2
    for identifier, kwargs in calls:
        assert identifier == checkpoint.model_id and kwargs["revision"] == checkpoint.model_revision
        assert kwargs["local_files_only"] is True and kwargs["token"] is False
