"""A11 runner tests use synthetic tensors/images only; no checkpoint or cloud."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from test_restoration_sites import prepared
from torch import nn

import vlm_jspace.spatial_steering as study
import vlm_jspace.spatial_steering_report as report
import vlm_jspace.spatial_steering_run as runner
from vlm_jspace.artifacts import CodeProvenance, sha256_file, stable_hash
from vlm_jspace.checkpoints import PINNED_QWEN_7B
from vlm_jspace.data.cardd import CardDImage
from vlm_jspace.followup_sparse import tensor_material_sha256
from vlm_jspace.models.restoration import RestorationTrace, restoration_hooks
from vlm_jspace.restoration_sites import _trace_summary
from vlm_jspace.restoration_sites_run import CellStore
from vlm_jspace.spatial_steering import CONDITIONS, FROZEN, spatial_supports


@pytest.fixture
def prototype():
    direction = torch.randn(3584, generator=torch.Generator().manual_seed(17)).double()
    return {
        "direction": direction,
        "direction_sha256": tensor_material_sha256(direction),
        "training_images": [f"train:fit{i}" for i in range(16)],
        "model_id": PINNED_QWEN_7B.model_id,
        "model_revision": PINNED_QWEN_7B.model_revision,
        "processor_revision": PINNED_QWEN_7B.processor_revision,
        "source_layer": 0,
        "training_norm_per_token": 3.0,
        "k": 25,
        "spatial_policy": "all_image_no_annotation_at_inference",
        "direction_source": "training_only_mean_delta_projected_svd",
        "deployment_validated": False,
    }


def geometry(identity="train:one", stratum="positive"):
    mapping = {
        "verified": True,
        "merged_grid_rc": [2, 2],
        "image_positions": [1, 2, 3, 4],
        "target_overlap_fractions": [1.0, 0.0, 0.0, 0.0],
        "damage_overlap_fractions": [1.0, 0.0, 0.0, 0.0],
        "annotation_overlap_fractions": {"lamp broken": [1.0, 0.0, 0.0, 0.0]},
        "base_image_id": identity,
        "image_sha256": stable_hash(identity),
    }
    value = spatial_supports(mapping, stratum="positive", identity=stable_hash(identity))
    value["stratum"] = stratum
    value["selection_sha256"] = stable_hash(
        {k: v for k, v in value.items() if k != "selection_sha256"}
    )
    value["prepared_input_sha256"] = runner.prepared_input_hash(prepared())
    return value


def photo(index=0):
    positive = index < 8
    return {
        "base_image_id": f"train:new{index}",
        "stratum": "positive" if positive else "negative",
        "labels": ["lamp broken", "dent"] if positive else ["dent"],
        "image_sha256": stable_hash(["photo", index]),
    }


@pytest.fixture
def synthetic_runtime(monkeypatch):
    calls = []
    runtime = SimpleNamespace(
        prepare=lambda *_: prepared(),
        architecture=SimpleNamespace(
            decoder_blocks=nn.ModuleList([nn.Identity() for _ in range(28)])
        ),
    )

    def prefill(runtime, p, *, layers=(), **kwargs):
        return (
            torch.zeros(16),
            {layer: torch.zeros(8, 3584, dtype=torch.bfloat16) for layer in layers},
            {},
        )

    def assess(runtime, image, prompt, p, answers, reference, site, source, zero=False):
        calls.append({"site": site, "source": source, "zero": zero})

        def trace(length):
            if site is None:
                return _trace_summary(RestorationTrace())
            with restoration_hooks(
                runtime.architecture.decoder_blocks,
                [site],
                clean_states={0: source} if source is not None else None,
                zero=zero,
            ) as t:
                runtime.architecture.decoder_blocks[0](
                    torch.zeros(1, length, 3584, dtype=torch.bfloat16)
                )
            return _trace_summary(t)

        scores = {
            key: {
                "text": value,
                "log_likelihood": -len(value) * 0.1,
                "token_ids": [1] * len(value),
                "token_log_likelihoods": [-0.1] * len(value),
                "trace": trace(14),
            }
            for key, value in answers.items()
        }
        return {
            "generation": {
                "predicted_labels": [],
                "parse_success": True,
                "parse_error": None,
                "generated_text": '{"labels":[]}',
                "generated_token_ids": [1],
                "trace": trace(11),
            },
            "scores": scores,
            "prefill_trace": trace(8),
            "next_token": {"max_abs_logit_error": 0},
            "prepared_input_sha256": runner.prepared_input_hash(p),
            "margin": scores["with_lamp"]["log_likelihood"]
            - scores["without_lamp"]["log_likelihood"],
        }

    monkeypatch.setattr(runner, "prefill", prefill)
    monkeypatch.setattr(runner, "assess", assess)
    return runtime, calls


def test_192_synthetic_cells_artifacts_scope_resume_and_natural_norms(
    tmp_path, prototype, synthetic_runtime
):
    runtime, calls = synthetic_runtime
    budget = SimpleNamespace(check=lambda: None)
    image = Image.new("RGB", (56, 56))
    for index in range(16):
        record = photo(index)
        support = geometry(record["base_image_id"], record["stratum"])
        for prompt in runner.PROMPTS:
            rows = runner.execute_pair(
                runtime, image, record, prompt, prototype, support, tmp_path, budget
            )
            assert [r["condition"] for r in rows] == list(CONDITIONS)
            assert all(r["status"] == "completed" for r in rows)
            assert rows[2]["application"]["norm_target"] == 6.0
            assert rows[3]["application"]["norm_target"] == 3.0
            assert rows[4]["application"]["norm_target"] == 3.0
            assert (
                rows[5]["application"]["norm_target"]
                == rows[3]["application"]["applied_bf16_edit_norm"]
            )
            assert (
                list(rows[3]["site"]["positions"])
                == support["positions"]["target_region_prototype"]
            )
            assert (
                list(rows[4]["site"]["positions"]) == support["positions"]["wrong_region_prototype"]
            )
    assert len(calls) == len(CellStore(tmp_path / "cells").rows()) == 192
    assert len(list((tmp_path / "inputs").glob("*.pt"))) == 32
    assert len(list((tmp_path / "edits").glob("*.pt"))) == 128
    assert len(list((tmp_path / "directions").glob("*.pt"))) == 2
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    runner.execute_pair(
        runtime, image, photo(), "closed_v1", prototype, geometry("train:new0"), tmp_path, budget
    )
    assert len(calls) == 192
    assert all(p.read_bytes() == value for p, value in before.items())


def test_interrupted_run_and_report_recovery(tmp_path, prototype, synthetic_runtime, monkeypatch):
    import sys

    from vlm_jspace.compact_data import save_numerical

    runtime, calls = synthetic_runtime
    resumed, uninterrupted = tmp_path / "resumed", tmp_path / "uninterrupted"
    image = Image.new("RGB", (56, 56))
    photos = [photo(i) for i in range(16)]
    pilots = [photo(16), photo(17)]
    cohort = {"photographs": photos}
    maps = {
        p["base_image_id"]: dict.fromkeys(
            runner.PROMPTS, geometry(p["base_image_id"], p["stratum"])
        )
        for p in [*photos, *pilots]
    }

    def execute(root, records, check, engineering=False):
        for p in records:
            for prompt in runner.PROMPTS:
                runner.execute_pair(
                    runtime, image, p, prompt, prototype, maps[p["base_image_id"]][prompt],
                    root, SimpleNamespace(check=check), engineering=engineering,
                )

    def interrupt():
        if len(calls) == 17:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        execute(resumed, photos, interrupt)
    first = {p.name: p.read_bytes() for p in (resumed / "cells").glob("*.json")}
    assert len(first) == 17
    execute(resumed, photos, lambda: None)
    assert len(calls) == 192
    assert all((resumed / "cells" / n).read_bytes() == b for n, b in first.items())
    execute(uninterrupted, photos, lambda: None)
    assert len(calls) == 384

    def comparable(root):
        rows = CellStore(root / "cells").rows()
        assert len({tuple(r["cell_key"]) for r in rows}) == len(rows) == 192
        return {
            tuple(row["cell_key"]): {k: v for k, v in row.items() if k != "seconds"}
            for row in rows
        }

    assert comparable(resumed) == comparable(uninterrupted)
    execute(resumed, pilots, lambda: None, engineering=True)
    assert len(calls) == 416
    prep = resumed / "prepared"
    prep.mkdir()
    config = dict(
        revision="synthetic",
        prototype_sha256="synthetic",
        prototype_direction_sha256=prototype["direction_sha256"],
        training_norm_per_token=3,
    )
    for name, data in dict(manifest={}, geometry=maps, cohort=cohort, config=config).items():
        (prep / f"{name}.json").write_text(json.dumps(data))
    save_numerical(prep / "a7/controls.pt", study.controls())
    (prep / "a7/manifest.json").write_text("{}")
    module = Path(report.__file__)
    (resumed / "protocol.json").write_text(json.dumps(dict(
        study=study.STUDY, exact_directions_format=study.EXACT_DIRECTIONS_FORMAT,
        config=config, prepared_manifest_sha256=sha256_file(prep / "manifest.json"),
        prompts=runner.PROMPTS, decoding=report.DECODING,
        code=dict(git_dirty=False, git_commit="synthetic", dependency_lock_hash="synthetic"),
        test_split_used=False, source_modules={module.name: sha256_file(module)},
    )))
    (resumed / "engineering.json").write_text('{"passed":true,"measured_work_units":36}')
    (resumed / "completed.json").write_text("{}")
    monkeypatch.setattr(report, "prepared_material", lambda *_: (
        prototype, cohort, {}, {"photographs": maps, "engineering": maps}, {"photographs": pilots},
    ))
    before = {p: sha256_file(p) for p in resumed.rglob("*") if p.is_file()}
    renderer = report.render

    def fail(*_):
        raise OSError("injected report render failure")

    monkeypatch.setattr(report, "render", fail)
    failed = tmp_path / "failed-report"
    monkeypatch.setattr(sys, "argv", ["report", "--run", str(resumed), "--output", str(failed)])
    with pytest.raises(OSError, match="injected report render failure"):
        report.main()
    monkeypatch.setattr(report, "render", renderer)
    recovered = tmp_path / "recovered-report"
    monkeypatch.setattr(sys, "argv", ["report", "--run", str(resumed), "--output", str(recovered)])
    assert report.main() == 0
    result = json.loads((recovered / "aggregate.json").read_text())
    assert result["status_counts"] == {"completed": 192}
    assert result["audit"]["engineering_replay"]["final_block_identity_checks"] == 4
    assert result["audit"]["new_model_inference"] is False
    assert len(calls) == 416
    assert {p: sha256_file(p) for p in resumed.rglob("*") if p.is_file()} == before
    path = resumed / "protocol.json"
    original_protocol = path.read_bytes()
    tampered = json.loads(original_protocol)
    tampered["source_modules"][module.name] = "0" * 64
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="frozen producer source bytes"):
        report.audit(resumed)
    path.write_bytes(original_protocol)


@pytest.fixture
def saved_edits(tmp_path, prototype, synthetic_runtime, monkeypatch):
    runtime, calls = synthetic_runtime
    frozen = study.controls()["random_1"]
    exact = frozen.clone()
    exact.view(torch.int64)[0] ^= 1
    assert tensor_material_sha256(exact) != tensor_material_sha256(frozen)
    assert torch.allclose(exact, frozen, atol=1e-12, rtol=0)

    def once():
        monkeypatch.setattr(study, "controls", no_regeneration)
        return {"random_1": exact}

    def no_regeneration(*args, **kwargs):
        pytest.fail("inference direction was generated again")

    monkeypatch.setattr(study, "controls", once)
    record = photo()
    support = geometry(record["base_image_id"])
    rows = runner.execute_pair(
        runtime,
        Image.new("RGB", (56, 56)),
        record,
        "closed_v1",
        prototype,
        support,
        tmp_path,
        SimpleNamespace(check=lambda: None),
    )
    assert all(row["status"] == "completed" for row in rows)
    monkeypatch.setattr(torch.linalg, "qr", no_regeneration)

    def replay():
        return report._replay_collection(
            tmp_path,
            [record],
            {record["base_image_id"]: dict.fromkeys(runner.PROMPTS, support)},
            prototype,
            frozen,
        )

    return SimpleNamespace(
        rows={row["condition"]: row for row in rows},
        exact=exact,
        sources={row["condition"]: call["source"] for row, call in zip(rows, calls, strict=True)},
        replay=replay,
    )


def test_exact_inference_direction_roundtrip_without_regeneration(
    tmp_path, saved_edits, monkeypatch
):
    row = saved_edits.rows[report.RANDOM]
    digest = row["application"]["direction_sha256"]
    assert digest == tensor_material_sha256(saved_edits.exact)
    direction = report.load_artifact(tmp_path / "directions" / f"{digest}.pt")["direction"]
    assert torch.equal(direction.view(torch.int64), saved_edits.exact.view(torch.int64))
    source = saved_edits.sources[report.RANDOM]
    edit_path = tmp_path / "edits" / f"{stable_hash(row['cell_key'])}.pt"
    applied_rows = report.load_artifact(edit_path)["applied_rows"]
    positions = list(row["site"]["positions"])
    assert torch.equal(applied_rows.view(torch.int16), source[positions].view(torch.int16))

    replay_bf16 = report.replay_bf16
    used = []

    def replay(state, positions, edit, *args):
        used.append(tensor_material_sha256(edit[0]))
        return replay_bf16(state, positions, edit, *args)

    monkeypatch.setattr(report, "replay_bf16", replay)
    assert saved_edits.replay()["edits_reconstructed"] == 4
    assert used.count(digest) == 1


def rewrite_artifact(path, payload):
    torch.save(payload, path)
    digest = sha256_file(path)
    metadata = path.with_suffix(".json")
    metadata.write_text(json.dumps({**json.loads(metadata.read_text()), "sha256": digest}))
    return digest


@pytest.mark.parametrize(
    ("field", "check"),
    [
        ("direction_bit", "direction_sha256 material digest"),
        ("direction_sha256", "direction artifact"),
        ("applied_rows_bit", "BF16 applied_rows replay"),
        ("source_sha256", "source_sha256"),
        ("baseline_state_sha256", "baseline_state_sha256"),
        ("applied_bf16_edit_norm", "applied_bf16_edit_norm"),
        ("random_control_seed", "random_control_seed"),
    ],
)
def test_edit_replay_names_failed_check_and_cell(tmp_path, saved_edits, field, check):
    row = saved_edits.rows[report.RANDOM]
    app = row["application"]
    cell_hash = stable_hash(row["cell_key"])
    if field == "direction_bit":
        path = tmp_path / "directions" / f"{app['direction_sha256']}.pt"
        payload = report.load_artifact(path)
        payload["direction"].view(torch.int64)[0] ^= 1
        rewrite_artifact(path, payload)
    elif field == "applied_rows_bit":
        path = tmp_path / "edits" / f"{cell_hash}.pt"
        payload = report.load_artifact(path)
        payload["applied_rows"].view(torch.int16)[0, 0] ^= 1024
        app["artifact_sha256"] = rewrite_artifact(path, payload)
    elif field.endswith("_sha256"):
        app[field] = "0" * 64
    else:
        app[field] += 1
    (tmp_path / "cells" / f"{cell_hash}.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match=check) as error:
        saved_edits.replay()
    assert f"condition={report.RANDOM}" in str(error.value)
    assert f"private_cell_key={row['cell_key']!r}" in str(error.value)


@pytest.mark.parametrize(
    ("condition", "check"),
    [(report.RANDOM, "frozen seeded control"), (report.TARGET, "frozen prototype identity")],
)
def test_replay_binds_eligible_direction(tmp_path, saved_edits, condition, check):
    row = saved_edits.rows[condition]
    app = row["application"]
    direction = report.load_artifact(tmp_path / "directions" / f"{app['direction_sha256']}.pt")[
        "direction"
    ]
    direction[0] += 1e-6
    digest = tensor_material_sha256(direction)
    runner.save_numerical(tmp_path / "directions" / f"{digest}.pt", {"direction": direction})
    cell_hash = stable_hash(row["cell_key"])
    path = tmp_path / "edits" / f"{cell_hash}.pt"
    payload = report.load_artifact(path)
    payload["application"]["direction_sha256"] = app["direction_sha256"] = digest
    app["artifact_sha256"] = rewrite_artifact(path, payload)
    (tmp_path / "cells" / f"{cell_hash}.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match=check):
        saved_edits.replay()


def test_engineering_36_units_and_a7_all_image_parity(tmp_path, prototype, synthetic_runtime):
    runtime, calls = synthetic_runtime
    for index in (0, 8):
        record = photo(index)
        for prompt in runner.PROMPTS:
            rows = runner.execute_pair(
                runtime,
                Image.new("RGB", (56, 56)),
                record,
                prompt,
                prototype,
                geometry(record["base_image_id"], record["stratum"]),
                tmp_path,
                SimpleNamespace(check=lambda: None),
                engineering=True,
            )
            assert len(rows) == 8
            assert rows[2]["application"]["a7_all_image_parity_passed"] is True
    assert len(calls) == len(CellStore(tmp_path / "engineering/cells").rows()) == 32
    assert len(list((tmp_path / "engineering/final-logits").glob("*.pt"))) == 4
    assert runner.forecast()["total_work_units"] == 228
    assert runner.forecast()["total_planning_seconds"] == 2925


def test_unavailable_geometry_and_unrepresentable_norms_retain_attempts(
    tmp_path, prototype, synthetic_runtime, monkeypatch
):
    runtime, calls = synthetic_runtime
    support = geometry("train:new0")
    support["unavailable"]["wrong_region_prototype"] = "synthetic_no_translation"
    real = runner.application

    def application(*args, **kwargs):
        source, applied = real(*args, **kwargs)
        if kwargs["condition"] == "target_region_prototype":
            applied["norm_match_valid"] = False
        return source, applied

    monkeypatch.setattr(runner, "application", application)
    rows = runner.execute_pair(
        runtime,
        Image.new("RGB", (56, 56)),
        photo(),
        "closed_v1",
        prototype,
        support,
        tmp_path,
        SimpleNamespace(check=lambda: None),
    )
    assert [r["status"] for r in rows] == ["completed"] * 3 + ["unavailable"] * 3
    assert rows[3]["application"]["artifact_sha256"]
    assert rows[4]["reason"] == "synthetic_no_translation"
    assert rows[5]["reason"] == "target_prototype_unavailable_for_norm_matching"
    assert len(calls) == 3


def test_failed_cell_is_immutable_and_cannot_be_retried(
    tmp_path, prototype, synthetic_runtime, monkeypatch
):
    runtime, calls = synthetic_runtime

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic model failure")

    monkeypatch.setattr(runner, "assess", fail)
    args = (
        runtime,
        Image.new("RGB", (56, 56)),
        photo(),
        "closed_v1",
        prototype,
        geometry("train:new0"),
        tmp_path,
        SimpleNamespace(check=lambda: None),
    )
    with pytest.raises(RuntimeError, match="synthetic"):
        runner.execute_pair(*args)
    row = CellStore(tmp_path / "cells").rows()[0]
    assert row["status"] == "failed"
    with pytest.raises(RuntimeError, match="immutable"):
        runner.execute_pair(*args)
    assert CellStore(tmp_path / "cells").rows() == [row]


def test_runtime_input_drift_stops_before_prefill(tmp_path, prototype, synthetic_runtime):
    runtime, calls = synthetic_runtime
    support = geometry()
    support["prepared_input_sha256"] = "different"
    with pytest.raises(ValueError, match="frozen"):
        runner.execute_pair(
            runtime,
            Image.new("RGB", (56, 56)),
            photo(),
            "closed_v1",
            prototype,
            support,
            tmp_path,
            SimpleNamespace(check=lambda: None),
        )
    assert not calls
    assert not list(tmp_path.iterdir())


def test_freeze_all_pilot_geometry_before_inference_and_detect_prompt_grid_drift(
    tmp_path, monkeypatch
):
    annotations = {}
    records = []
    for index, positive in ((1, True), (2, False)):
        relative = Path(f"synthetic-{index}.png")
        Image.new("RGB", (56, 56), (index, 0, 0)).save(tmp_path / relative)
        annotation = CardDImage(
            index,
            "train",
            relative,
            56,
            56,
            ("lamp broken",) if positive else ("dent",),
            (),
            True,
            (),
        )
        annotations[annotation.identity] = annotation
        records.append(runner.entry(annotation, tmp_path))
    calls = []
    monkeypatch.setattr(runner, "prepare_qwen_input", lambda *a, **k: prepared())

    def annotation_geometry(annotation, p, processor, image, **kwargs):
        calls.append((annotation.identity, kwargs.get("paired_positive_support")))
        result = geometry(
            annotation.identity, "positive" if annotation.image_id == 1 else "negative"
        )
        result["image_sha256"] = kwargs["image_sha256"]
        return result

    monkeypatch.setattr(runner, "annotation_geometry", annotation_geometry)
    result = runner.freeze_geometry(records, annotations, tmp_path, object(), object())
    assert list(result) == ["train:1", "train:2"]
    assert len(calls) == 4
    assert calls[0][1] is calls[1][1] is None
    assert calls[2][1]["base_image_id"] == calls[3][1]["base_image_id"] == "train:1"

    def drift(annotation, *args, **kwargs):
        value = annotation_geometry(annotation, *args, **kwargs)
        if len(calls) % 2 == 0:
            value["merged_grid_rc"] = [1, 4]
        return value

    calls.clear()
    monkeypatch.setattr(runner, "annotation_geometry", drift)
    with pytest.raises(ValueError, match="grids/supports"):
        runner.freeze_geometry(records, annotations, tmp_path, object(), object())


def test_prepare_and_validator_bind_exact_a7_cohort_geometry_and_recursive_bytes(
    tmp_path, monkeypatch, prototype
):
    from transformers import AutoConfig

    a7 = tmp_path / "a7-source"
    a7.mkdir()
    cohort = {"photographs": [photo(i) for i in range(16)], "selected_before_inference": True}
    pilots = {
        "photographs": [
            {**photo(0), "base_image_id": "train:pilot-positive"},
            {**photo(8), "base_image_id": "train:pilot-negative"},
        ],
        "selected_before_inference": True,
    }
    lineage = {
        "excluded_original_images": [r["base_image_id"] for r in pilots["photographs"]],
        "engineering_image": "train:pilot-positive",
    }
    (a7 / "config.json").write_text("{}")
    (a7 / "manifest.json").write_text(json.dumps({"files": {"config.json": "unused"}}))
    (a7 / "unlisted-secret.txt").write_text("must not copy")
    monkeypatch.setattr(runner, "A7_MANIFEST_SHA256", sha256_file(a7 / "manifest.json"))
    monkeypatch.setattr(runner, "execution_host", lambda: None)
    monkeypatch.setattr(runner, "a7_prepared_material", lambda *a: (prototype, cohort, lineage))
    monkeypatch.setattr(
        runner,
        "load_cardd_split",
        lambda *a: SimpleNamespace(annotation_sha256=FROZEN["train_annotation_sha256"], images=[]),
    )
    monkeypatch.setattr(runner, "engineering_cohort", lambda *a: pilots)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(runner, "load_qwen_processor", lambda *a: object())
    monkeypatch.setattr(runner, "processor_contract", lambda p: {"implementation_sha256": "fake"})
    monkeypatch.setattr(runner, "verify_processor_contract", lambda p: None)

    def freeze_geometry(records, *args):
        return {
            r["base_image_id"]: {
                prompt: {
                    **geometry(r["base_image_id"], r["stratum"]),
                    "image_sha256": r["image_sha256"],
                }
                for prompt in runner.PROMPTS
            }
            for r in records
        }

    monkeypatch.setattr(runner, "freeze_geometry", freeze_geometry)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(FROZEN))
    output = tmp_path / "prepared"
    args = SimpleNamespace(config=config, a7_prepared=a7, dataset_root=tmp_path, output=output)
    value = runner.prepare(args)
    assert value["photographs"] == 16
    assert value["engineering_photographs"] == 2
    assert not (output / "a7/unlisted-secret.txt").exists()
    recovered = runner.prepared_material(output, config)
    assert recovered[1] == cohort
    assert recovered[3]["frozen_before_inference"] is True
    assert recovered[4] == pilots
    with pytest.raises(ValueError, match="new private"):
        runner.prepare(args)
    (output / "geometry.json").write_text("{}")
    with pytest.raises(ValueError, match="changed/unsafe"):
        runner.prepared_material(output, config)


def test_engineering_selection_excludes_fit_and_science_and_prefers_existing(tmp_path, monkeypatch):
    def annotation(index, positive=True, split="train"):
        return CardDImage(
            index,
            split,
            Path(f"{index}.jpg"),
            56,
            56,
            ("lamp broken",) if positive else ("dent",),
            (),
            True,
            (),
        )

    annotations = [annotation(1), annotation(2), annotation(3), annotation(4, False)]
    annotations.extend([annotation(5, False), annotation(6, False, "test")])
    monkeypatch.setattr(runner, "sha256_file", lambda p: stable_hash(p.name))
    cohort = {"photographs": [{"base_image_id": "train:1", "image_sha256": "science"}]}
    prototype = {"training_images": ["train:2"]}
    lineage = {
        "excluded_original_images": ["train:1", "train:2", "train:3", "train:4"],
        "engineering_image": "train:3",
    }
    first = runner.engineering_cohort(annotations, cohort, prototype, lineage, tmp_path)
    second = runner.engineering_cohort(
        list(reversed(annotations)), cohort, prototype, lineage, tmp_path
    )
    assert first == second
    assert [r["base_image_id"] for r in first["photographs"]] == ["train:3", "train:4"]
    with pytest.raises(ValueError, match="engineering stratum"):
        runner.engineering_cohort(annotations[:3], cohort, prototype, lineage, tmp_path)


def test_storage_admission_preserves_free_floor_and_records_repeat_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda p: SimpleNamespace(free=2**32))
    record = runner.storage_admission(tmp_path, 192, 1000)
    assert record["projected_remaining_output_bytes_with_25pct_margin"] == 240000
    assert record["admitted"]
    runner.storage_admission(tmp_path, 192, 1000)
    assert len(list(tmp_path.glob("storage-admission-*.json"))) == 2
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda p: SimpleNamespace(free=2**31))
    with pytest.raises(OSError, match="floor"):
        runner.storage_admission(tmp_path, 192, 1000)


def test_authorization_binds_a11_exact_inputs_and_one_hour(tmp_path):
    prepared_dir = tmp_path / "prepared"
    prepared_dir.mkdir()
    (prepared_dir / "manifest.json").write_text("{}")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(FROZEN))
    path = tmp_path / "approval.json"
    value = {
        "study": runner.STUDY,
        "approved": True,
        "reserved_gpu_count": 1,
        "visible_gpu_count": 1,
        "execution_queues": 1,
        "max_model_fit_seconds": 0,
        "exclusive_owned_gpu_verified": True,
        "final_test_untouched": True,
        "producer_commit": "synthetic-commit",
        "prepared_manifest_sha256": sha256_file(prepared_dir / "manifest.json"),
        "config_sha256": sha256_file(config),
        "max_hours": 1,
        "max_project_service_units": 4,
        "scientific_reviewer": "synthetic reviewer",
    }
    path.write_text(json.dumps(value))
    assert runner.approval(path, prepared_dir, config, "synthetic-commit") == value
    for key, changed in (
        ("study", "experiment-a10"),
        ("max_hours", 4),
        ("max_project_service_units", 16),
        ("prepared_manifest_sha256", "different"),
        ("max_model_fit_seconds", 1),
        ("scientific_reviewer", ""),
    ):
        path.write_text(json.dumps({**value, key: changed}))
        with pytest.raises(ValueError, match="authorization"):
            runner.approval(path, prepared_dir, config, "synthetic-commit")


def test_cli_estimate_and_offline_host_gate(monkeypatch, capsys):
    assert runner.main(["estimate"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["engineering_assessments"] == 32
    assert value["engineering_final_block_checks"] == 4
    assert value["a11_execution_measured"] is False
    for rate in (0, float("nan"), -1):
        with pytest.raises(ValueError):
            runner.forecast(rate)
    monkeypatch.setattr(runner.platform, "system", lambda: "Darwin")
    with pytest.raises(ValueError, match="Linux"):
        runner.execution_host()
    monkeypatch.setattr(runner.platform, "system", lambda: "Linux")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(ValueError, match="OFFLINE"):
        runner.execution_host()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    runner.execution_host()


def test_original_processor_hashes_and_committed_module_inventory_are_required(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    original = json.loads((root / "configs/experiment-a6-v1-h100.json").read_text())
    runner.verify_processor_contract({"implementation_sha256": original["processor_source_sha256"]})
    with pytest.raises(ValueError, match="processor implementation"):
        runner.verify_processor_contract({"implementation_sha256": {}})
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "")
    with pytest.raises(ValueError, match="fully committed"):
        runner.producer_sources()


@pytest.mark.parametrize("pilot_unavailable", [False, True])
def test_run_orders_pilot_before_science_and_never_proceeds_after_gate_failure(
    tmp_path, monkeypatch, prototype, synthetic_runtime, pilot_unavailable
):
    from datetime import UTC, datetime, timedelta

    runtime, calls = synthetic_runtime
    runtime.dtype = torch.bfloat16
    runtime.model = nn.Identity()
    runtime.processor = object()
    selected = []
    for index in range(18):
        record = photo(index if index < 16 else 0 if index == 16 else 8)
        if index >= 16:
            record["base_image_id"] = f"train:pilot{index}"
        record["relative_path"] = f"synthetic-{index}.png"
        Image.new("RGB", (56, 56), (index, 0, 0)).save(tmp_path / record["relative_path"])
        selected.append(record)
    cohort = {"photographs": selected[:16]}
    pilots = {"photographs": selected[16:]}
    geometry_records = {
        kind: {
            r["base_image_id"]: {
                p: geometry(r["base_image_id"], r["stratum"]) for p in runner.PROMPTS
            }
            for r in records
        }
        for kind, records in (("photographs", selected[:16]), ("engineering", selected[16:]))
    }
    if pilot_unavailable:
        for support in geometry_records["engineering"][selected[16]["base_image_id"]].values():
            support["unavailable"]["wrong_region_prototype"] = "synthetic_no_control"
    config = tmp_path / "config.json"
    config.write_text(json.dumps(FROZEN))
    prepared_dir = tmp_path / "prepared"
    prepared_dir.mkdir()
    (prepared_dir / "manifest.json").write_text("{}")
    (prepared_dir / "processor.json").write_text("{}")
    (prepared_dir / "config.json").write_text(config.read_text())
    runner.save_numerical(prepared_dir / "a7/controls.pt", study.controls())
    approval_path = tmp_path / "approval.json"
    approval_path.write_text("{}")
    output = tmp_path / "run"
    args = SimpleNamespace(
        config=config,
        prepared=prepared_dir,
        dataset_root=tmp_path,
        resource_approval=approval_path,
        output=output,
        reservation_ends_at=(datetime.now(UTC) + timedelta(minutes=50)).isoformat(),
    )
    monkeypatch.setattr(runner, "execution_host", lambda: None)
    monkeypatch.setattr(
        runner,
        "prepared_material",
        lambda *a: (prototype, cohort, {"checkpoint": {}}, geometry_records, pilots),
    )
    monkeypatch.setattr(report, "prepared_material", runner.prepared_material)
    monkeypatch.setattr(
        runner,
        "collect_code_provenance",
        lambda *a: CodeProvenance("a" * 40, False, "b" * 64),
    )
    monkeypatch.setattr(runner, "approval", lambda *a: {"max_hours": 1})
    monkeypatch.setattr(runner, "gpu_preflight", lambda *a: {"device": "synthetic"})
    monkeypatch.setattr(runner, "checkpoint_preflight", lambda: {})
    monkeypatch.setattr(runner, "verify_entry", lambda *a: None)
    monkeypatch.setattr(runner, "processor_contract", lambda *a: {})
    monkeypatch.setattr(runner, "verify_processor_contract", lambda *a: None)
    monkeypatch.setattr(
        runner,
        "producer_sources",
        lambda: {"spatial_steering.py": sha256_file(Path(study.__file__))},
    )
    monkeypatch.setattr(runner, "ExperimentRuntime", lambda *a: runtime)
    monkeypatch.setattr(runner.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "max_memory_allocated", lambda: 12345)
    monkeypatch.setattr(
        runner,
        "load_cardd_split",
        lambda *a: SimpleNamespace(
            annotation_sha256=FROZEN["train_annotation_sha256"],
            images=[SimpleNamespace(identity=r["base_image_id"]) for r in selected],
        ),
    )
    if pilot_unavailable:
        with pytest.raises(ValueError, match="engineering control unavailable"):
            runner.run(args)
        assert not (output / "cells").exists()
        assert not (output / "completed.json").exists()
        assert not (output / "engineering.json").exists()
        execution = json.loads((output / "execution.json").read_text())
        assert execution["sessions"][-1]["status"] == "failed"
        assert any(
            r["status"] == "unavailable" for r in CellStore(output / "engineering/cells").rows()
        )
    else:
        runner.run(args)
        assert len(calls) == 224
        assert len(CellStore(output / "cells").rows()) == 192
        assert len(CellStore(output / "engineering/cells").rows()) == 32
        assert len(list((output / "engineering/final-logits").glob("*.pt"))) == 4
        assert len(list((output / "directions").glob("*.pt"))) == 2
        assert not (output / "engineering/directions").exists()
        qa = json.loads((output / "engineering.json").read_text())
        assert qa["passed"] and qa["measured_work_units"] == 36
        assert qa["peak_cuda_allocated_bytes"] == 12345
        assert qa["derived_output_bytes"] > 0
        assert json.loads((output / "completed.json").read_text())["a11_executed"] is True
        result = report.audit(output)
        assert result["edits_reconstructed"] == 128
        assert result["engineering_replay"]["edits_reconstructed"] == 16
