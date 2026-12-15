"""Exercise admission, resumption and baseline-only selection without a GPU."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

import vlm_jspace.restoration_sites_run as runner


def budget_config():
    return {
        "execution_budget_seconds": 100,
        "reserve_disk_bytes": 2 * 1024**3,
        "forecast_buffer": 1.25,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("execution_budget_seconds", 14401),
        ("max_screen_pairs", 201),
        ("parity_atol", 0.1),
        ("layers", [18, 22, 26, "final"]),
    ],
)
def test_versioned_config_rejects_unbounded_or_changed_protocol(tmp_path, field, value):
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "configs/experiment-a-v1.json"
    config = runner.load_config(source)
    (tmp_path / "config.json").write_text(json.dumps({**config, field: value}))
    with pytest.raises(ValueError):
        runner.load_config(tmp_path / "config.json")


@pytest.mark.parametrize(
    "study,name,memory,count,bf16,accepted",
    [
        ("experiment-a-restoration-sites-v1", "NVIDIA H100", 94, 1, True, True),
        ("experiment-a-restoration-sites-v1-a100", "NVIDIA A100 PCIe 80GB", 80, 1, True, True),
        ("experiment-a-restoration-sites-v1", "NVIDIA A100 PCIe 80GB", 80, 1, True, False),
        ("experiment-a-restoration-sites-v1-a100", "NVIDIA H100", 94, 1, True, False),
        ("experiment-a-restoration-sites-v1-a100", "NVIDIA A100", 40, 1, True, False),
        ("experiment-a-restoration-sites-v1-a100", "NVIDIA A100", 80, 4, True, False),
        ("experiment-a-restoration-sites-v1-a100", "NVIDIA A100", 80, 1, False, False),
        ("experiment-a4-token-groups-v1-h100", "NVIDIA H100 PCIe", 80, 1, True, True),
        ("experiment-a4-token-groups-v1-h100", "NVIDIA H100 MIG 1g.12gb", 12, 1, True, False),
        ("experiment-a4-token-groups-v1-h100", "NVIDIA A100", 80, 1, True, False),
        ("experiment-a5-spatial-restoration-v1-h100", "NVIDIA H100", 94, 1, True, True),
        ("experiment-a5-spatial-restoration-v1-h100", "NVIDIA H100 MIG", 80, 1, True, False),
        ("experiment-a6-compact-jspace-v1-h100", "NVIDIA H100", 94, 1, True, True),
        ("experiment-a6-compact-jspace-v1-h100", "NVIDIA H100 MIG", 80, 1, True, False),
        ("experiment-a6-jspace-followup-v1-h100", "NVIDIA H100", 94, 1, True, True),
        ("experiment-a6-jspace-followup-v1-h100", "NVIDIA H100 MIG", 80, 1, True, False),
    ],
)
def test_hardware_protocol_rejects_wrong_gpu_precision_or_memory(
    monkeypatch, study, name, memory, count, bf16, accepted
):
    from pathlib import Path

    config_name = "experiment-a-v1-a100.json" if study.endswith("-a100") else "experiment-a-v1.json"
    config = runner.load_config(Path(__file__).resolve().parents[1] / "configs" / config_name)
    config["study"] = study
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda index: name)
    monkeypatch.setattr(runner.torch.cuda, "is_bf16_supported", lambda: bf16)
    monkeypatch.setattr(
        runner.torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(total_memory=memory * 1024**3),
    )
    if accepted:
        assert runner.gpu_preflight(config)["device"] == name
    else:
        with pytest.raises(ValueError):
            runner.gpu_preflight(config)


def test_cells_are_atomic_immutable_and_resume_does_not_run_twice(tmp_path):
    store = runner.CellStore(tmp_path / "cells")
    budget = SimpleNamespace(check=lambda: None)
    calls = []

    def measure():
        calls.append(1)
        return {"value": 42}

    first = runner._once(store, ["train:1", "closed_v1", "A:19:pre_generation"], budget, measure)
    second = runner._once(store, first["cell_key"], budget, measure)
    assert first == second and calls == [1]
    with pytest.raises(ValueError, match="overwrite"):
        store.put(first["cell_key"], {})
    assert len(store.rows()) == 1 and not list(store.directory.glob("*.tmp"))


def test_failed_cells_are_preserved_and_not_retried(tmp_path):
    store = runner.CellStore(tmp_path / "cells")

    def fail():
        raise RuntimeError("synthetic numerical failure")

    with pytest.raises(RuntimeError, match="numerical"):
        runner._once(store, ["pair", "condition"], SimpleNamespace(check=lambda: None), fail)
    with pytest.raises(RuntimeError, match="previous cell failed"):
        runner._once(store, ["pair", "condition"], None, fail)
    saved = store.get(["pair", "condition"])
    assert saved["status"] == "failed" and "numerical" in saved["failure_reason"]


def test_forecast_buffer_disk_reserve_and_cumulative_budget(monkeypatch, tmp_path):
    now = [0.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=3 * 1024**3))
    budget = runner.ExecutionBudget(tmp_path, budget_config())
    now[0] = 20
    budget.admit("small", 20, 2)
    with pytest.raises(TimeoutError, match="exceeds"):
        budget.admit("large", 40, 2)
    assert (
        json.loads((tmp_path / "admission-large.json").read_text())["forecast_seconds_with_buffer"]
        == 100
    )
    budget.finish("interrupted")
    resumed = runner.ExecutionBudget(tmp_path, budget_config())
    assert resumed.remaining() == 80
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=1024**3))
    with pytest.raises(OSError, match="reserve"):
        resumed.check()


def test_unclean_session_and_lease_deadline_are_conservatively_charged(tmp_path):
    original = datetime.now(UTC) - timedelta(seconds=10)
    (tmp_path / "execution.json").write_text(
        json.dumps({"sessions": [], "active_since": original.isoformat()})
    )
    deadline = datetime.now(UTC) + timedelta(seconds=5)
    budget = runner.ExecutionBudget(tmp_path, budget_config(), deadline)
    assert 10 <= budget.previous < 15 and 0 < budget.remaining() <= 5
    assert budget.prior["sessions"][0]["status"] == "unclean_interruption"


def test_expansion_uses_independent_images_per_site_and_image_averaged_scores():
    config = {"meaningful_recoveries": 3, "meaningful_mean_margin_gain": 0.5}
    rows = [
        {
            "status": "completed",
            "condition": "A:19:pre_generation",
            "base_image_id": "train:1",
            "lamp_reported": True,
            "margin_gain": 0.0,
        }
    ] * 3
    assert not runner.meaningful(rows, config)
    rows = [{**rows[0], "base_image_id": f"train:{i}"} for i in range(3)]
    assert runner.meaningful(rows, config, behavior_only=True)
    score_only = [{**rows[0], "lamp_reported": False, "margin_gain": 0.6}]
    assert runner.meaningful(score_only, config)
    assert not runner.meaningful(score_only, config, behavior_only=True)
    weighted = [
        {**rows[0], "margin_gain": 0.0},
        {**rows[0], "margin_gain": 0.0},
        {**rows[1], "margin_gain": 1.2},
    ]
    assert runner.site_effect(weighted)[1] == pytest.approx(0.6)


def test_selection_is_deterministic_and_confirmation_has_disjoint_images(monkeypatch, tmp_path):
    annotations = [
        SimpleNamespace(identity=f"train:{i}", labels=["lamp broken"]) for i in range(12)
    ]
    monkeypatch.setattr(
        runner,
        "_pair",
        lambda runtime, root, annotation, prompt: {
            "clean_prepared": "clean",
            "corrupt_prepared": "corrupt",
            "alignment": {},
            "mask": {},
            "image_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(
        runner,
        "generate",
        lambda runtime, prepared: {
            "parse_success": True,
            "predicted_labels": ["lamp broken"] if prepared == "clean" else [],
        },
    )
    config = {
        "seed": 17,
        "pilot_pairs": 13,
        "confirmation_pairs": 2,
        "max_screen_pairs": 40,
        "prompts": ["closed_v1", "closed_v2"],
    }
    store = runner.CellStore(tmp_path / "screen")
    args = (None, tmp_path, annotations, config, store, SimpleNamespace(check=lambda: None))
    selected = runner.screen(*args)
    repeated = runner.screen(*args)
    assert selected == repeated and len(selected) == 15
    pilot = {row["base_image_id"] for row in selected[:13]}
    confirmation = {row["base_image_id"] for row in selected[13:]}
    assert pilot.isdisjoint(confirmation)
    assert len(store.rows()) == 16  # The second prompt at the boundary stays audited.
