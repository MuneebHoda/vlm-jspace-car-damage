"""A2 cohort isolation, frozen selection, hook locations and honest denominators."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vlm_jspace.restoration_early_run as runner
from vlm_jspace.models.restoration import RestorationSite, restoration_hooks
from vlm_jspace.restoration_early_report import aggregate, build_report
from vlm_jspace.restoration_sites_run import CellStore

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("layers", [0, 7, 11, 22]),
        ("scope", "image"),
        ("max_screen_images", 201),
        ("replication_images", 12),
        ("parity_atol", 0.01),
        ("execution_budget_seconds", 14401),
        ("test_split_used", True),
        ("reference_layer", 18),
    ],
)
def test_config_rejects_scientific_drift(tmp_path, field, value):
    config = runner.load_config(ROOT / "configs/experiment-a2-v1-a100.json")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**config, field: value}))
    with pytest.raises(ValueError):
        runner.load_config(path)


def test_freeze_rejects_changed_code_or_cohort_and_preserves_original(tmp_path):
    path = tmp_path / "protocol.json"
    runner.freeze(path, {"source": "a", "cohort": [1, 2]})
    runner.freeze(path, {"source": "a", "cohort": [1, 2]})
    with pytest.raises(ValueError, match="incompatible resume"):
        runner.freeze(path, {"source": "b", "cohort": [1, 2]})
    assert json.loads(path.read_text())["source"] == "a"


def test_full_orchestration_freezes_fresh_images_before_patches_and_replicates_only_selected_site(
    monkeypatch, tmp_path
):
    from datetime import UTC, datetime, timedelta

    config = runner.load_config(ROOT / "configs/experiment-a2-v1-a100.json")
    previous = [
        {
            "base_image_id": f"train:{i % 13 + 1}",
            "prompt_id": f"closed_v{i // 13 + 1}",
            "image_sha256": "a" * 64,
            "clean": {"generated_token_ids": [1]},
            "corrupted": {"generated_token_ids": [2]},
        }
        for i in range(16)
    ]
    source = {
        "development_pairs": previous,
        "excluded_original_images": [f"train:{i}" for i in range(1, 72)],
    }
    monkeypatch.setattr(runner, "load_predecessor", lambda *args: source)
    monkeypatch.setattr(runner, "gpu_preflight", lambda c: {"device": "synthetic"})
    monkeypatch.setattr(runner, "checkpoint_preflight", lambda: {})
    annotations = [
        SimpleNamespace(identity=f"train:{i}", image_id=i, eligible=True, labels=["lamp broken"])
        for i in range(1, 101)
    ]
    monkeypatch.setattr(
        runner,
        "load_cardd_split",
        lambda *args: SimpleNamespace(
            images=annotations, annotation_sha256=config["train_annotation_sha256"]
        ),
    )
    monkeypatch.setattr(
        runner,
        "ExperimentRuntime",
        lambda *args: SimpleNamespace(
            architecture=SimpleNamespace(num_layers=28), dtype=torch.bfloat16, model_load_seconds=0
        ),
    )
    monkeypatch.setattr(
        runner,
        "engineering",
        lambda *args: {"measured_cells": 21, "seconds_per_cell": 1, "peak_vram_bytes": 0},
    )
    monkeypatch.setattr(
        runner,
        "screen_pair",
        lambda r, p, a, prompt: {
            "base_image_id": a.identity,
            "prompt_id": prompt,
            "eligible": True,
            "exclusion_reason": None,
            "image_sha256": "a" * 64,
            "clean": {"generated_token_ids": [1]},
            "corrupted": {"generated_token_ids": [2]},
        },
    )
    calls = []
    output = tmp_path / "output"

    def search(runtime, root, by_id, pairs, layers, stage, directory, budget):
        frozen = json.loads((directory / "selected.json").read_text())
        assert frozen["frozen_before_new_patch_outcomes"]
        assert frozen["replication_images"] == 24
        assert not {r["base_image_id"] for r in frozen["replication"]} & {
            *source["excluded_original_images"],
            "train:72",
        }
        calls.append((stage, list(layers)))
        return [selection_row(layer, pair["base_image_id"]) for layer in layers for pair in pairs]

    monkeypatch.setattr(runner, "search", search)
    prior_path = tmp_path / "prior.json"
    prior_path.write_text("{}")
    runner.run(
        SimpleNamespace(
            config=ROOT / "configs/experiment-a2-v1-a100.json",
            predecessor=prior_path,
            dataset_root=tmp_path / "dataset",
            output=output,
            reservation_ends_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
        )
    )
    assert calls == [("D", [0, 7, 11, 19]), ("R", [0, 19])]
    assert (output / "completed.json").is_file()


def test_recruitment_counts_distinct_images_records_both_prompts_and_excludes_prior(
    monkeypatch, tmp_path
):
    annotations = [SimpleNamespace(identity=f"train:{i}") for i in range(10)]
    calls = []

    def screen(runtime, root, annotation, prompt):
        calls.append((annotation.identity, prompt))
        return {
            "base_image_id": annotation.identity,
            "prompt_id": prompt,
            "eligible": prompt == "closed_v1",
        }

    monkeypatch.setattr(runner, "screen_pair", screen)
    config = {
        "seed": 17,
        "prompts": ["closed_v1", "closed_v2"],
        "max_screen_images": 4,
        "replication_images": 3,
    }
    args = (
        None,
        tmp_path,
        annotations,
        {"train:0", "train:1"},
        config,
        CellStore(tmp_path / "screen"),
        SimpleNamespace(check=lambda: None),
    )
    selected = runner.recruit(*args)
    assert len(selected) == 3 and len({r["base_image_id"] for r in selected}) == 3
    assert len(calls) == 6 and not {x[0] for x in calls} & {"train:0", "train:1"}
    assert all(
        {p for i, p in calls if i == row["base_image_id"]} == set(config["prompts"])
        for row in selected
    )
    assert runner.recruit(*args) == selected and len(calls) == 6


def test_recruitment_never_extends_screening_to_make_up_shortfall(monkeypatch, tmp_path):
    annotations = [SimpleNamespace(identity=f"train:{i}") for i in range(10)]
    monkeypatch.setattr(
        runner,
        "screen_pair",
        lambda r, p, a, prompt: {
            "base_image_id": a.identity,
            "prompt_id": prompt,
            "eligible": False,
        },
    )
    store = CellStore(tmp_path / "screen")
    assert not runner.recruit(
        None,
        tmp_path,
        annotations,
        set(),
        {
            "seed": 17,
            "prompts": ["closed_v1", "closed_v2"],
            "max_screen_images": 4,
            "replication_images": 24,
        },
        store,
        SimpleNamespace(check=lambda: None),
    )
    assert len(store.rows()) == 8


def selection_row(layer, image, recovered=False, gain=0):
    return {
        "site": {"layer": layer},
        "base_image_id": image,
        "lamp_reported": recovered,
        "margin_gain": gain,
        "status": "completed",
    }


def test_selection_prioritizes_images_then_image_fraction_then_margin_then_lowest_block():
    rows = [
        selection_row(0, "a", True),
        selection_row(0, "a", True),
        selection_row(0, "b"),
        selection_row(7, "a", True),
        selection_row(7, "a"),
        selection_row(7, "b", True),
        selection_row(11, "a", False, 100),
        selection_row(11, "b", False, 100),
    ]
    assert runner.select_early(rows, [0, 7, 11])["selected_early_layer"] == 7
    rows = [
        selection_row(0, "a", True),
        selection_row(0, "a"),
        selection_row(0, "b"),
        selection_row(7, "a", True),
        selection_row(7, "a", True),
        selection_row(7, "b"),
    ]
    assert runner.select_early(rows, [0, 7])["selected_early_layer"] == 7
    rows = [selection_row(layer, "a", False, 2 if layer == 11 else 1) for layer in (0, 7, 11)]
    assert runner.select_early(rows, [0, 7, 11])["selected_early_layer"] == 11
    assert (
        runner.select_early([selection_row(layer, "a") for layer in (7, 0)], [0, 7])[
            "selected_early_layer"
        ]
        == 0
    )


def test_config_layer_changes_actual_block_and_generated_positions_are_untouched():
    class Add(nn.Module):
        def forward(self, hidden):
            return hidden + 1

    blocks = nn.ModuleList([Add() for _ in range(20)])
    hidden = torch.zeros(1, 7, 3, dtype=torch.bfloat16)
    for layer in (0, 7, 11, 19):
        site = RestorationSite(layer, "prefix", tuple(range(4)), 4)
        with restoration_hooks(
            blocks, [site], clean_states={layer: torch.zeros(4, 3, dtype=torch.bfloat16)}
        ) as trace:
            result = hidden.clone()
            for block in blocks:
                result = block(result)
        assert result[0, 0, 0] == 19 - layer
        assert torch.equal(result[:, 4:], torch.full_like(result[:, 4:], 20))
        assert (
            trace.calls[0]["layer"] == layer and trace.calls[0]["generated_positions_checked"] == 3
        )
        assert trace.max_unselected_error == 0
        assert all(not b._forward_hooks for b in blocks)
    with pytest.raises(ValueError, match="dtype"):
        with restoration_hooks(
            blocks, [replace(site, layer=7)], clean_states={7: torch.zeros(4, 3)}
        ):
            blocks[7](hidden)
    assert all(not b._forward_hooks for b in blocks)


class CharacterTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


def test_token_boundaries_separate_label_and_formatting_with_exact_total():
    text = '{"labels":["lamp broken"]}'
    base = {
        "text": text,
        "token_ids": [ord(c) for c in text],
        "token_log_likelihoods": [-1.0] * len(text),
        "log_likelihood": -float(len(text)),
    }
    changed = {**base, "token_log_likelihoods": [0.0] * len(text), "log_likelihood": 0.0}
    result = runner.token_partition(CharacterTokenizer(), base, changed)
    assert result["available"] and result["gain_nats"]["damage_label"] == 11
    assert sum(result["gain_nats"].values()) == len(text)

    class Invalid:
        def decode(self, ids, **kwargs):
            return "unreconstructable"

    assert not runner.token_partition(Invalid(), base, changed)["available"]


def measured(image, prompt, recovered, gain=0, parsed=True):
    return {
        "base_image_id": image,
        "prompt_id": prompt,
        "condition": "D:0:prefix",
        "stage": "D",
        "site": {"layer": 0, "scope": "prefix"},
        "status": "completed",
        "lamp_reported": recovered and parsed,
        "margin_gain": gain,
        "annotated_ll_gain": gain,
        "next_token_kl_gain": 0.0,
        "next_token": {"max_abs_logit_error": 0.0},
        "clean_report_margin_gain": gain,
        "clean_report_ll_gain": gain,
        "prefill_trace": {"max_state_error": 0.0, "calls": [{"actual_edit_norms": [1.0]}]},
        "generation": {"parse_success": parsed, "generated_text": "PRIVATE_ANSWER"},
        "other_labels_added": [],
        "other_labels_removed": [],
        "token_diagnostics": {
            family: {"available": False}
            for family in (
                "annotated",
                "annotated_without_lamp",
                "clean_report",
                "clean_report_without_lamp",
            )
        },
    }


def test_report_uses_image_denominators_medians_keeps_format_failures_and_marks_missing(tmp_path):
    rows = [
        measured("train:a", "closed_v1", True),
        measured("train:a", "closed_v2", False),
        measured("train:b", "closed_v1", True, 3, parsed=False),
    ]
    cohorts = {
        "development": [
            {"base_image_id": r["base_image_id"], "prompt_id": r["prompt_id"]} for r in rows
        ]
    }
    table = aggregate(rows, cohorts, {})
    r = table[0]
    assert r["restored_pairs"] == 1 and r["eligible_pairs"] == 3 and r["original_images"] == 2
    assert r["recovery_fraction"] == {"mean": 0.25, "median": 0.25}
    assert r["margin_gain"] == {"mean": 1.5, "median": 1.5} and r["parse_failures"] == 1
    missing = aggregate(rows[:2], cohorts, {})[0]
    assert missing["incomplete_pairs"] == 1 and missing["recovery_fraction"]["mean"] is None
    run = tmp_path / "run"
    (run / "cells").mkdir(parents=True)
    for i, row in enumerate(rows):
        (run / "cells" / f"{i}.json").write_text(json.dumps(row))
    (run / "selected.json").write_text(json.dumps(cohorts))
    (run / "protocol.json").write_text(
        json.dumps(
            {
                "config": {"study": runner.STUDY},
                "code": {},
                "config_sha256": "a" * 64,
                "predecessor_source_sha256": "b" * 64,
                "excluded_original_images": [],
            }
        )
    )
    result = build_report(run, tmp_path / "report")
    safe = (tmp_path / "report/aggregate.json").read_text()
    assert not result["run_completed"] and "PRIVATE_ANSWER" not in safe and "train:a" not in safe
    assert (tmp_path / "report/earlier-prefix-recovery.png").is_file()
    assert (tmp_path / "report/earlier-prefix-scores.svg").is_file()
