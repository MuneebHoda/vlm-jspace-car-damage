"""Unit tests for Stage 3b's pure neuron-set-extraction logic."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from members.alex_wu.experiments.stage3b_cross_class_ablation import (
    extract_neuron_sets,
    load_existing_results,
    renormalize_over_classes,
    resolve_layers,
    resolve_results_dir,
)


def test_extract_neuron_sets_returns_stable_and_control_neurons() -> None:
    summary = {
        "crack": {
            "10": {"stable_neurons": [1, 2, 3], "control_neurons": [4, 5, 6]},
        }
    }
    stable, control = extract_neuron_sets(summary, "crack", 10)
    assert stable == [1, 2, 3]
    assert control == [4, 5, 6]


def test_extract_neuron_sets_returns_empty_lists_for_missing_class() -> None:
    stable, control = extract_neuron_sets({}, "crack", 10)
    assert stable == []
    assert control == []


def test_extract_neuron_sets_returns_empty_lists_when_stable_neurons_was_empty() -> None:
    summary = {"crack": {"10": {"stable_neurons": [], "control_neurons": []}}}
    stable, control = extract_neuron_sets(summary, "crack", 10)
    assert stable == []
    assert control == []


def test_renormalize_over_classes_matches_manual_softmax_over_the_subset() -> None:
    # A full "vocabulary" of 5 logits; token ids 1 and 3 are the "classes".
    # Renormalizing over just those two must match log_softmax computed on
    # the 2-element subset directly, not on the full 5-element vector.
    logits = torch.tensor([10.0, 1.0, 10.0, 2.0, 10.0])
    result = renormalize_over_classes(logits, [1, 3])
    expected = torch.log_softmax(torch.tensor([1.0, 2.0]), dim=-1)
    assert torch.allclose(result, expected)


def test_renormalize_over_classes_sums_to_one_in_probability_space() -> None:
    logits = torch.tensor([5.0, -3.0, 0.5, 7.0])
    result = renormalize_over_classes(logits, [0, 1, 2, 3])
    assert torch.allclose(result.exp().sum(), torch.tensor(1.0), atol=1e-6)


def test_resolve_results_dir_uses_the_default_when_env_var_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STAGE3_RESULTS_DIR", raising=False)
    default = Path("/some/repo/results")
    assert resolve_results_dir(default) == default


def test_resolve_results_dir_uses_the_env_var_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A real Colab disconnect recycles the whole VM, wiping the default
    # local-disk results dir entirely -- not just an in-process crash,
    # which partial-saving to local disk alone cannot survive. Pointing
    # this at a mounted Google Drive path is what actually survives that.
    monkeypatch.setenv("STAGE3_RESULTS_DIR", "/content/drive/MyDrive/stage3-results")
    default = Path("/some/repo/results")
    assert resolve_results_dir(default) == Path("/content/drive/MyDrive/stage3-results")


def test_resolve_layers_uses_the_default_when_env_var_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STAGE3B_LAYERS", raising=False)
    assert resolve_layers([4, 10, 16, 22, 28, 34]) == [4, 10, 16, 22, 28, 34]


def test_resolve_layers_parses_a_comma_separated_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Resuming after a disconnect: layers 4/10/16/22 already finished and
    # were downloaded from the console log, so only 28 and 34 need to run
    # -- without this, a resume would have to redo all 6 layers from
    # scratch, including the ones already safely in hand.
    monkeypatch.setenv("STAGE3B_LAYERS", "28,34")
    assert resolve_layers([4, 10, 16, 22, 28, 34]) == [28, 34]


def test_load_existing_results_returns_empty_dict_when_file_missing(tmp_path: Path) -> None:
    assert load_existing_results(tmp_path / "does-not-exist.json") == {}


def test_load_existing_results_returns_the_parsed_file_when_present(tmp_path: Path) -> None:
    # A resumed run (e.g. STAGE3B_LAYERS=28,34 after layers 4/10/16/22
    # already finished) must merge into whatever's already at the output
    # path, not overwrite it with only the newly-run layers.
    existing = tmp_path / "stage3b-cross-class-ablation-summary.json"
    existing.write_text('{"4": {"crack": "placeholder"}}')
    assert load_existing_results(existing) == {"4": {"crack": "placeholder"}}
