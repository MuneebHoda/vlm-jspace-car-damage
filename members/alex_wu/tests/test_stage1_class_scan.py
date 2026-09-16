"""Unit tests for the Stage 1 class-scan pure-logic pieces."""

from __future__ import annotations

import pytest

from members.alex_wu.experiments.stage1_class_scan import first_emergence_layer


def test_first_emergence_layer_returns_earliest_top1_layer() -> None:
    scores = {
        "5": {"crack": 1.0, "dent": 2.0},
        "10": {"crack": 3.0, "dent": 2.0},
        "20": {"crack": 4.0, "dent": 1.0},
    }
    assert first_emergence_layer(scores, "crack") == 10


def test_first_emergence_layer_returns_none_when_never_top1() -> None:
    scores = {
        "5": {"crack": 1.0, "dent": 2.0},
        "10": {"crack": 1.5, "dent": 2.0},
    }
    assert first_emergence_layer(scores, "crack") is None


def test_first_emergence_layer_respects_top_k() -> None:
    scores = {
        "5": {"crack": 2.0, "dent": 3.0, "scratch": 1.0},
        "10": {"crack": 3.5, "dent": 3.0, "scratch": 1.0},
    }
    assert first_emergence_layer(scores, "crack", top_k=1) == 10
    assert first_emergence_layer(scores, "crack", top_k=2) == 5


def test_first_emergence_layer_sorts_by_numeric_layer_not_string() -> None:
    scores = {
        "20": {"crack": 5.0, "dent": 1.0},
        "9": {"crack": 1.0, "dent": 5.0},
        "100": {"crack": 4.0, "dent": 1.0},
    }
    # String-sorted order would be "100", "20", "9" -- numeric order is 9, 20, 100.
    # crack first reaches top1 at layer 20, not the string-earliest "100".
    assert first_emergence_layer(scores, "crack") == 20


def test_first_emergence_layer_raises_when_word_missing_from_a_layer() -> None:
    scores = {
        "5": {"crack": 1.0, "dent": 2.0},
        "10": {"dent": 2.0},
    }
    with pytest.raises(ValueError, match="missing"):
        first_emergence_layer(scores, "crack")
