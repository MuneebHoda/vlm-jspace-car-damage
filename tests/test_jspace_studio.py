import json

import pytest

pytest.importorskip("fastapi")

from tool.tabs.jspace_explorer import evidence  # noqa: E402


def test_studio_keeps_study_denominators_and_measured_layers():
    data = evidence.published()
    study = data["study"]
    assert (study["photos"], study["pairs"]) == (200, 400)
    assert (study["eligible_photos"], study["eligible_pairs"]) == (42, 53)
    assert [row["restored"] for row in study["methods"].values()] == [41, 33, 14, 14, 1]
    assert study["methods"]["svd_k25"]["energy"] == pytest.approx(0.495299)
    assert study["methods"]["random_k25"]["energy"] is None
    assert sorted({row["layer"] for row in data["readouts"]}) == [0, 4, 7, 11, 15, 19, 22, 26]


def test_studio_rejects_cross_checkpoint_replays_and_supports_missing_local_data(
    tmp_path, monkeypatch
):
    path = tmp_path / "replay.json"
    monkeypatch.setenv("JSPACE_STUDIO_REPLAY", str(path))
    assert evidence.replay() == {"cases": [], "reference": None}
    path.write_text(json.dumps({"version": 1, "revision": "3b"}))
    with pytest.raises(ValueError, match="pinned"):
        evidence.replay()


def test_studio_searches_real_token_ids_and_pieces(monkeypatch):
    monkeypatch.delenv("JSPACE_STUDIO_DICTIONARY", raising=False)
    monkeypatch.delenv("JSPACE_STUDIO_TOKENIZER_SNAPSHOT", raising=False)
    result = evidence.dictionary_search("  LAMP ", None)
    assert result["full"] is False
    assert result["entries"][0]["piece"] == " lamp"
    assert evidence.dictionary_search("27962", None)["entries"][0]["id"] == 27962
    assert "coordinates" not in evidence.dictionary_search("", 27962)["entries"][0]


def test_studio_coordinate_selection_keeps_original_indices_and_signs(monkeypatch):
    torch = pytest.importorskip("torch")
    dictionary = torch.tensor([[0.25, -0.75] + [0.01] * 12])
    monkeypatch.setenv("JSPACE_STUDIO_DICTIONARY", "fixture.pt")
    monkeypatch.setenv("JSPACE_STUDIO_TOKENIZER_SNAPSHOT", "fixture")
    monkeypatch.setattr(
        evidence, "saved_dictionary", lambda *_: (dictionary, {7: {"piece": " test", "row": 0}})
    )
    entry = evidence.dictionary_search("", 7)["entries"][0]
    assert entry["coordinates"][:2] == [[1, -0.75], [0, 0.25]]
    assert "row" not in entry
