import asyncio
import json

import pytest

pytest.importorskip("fastapi")

from tool.tabs.jspace_explorer import evidence  # noqa: E402
from tool.tabs.jspace_explorer import router as studio  # noqa: E402


@pytest.mark.parametrize(
    "client_host,base_url,has_photo,should_serve",
    [
        ("127.0.0.1", "http://localhost", True, True),
        ("::1", "http://[::1]", True, True),
        ("127.0.0.1", "http://127.0.0.1", False, False),
        ("192.0.2.10", "http://localhost", True, False),
        ("127.0.0.1", "http://studio.example", True, False),
    ],
)
def test_presentation_photo_requires_local_client_host_and_file(
    tmp_path, monkeypatch, client_host, base_url, has_photo, should_serve
):
    from fastapi import FastAPI

    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr(studio, "ROOT", tmp_path)
    photo = {"source": "test photograph", "image": "fixture", "bounds": [10, 20, 30, 40]}
    if has_photo:
        path = tmp_path / "runs/jspace-studio/presentation-photo.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(photo))

    app = FastAPI()
    app.include_router(studio.router)

    async def get_photo():
        transport = httpx.ASGITransport(app=app, client=(client_host, 50000))
        async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
            return await client.get("/api/presentation-photo")

    response = asyncio.run(get_photo())
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "private, no-store"
    assert response.json() == (photo if should_serve else None)


def test_studio_keeps_study_denominators_and_measured_layers():
    data = evidence.published()
    study = data["study"]
    assert (study["photos"], study["pairs"]) == (200, 400)
    assert (study["eligible_photos"], study["eligible_pairs"]) == (42, 53)
    assert [row["restored"] for row in study["methods"].values()] == [41, 33, 14, 14, 1]
    assert study["methods"]["svd_k25"]["energy"] == pytest.approx(0.495299)
    assert study["methods"]["random_k25"]["energy"] is None
    assert sorted({row["layer"] for row in data["readouts"]}) == [0, 4, 7, 11, 15, 19, 22, 26]


def test_showcase_uses_saved_study_counts_with_the_correct_denominators():
    showcase = evidence.showcase()
    assert showcase["a3"] == {
        "photos": 24,
        "eligible": 34,
        "recovered": {"image": 29, "non_image": 0},
    }
    assert showcase["a5"] == {
        "photos": 24,
        "eligible": 40,
        "lamp": 34,
        "outside": 3,
        "fraction": pytest.approx(0.2000053583676269),
    }
    mask = showcase["mask_matched"]
    assert mask["n_images"] == 134
    assert mask["delta"] == pytest.approx(-0.22201492537313433)
    assert mask["interval"] == pytest.approx([-0.2966417910447761, -0.14738805970149255])
    a10 = showcase["a10"]
    assert (a10["pairs"], a10["eligible"]) == (400, 53)
    assert [r["recovered"] for r in a10["natural"]] == [1, 33]
    assert [r["recovered"] for r in a10["matched"]] == [14, 18]
    assert [r["reported"] for r in a10["matched"]] == [165, 160]
    assert a10["interval"] == [-0.015, 0.04]

    a11 = showcase["a11"]
    assert a11["target_reports"] == 6 and a11["wrong_reports"] == 5
    assert a11["pairs"] == 16 and a11["photos"] == 8
    assert a11["interval"] == [-0.1875, 0.3125]

    a12 = showcase["a12"]
    assert (a12["photos"], a12["valid_omissions"], a12["annotated_omissions"]) == (405, 391, 64)
    assert (a12["recoveries"], a12["annotation_negative_additions"]) == (47, 11)
    assert [row["auroc"] for row in a12["readouts"]] == pytest.approx(
        [0.9767, 0.4290, 0.6105, 0.5000], abs=0.0001
    )
    assert [row["average_precision"] for row in a12["readouts"]] == pytest.approx(
        [0.9074, 0.1497, 0.2513, 0.1637], abs=0.0001
    )
    assert a12["metrics"]["micro_f1"] == pytest.approx([0.6798, 0.7263], abs=0.0001)
    assert a12["metrics"]["lamp_precision"] == pytest.approx([13 / 14, 60 / 72])
    assert a12["metrics"]["lamp_recall"] == pytest.approx([13 / 77, 60 / 77])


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


def test_dictionary_comparison_is_full_width_and_has_provenance(monkeypatch):
    torch = pytest.importorskip("torch")
    rows = torch.zeros(2, 3584)
    rows[0, :16] = 1
    rows[1, 8:24] = -1
    monkeypatch.setenv("JSPACE_STUDIO_DICTIONARY", "fixture.pt")
    monkeypatch.setenv("JSPACE_STUDIO_TOKENIZER_SNAPSHOT", "fixture")
    monkeypatch.setattr(
        evidence,
        "saved_dictionary",
        lambda *_: (
            rows,
            {
                7: {"piece": " first", "row": 0},
                9: {"piece": " second", "row": 1},
            },
        ),
    )
    result = evidence.dictionary_compare(7, 9)
    assert result["cosine"] == pytest.approx(-0.5)
    assert result["provenance"]["width"] == 3584
    assert result["provenance"]["source_block"] == 0
    assert result["provenance"]["revision"] == evidence.REVISION
    assert any(a == 1 and b == -1 for _, a, b, _, _ in result["coordinates"])
    monkeypatch.delenv("JSPACE_STUDIO_DICTIONARY")
    assert evidence.dictionary_compare(7, 9) == {"full": False}
