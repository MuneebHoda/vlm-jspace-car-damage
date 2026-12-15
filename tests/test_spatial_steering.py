"""A11 synthetic CPU checks; no weights, dataset photographs, cloud or inference."""

import inspect
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image
from test_spatial import prepared
from torch import nn

import vlm_jspace.spatial_steering as study
from vlm_jspace.checkpoints import PINNED_QWEN_7B
from vlm_jspace.compact import bf16_source
from vlm_jspace.data.cardd import CardDImage, Region
from vlm_jspace.followup_sparse import tensor_material_sha256
from vlm_jspace.models.restoration import restoration_hooks
from vlm_jspace.models.spatial import region_site, select_controls
from vlm_jspace.reusable import application as a7_application
from vlm_jspace.reusable import controls

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prototype():
    vector = torch.randn(3584, generator=torch.Generator().manual_seed(17)).double()
    return {
        "direction": vector,
        "direction_sha256": tensor_material_sha256(vector),
        "training_images": [f"train:fit{i}" for i in range(16)],
        "model_id": PINNED_QWEN_7B.model_id,
        "model_revision": PINNED_QWEN_7B.model_revision,
        "processor_revision": PINNED_QWEN_7B.processor_revision,
        "source_layer": 0,
        "training_norm_per_token": study.FROZEN["training_norm_per_token"],
        "k": 25,
        "spatial_policy": "all_image_no_annotation_at_inference",
        "direction_source": "training_only_mean_delta_projected_svd",
        "deployment_validated": False,
    }


def mapping(rows=4, cols=6, target=(1, 2, 8), *, shift=1, damage=None):
    fractions = [float(i in target) for i in range(rows * cols)]
    return {
        "verified": True,
        "base_image_id": "train:positive",
        "merged_grid_rc": [rows, cols],
        "image_positions": list(range(shift, shift + rows * cols)),
        "target_overlap_fractions": fractions,
        "damage_overlap_fractions": fractions if damage is None else damage,
        "annotation_overlap_fractions": {"lamp broken": fractions},
    }


def cohort():
    return {
        "photographs": [
            {
                "base_image_id": f"train:{s}{i}",
                "image_sha256": f"hash{s}{i}",
                "labels": ["lamp broken"] if s == "positive" else ["dent"],
                "stratum": s,
            }
            for i in range(8)
            for s in ("positive", "negative")
        ]
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("layer", 1),
        ("prototype_k", 26),
        ("conditions", ["baseline"]),
        ("norm_relative_tolerance", 0.01),
        ("negative_shape", "resize"),
        ("annotation_overlapping_controls", "drop"),
        ("seed", True),
        ("test_split_used", True),
        ("training_norm_per_token", 1),
        ("execution_budget_seconds", 7200),
    ],
)
def test_frozen_design_and_config(tmp_path, field, value):
    assert (
        study.load_config(ROOT / "configs/experiment-a11-spatial-selectivity-v1.json")
        == study.FROZEN
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**study.FROZEN, field: value}))
    with pytest.raises(ValueError, match="frozen"):
        study.load_config(path)


def test_cohort_pairing_preserves_stratum_order_and_entire_inventory():
    value = cohort()
    pairs = study.cohort_pairs(value)
    assert pairs == {f"train:negative{i}": f"train:positive{i}" for i in range(8)}
    cells = study.inventory(value)
    assert len(cells) == len({tuple(r.values()) for r in cells}) == 192
    assert {r["condition"] for r in cells} == set(study.CONDITIONS)
    # No responsiveness, successful-output or geometry fields enter this inventory.
    for entry in value["photographs"]:
        entry.update(output="invalid", native_restoration_success=False, unavailable=True)
    assert study.inventory(value) == cells
    value["photographs"][0]["base_image_id"] = "test:1"
    with pytest.raises(ValueError, match="TRAIN"):
        study.cohort_pairs(value)


def test_positive_exact_a5_selection_and_prompt_specific_positions():
    raw = mapping()
    result = study.spatial_supports(raw, stratum="positive", identity="image-hash")
    reference = select_controls(
        raw["image_positions"],
        4,
        6,
        raw["target_overlap_fractions"],
        raw["damage_overlap_fractions"],
        identity="image-hash",
    )
    assert result["positions"]["target_region_prototype"] == reference["positions"]["lamp_region"]
    assert (
        result["positions"]["wrong_region_prototype"] == reference["positions"]["spatial_control"]
    )
    assert len(result["target_grid_indices"]) == len(result["wrong_grid_indices"]) == 3
    assert set(result["target_grid_indices"]).isdisjoint(result["wrong_grid_indices"])
    assert result["wrong_region_annotation_negative"]
    shifted = study.spatial_supports(mapping(shift=12), stratum="positive", identity="image-hash")
    assert shifted["target_grid_indices"] == result["target_grid_indices"]
    assert shifted["wrong_grid_indices"] == result["wrong_grid_indices"]
    assert shifted["positions"]["target_region_prototype"] == [
        p + 11 for p in result["positions"]["target_region_prototype"]
    ]


def test_negative_exact_integer_offsets_output_blind_and_deterministic():
    positive = study.spatial_supports(mapping(), stratum="positive", identity="p")
    negative = mapping(5, 8, (), damage=[0.0] * 40)
    negative["base_image_id"] = "train:negative"
    args = {"stratum": "negative", "identity": "negativehash", "paired_positive": positive}
    a = study.spatial_supports(negative, **args)
    assert a == study.spatial_supports(negative, **args)
    assert a["target_footprint_offsets_rc"] == positive["target_footprint_offsets_rc"]
    assert len(a["target_grid_indices"]) == len(a["wrong_grid_indices"]) == 3
    assert set(a["target_grid_indices"]).isdisjoint(a["wrong_grid_indices"])
    # Fake saved answers can never affect selected locations.
    b = study.spatial_supports({**negative, "model_output": "lamp broken"}, **args)
    assert a["positions"] == b["positions"]
    assert not {"outputs", "answers", "baseline_state"} & set(
        inspect.signature(study.spatial_supports).parameters
    )
    with pytest.raises(TypeError):
        study.spatial_supports(negative, **args, outputs=["lamp broken"])


def test_annotation_contaminated_controls_retained_and_flagged():
    result = study.spatial_supports(
        mapping(3, 3, (0,), damage=[1.0] * 9), stratum="positive", identity="p"
    )
    assert result["condition_status"]["wrong_region_prototype"] == "available"
    assert not result["wrong_region_annotation_negative"]
    assert result["overlap_by_condition"]["wrong_region_prototype"]["all_damage"] == 1


@pytest.mark.parametrize("target", [(), tuple(range(6))])
def test_positive_empty_and_impossible_controls_preserved(target):
    result = study.spatial_supports(mapping(2, 3, target), stratum="positive", identity="p")
    assert result["positions"]["all_image_prototype"] == list(range(1, 7))
    assert result["condition_status"]["wrong_region_prototype"] == "unavailable"
    assert result["positions"]["wrong_region_prototype"] == []
    assert bool(result["positions"]["target_region_prototype"]) == bool(target)


def test_negative_unfit_and_missing_positive_footprints_have_no_size_fallback():
    for target in ((0, 4), ()):
        positive = study.spatial_supports(mapping(2, 5, target), stratum="positive", identity="p")
        negative = study.spatial_supports(
            mapping(2, 2, ()), stratum="negative", identity="n", paired_positive=positive
        )
        assert set(negative["unavailable"]) == {
            "target_region_prototype",
            "wrong_region_prototype",
            "target_region_random",
        }
        assert negative["positions"]["target_region_prototype"] == []
    with pytest.raises(ValueError, match="paired positive"):
        study.spatial_supports(mapping(), stratum="negative", identity="n")


@pytest.mark.parametrize(
    "field,value",
    [
        ("verified", False),
        ("merged_grid_rc", [True, 24]),
        ("image_positions", [1] * 24),
        ("damage_overlap_fractions", [float("nan")] * 24),
    ],
)
def test_unverified_or_malformed_geometry_rejected(field, value):
    with pytest.raises(ValueError):
        study.spatial_supports({**mapping(), field: value}, stratum="positive", identity="p")


def test_exact_all_image_a7_parity_and_original_regional_magnitude(prototype):
    p = prepared()
    state = torch.randn(10, 3584, generator=torch.Generator().manual_seed(9)).bfloat16()
    reference, reference_meta = a7_application(
        state, p, prototype=prototype, evaluation_image="train:evaluation"
    )
    source, meta = study.application(
        state,
        p,
        prototype=prototype,
        evaluation_image="train:evaluation",
        condition="all_image_prototype",
    )
    assert torch.equal(source, reference)
    assert all(meta[k] == v for k, v in reference_meta.items())
    for condition, positions in (
        ("target_region_prototype", [1, 2]),
        ("wrong_region_prototype", [4, 5]),
    ):
        local, measured = study.application(
            state,
            p,
            prototype=prototype,
            evaluation_image="train:evaluation",
            condition=condition,
            positions=positions,
        )
        actual = float((local[positions].double() - state[positions].double()).norm())
        assert measured["requested_norm"] == prototype["training_norm_per_token"] * math.sqrt(2)
        assert measured["applied_bf16_edit_norm"] == pytest.approx(actual)
        assert measured["norm_match_valid"] and measured["norm_relative_error"] <= 0.001
        scaled = measured["scale"] * prototype["direction"].double().expand(2, -1)
        assert measured["pre_rounding_scaled_edit_norm"] == pytest.approx(float(scaled.norm()))
        assert measured["bf16_rounding_l2"] == pytest.approx(
            float((local[positions].double() - state[positions].double() - scaled).norm())
        )


def test_random_matches_achieved_target_norm_and_rng_is_unchanged(prototype):
    p = prepared()
    state = torch.ones(10, 3584).bfloat16()
    _, target = study.application(
        state,
        p,
        prototype=prototype,
        evaluation_image="train:evaluation",
        condition="target_region_prototype",
        positions=[2, 3],
    )
    rng = torch.random.get_rng_state().clone()
    sources = []
    for _ in range(2):
        source, matched = study.application(
            state,
            p,
            prototype=prototype,
            evaluation_image="train:evaluation",
            condition="target_region_random",
            positions=[2, 3],
            norm_target=target["applied_bf16_edit_norm"],
        )
        assert matched["random_control_seed"] == 1
        assert matched["norm_target"] == target["applied_bf16_edit_norm"]
        assert matched["norm_match_valid"]
        expected, _ = bf16_source(
            state,
            [2, 3],
            controls()["random_1"].double().expand(2, -1),
            norm_target=target["applied_bf16_edit_norm"],
        )
        assert torch.equal(source, expected)
        sources.append(source)
    assert torch.equal(sources[0], sources[1])
    assert torch.equal(rng, torch.random.get_rng_state())


def test_sham_parity_hook_scope_and_generated_coordinates(prototype):
    p = prepared()
    state = torch.arange(10 * 3584).reshape(10, 3584).bfloat16() / 1000
    for condition in ("baseline", "sham"):
        source, measured = study.application(
            state, p, prototype=prototype, evaluation_image="train:evaluation", condition=condition
        )
        assert torch.equal(source, state) and measured["applied_bf16_edit_norm"] == 0
    source, _ = study.application(
        state,
        p,
        prototype=prototype,
        evaluation_image="train:evaluation",
        condition="target_region_prototype",
        positions=[2, 3],
    )
    block = nn.Identity()
    for length in (10, 13):
        original = torch.cat((state, torch.zeros(length - 10, 3584).bfloat16())).unsqueeze(0)
        with restoration_hooks(
            [block], [region_site(p, [2, 3])], clean_states={0: source}
        ) as trace:
            actual = block(original.clone())
        outside = [i for i in range(length) if i not in (2, 3)]
        assert torch.equal(actual[:, outside], original[:, outside])
        assert torch.equal(actual[:, [2, 3]], source[[2, 3]].unsqueeze(0))
        assert trace.max_unselected_error == trace.max_state_error == 0
        assert trace.calls[0]["generated_positions_checked"] == length - 10


def test_unrepresentable_norm_is_returned_as_failed_attempt_not_relaxed(prototype):
    state = torch.full((10, 3584), 1e20, dtype=torch.bfloat16)
    source, measured = study.application(
        state,
        prepared(),
        prototype=prototype,
        evaluation_image="train:evaluation",
        condition="target_region_prototype",
        positions=[2],
    )
    assert torch.equal(source, state)
    assert measured["norm_relative_error"] == 1
    assert measured["norm_match_valid"] is False
    assert measured["applied_bf16_edit_norm"] == 0


def test_native_bf16_overflow_rejected(prototype):
    huge = torch.full((3584,), 3e38, dtype=torch.float64)
    changed = {**prototype, "direction": huge, "direction_sha256": tensor_material_sha256(huge)}
    with pytest.raises(ValueError, match="overflow"):
        study.application(
            torch.full((10, 3584), 3e38, dtype=torch.bfloat16),
            prepared(),
            prototype=changed,
            evaluation_image="train:evaluation",
            condition="target_region_prototype",
            positions=[2],
        )


@pytest.mark.parametrize("positions", [[0], [8], [], [2, 2], [3, 2], [10]])
def test_local_scope_rejects_nonimage_and_noncanonical_support(prototype, positions):
    with pytest.raises(ValueError):
        study.application(
            torch.zeros(10, 3584).bfloat16(),
            prepared(),
            prototype=prototype,
            evaluation_image="train:evaluation",
            condition="target_region_prototype",
            positions=positions,
        )


def test_application_rejects_evaluation_strength_override_split_and_bad_random(prototype):
    state = torch.zeros(10, 3584).bfloat16()
    base = dict(
        prototype=prototype,
        evaluation_image="train:evaluation",
        condition="target_region_prototype",
        positions=[2],
    )
    for overrides in (
        {"norm_target": 100},
        {"evaluation_image": "test:1"},
        {"evaluation_image": "train:fit1"},
        {"condition": "unknown"},
        {"condition": "target_region_random"},
        {"condition": "target_region_random", "norm_target": 0},
    ):
        with pytest.raises(ValueError):
            study.application(state, prepared(), **(base | overrides))
    bad = dict(prototype)
    bad["direction"] = torch.zeros(3584).double()
    bad["direction_sha256"] = tensor_material_sha256(bad["direction"])
    with pytest.raises(ValueError):
        study.application(state, prepared(), **(base | {"prototype": bad}))
    with pytest.raises(ValueError, match="BF16"):
        study.application(state.float(), prepared(), **base)
    with pytest.raises(ValueError, match="BF16"):
        study.application(state * float("nan"), prepared(), **base)


def test_geometry_dispatch_uses_union_masks_and_never_test_split(monkeypatch):
    region = Region(1, 1, "dent", (0, 0, 10, 10), 100, ((0, 0, 10, 0, 10, 10, 0, 10),), False, {})
    annotation = CardDImage(3, "train", Path("synthetic"), 101, 79, ("dent",), (region,), True, ())
    positive = study.spatial_supports(mapping(), stratum="positive", identity="positive")
    seen = []

    def fake_map(processor, item, image, target, damage, *, identity, seed):
        seen.append((target.histogram()[255], damage.histogram()[255], target.size))
        return mapping()

    monkeypatch.setattr(study, "map_regions", fake_map)
    result = study.annotation_geometry(
        annotation,
        prepared(),
        object(),
        Image.new("RGB", (101, 79)),
        image_sha256="a" * 64,
        paired_positive_support=positive,
    )
    assert seen == [(0, 121, (101, 79))]
    assert result["stratum"] == "negative" and result["base_image_id"] == "train:3"
    assert set(result["annotation_overlap_fractions"]) == {
        "dent",
        "scratch",
        "crack",
        "glass shatter",
        "lamp broken",
        "tire flat",
    }
    with pytest.raises(ValueError, match="TRAIN"):
        study.annotation_geometry(
            replace(annotation, split="test"),
            prepared(),
            object(),
            Image.new("RGB", (101, 79)),
            image_sha256="a" * 64,
            paired_positive_support=positive,
        )
    assert len(seen) == 1
