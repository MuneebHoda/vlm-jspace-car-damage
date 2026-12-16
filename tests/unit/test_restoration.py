from __future__ import annotations

import inspect
from pathlib import Path

from vlm_jspace.data.cardd import CardDImage
from vlm_jspace.jspace import nonnegative_gradient_pursuit
from vlm_jspace.restoration import load_restoration_config, summarize_evaluation

ROOT = Path(__file__).resolve().parents[2]


def test_frozen_config_has_balanced_disjoint_development_quotas() -> None:
    config = load_restoration_config(ROOT / "configs" / "jspace-restoration.toml")

    assert len(config.calibration_ids) == 12
    assert len(config.evaluation_ids) == 24
    assert len(config.training_smoke_ids) == 6
    assert set(config.calibration_ids).isdisjoint(config.evaluation_ids)
    assert config.cumulative_checkpoints == (1, 4, 8, 16, 25)
    assert config.public_dict()["dataset"]["test_split_used"] is False  # type: ignore[index]


def test_decomposition_api_cannot_receive_ground_truth_labels() -> None:
    parameters = inspect.signature(nonnegative_gradient_pursuit).parameters
    assert "label" not in parameters
    assert "ground_truth" not in parameters


def test_evaluation_denominator_keeps_failures_invalid_and_missing() -> None:
    images = (_image(1, "dent"), _image(2, "scratch"))
    records = [
        _row(1, "clean", correct=True),
        _row(2, "clean", correct=True),
        _row(1, "degraded", correct=False),
        _row(2, "degraded", correct=True),
        _row(1, "jspace", correct=True),
        _row(2, "jspace", correct=False, status="failed"),
        _row(1, "ordinary_logit_lens", correct=False, valid=False),
    ]

    summary = summarize_evaluation(records, images, (101, 202, 303))
    jspace = summary["conditions"]["jspace"]  # type: ignore[index]
    ordinary = summary["conditions"]["ordinary_logit_lens"]  # type: ignore[index]

    assert jspace["correct"] == 1 and jspace["denominator"] == 2
    assert jspace["corrected"] == 1 and jspace["broken"] == 1 and jspace["net"] == 0
    assert jspace["failed"] == 1 and jspace["missing"] == 0
    assert ordinary["invalid"] == 1 and ordinary["missing"] == 1


def _image(image_id: int, label: str) -> CardDImage:
    return CardDImage(
        image_id=image_id,
        split="validation",
        relative_path=Path(f"CarDD_COCO/val2017/{image_id:06d}.jpg"),
        width=10,
        height=10,
        labels=(label,),  # type: ignore[arg-type]
        regions=(),
        eligible=True,
        exclusion_reasons=(),
    )


def _row(
    image_id: int,
    condition: str,
    *,
    correct: bool,
    status: str = "completed",
    valid: bool = True,
) -> dict[str, object]:
    return {
        "stage": "evaluation",
        "image_identity": f"validation:{image_id}",
        "condition": condition,
        "random_seed": None,
        "status": status,
        "output_valid": valid,
        "correct": correct,
    }
