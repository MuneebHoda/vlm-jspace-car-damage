"""Paired steering configuration, record summaries, and runner CLI."""

from __future__ import annotations

import argparse
import json
import os
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from .checkpoints import PINNED_QWEN_3B
from .data.cardd import EXPECTED_DAMAGE_CLASSES, DamageClass

DEMO_SCHEMA_VERSION = 1
PROMPT = (
    "Inspect the vehicle image and choose exactly one visible damage category from: "
    "dent, scratch, crack, glass shatter, lamp broken, tire flat. "
    "Respond with exactly one category name and nothing else."
)
SourcePosition = Literal["final_user", "pre_generation"]


class DemoError(ValueError):
    """Raised for invalid demo configuration or artifacts."""


@dataclass(frozen=True)
class DemoConfig:
    model_id: str
    model_revision: str
    device: Literal["cuda", "cpu"]
    dtype: Literal["bfloat16", "float16", "float32"]
    split: Literal["validation"]
    image_ids: tuple[int, ...]
    layers: tuple[int, ...]
    source_position: SourcePosition
    score_position: Literal["pre_generation"]
    strength: float
    random_seeds: tuple[int, ...]
    max_new_tokens: int
    image_min_pixels: int
    image_max_pixels: int
    run_seed: int
    artifact_root: Path

    def public_dict(self) -> dict[str, object]:
        return {
            "demo_schema_version": DEMO_SCHEMA_VERSION,
            "synthetic": False,
            "evidence_scope": "exploratory local-gradient activation-steering pilot",
            "model": {
                "id": self.model_id,
                "revision": self.model_revision,
                "device": self.device,
                "dtype": self.dtype,
            },
            "dataset": {
                "split": self.split,
                "image_ids": list(self.image_ids),
                "sample_selection": "validation image IDs frozen in config before model outcomes",
                "target_rule": "even index: first annotated label; odd index: first absent label",
            },
            "preprocessing": {
                "image_min_pixels": self.image_min_pixels,
                "image_max_pixels": self.image_max_pixels,
            },
            "experiment": {
                "layers": list(self.layers),
                "source_position": self.source_position,
                "score_position": self.score_position,
                "intervention": "h' = h + strength * unit(local proxy-token gradient)",
                "scope": "one post-block layer and one fixed prompt token",
                "generation_cache": "disabled; full prefix recomputed and fixed position reapplied",
                "strength_l2": self.strength,
                "random_seeds": list(self.random_seeds),
                "prompt": PROMPT,
                "prediction_protocol": "single-label forced choice; not a multilabel benchmark",
                "direction_type": "local gradient of a single proxy token; not a fitted J-Lens",
            },
            "decoding": {
                "do_sample": False,
                "num_beams": 1,
                "use_cache": False,
                "max_new_tokens": self.max_new_tokens,
            },
            "run": {"seed": self.run_seed},
        }


def load_demo_config(path: str | Path, *, environ: Mapping[str, str] | None = None) -> DemoConfig:
    try:
        with Path(path).open("rb") as file:
            raw = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise DemoError(f"cannot read demo config: {exc}") from exc
    _only(raw, {"model", "dataset", "preprocessing", "experiment", "run"}, "top level")
    model = _table(raw, "model")
    dataset = _table(raw, "dataset")
    preprocessing = _table(raw, "preprocessing")
    experiment = _table(raw, "experiment")
    run = _table(raw, "run")
    _only(model, {"id", "revision", "device", "dtype"}, "model")
    _only(dataset, {"split", "image_ids"}, "dataset")
    _only(preprocessing, {"image_min_pixels", "image_max_pixels"}, "preprocessing")
    _only(
        experiment,
        {
            "layers",
            "source_position",
            "score_position",
            "strength",
            "random_seeds",
            "max_new_tokens",
        },
        "experiment",
    )
    _only(run, {"seed", "artifact_root"}, "run")

    model_id = _string(model, "id")
    revision = _string(model, "revision")
    if (model_id, revision) != (PINNED_QWEN_3B.model_id, PINNED_QWEN_3B.model_revision):
        raise DemoError("demo config must use the repository's pinned Qwen2.5-VL-3B checkpoint")
    device = _string(model, "device")
    dtype = _string(model, "dtype")
    split = _string(dataset, "split")
    source_position = _string(experiment, "source_position")
    score_position = _string(experiment, "score_position")
    if device not in {"cuda", "cpu"}:
        raise DemoError("model.device must be cuda or cpu")
    if dtype not in {"bfloat16", "float16", "float32"}:
        raise DemoError("model.dtype must be bfloat16, float16, or float32")
    if (device == "cpu") != (dtype == "float32"):
        raise DemoError("CPU requires float32; CUDA requires bfloat16 or float16")
    if split != "validation":
        raise DemoError("the development demo is restricted to the validation split")
    if source_position not in {"final_user", "pre_generation"}:
        raise DemoError("experiment.source_position must be final_user or pre_generation")
    if score_position != "pre_generation":
        raise DemoError("experiment.score_position must be pre_generation")

    image_ids = _integers(dataset, "image_ids")
    layers = _integers(experiment, "layers")
    random_seeds = _integers(experiment, "random_seeds")
    if (
        not image_ids
        or len(set(image_ids)) != len(image_ids)
        or any(value <= 0 for value in image_ids)
    ):
        raise DemoError("dataset.image_ids must be unique positive integers")
    if not layers or len(set(layers)) != len(layers) or any(value < 0 for value in layers):
        raise DemoError("experiment.layers must be unique non-negative integers")
    if (
        len(random_seeds) != 3
        or len(set(random_seeds)) != 3
        or any(value < 0 for value in random_seeds)
    ):
        raise DemoError("experiment.random_seeds must contain exactly three unique seeds")
    strength = experiment.get("strength")
    max_new_tokens = experiment.get("max_new_tokens")
    seed = run.get("seed")
    image_min_pixels = preprocessing.get("image_min_pixels")
    image_max_pixels = preprocessing.get("image_max_pixels")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or strength <= 0:
        raise DemoError("experiment.strength must be positive")
    if not _positive_int(max_new_tokens):
        raise DemoError("experiment.max_new_tokens must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise DemoError("run.seed must be a non-negative integer")
    if not _positive_int(image_min_pixels) or not _positive_int(image_max_pixels):
        raise DemoError("preprocessing pixel limits must be positive integers")
    min_pixels = cast(int, image_min_pixels)
    max_pixels = cast(int, image_max_pixels)
    if min_pixels > max_pixels:
        raise DemoError("preprocessing.image_min_pixels must not exceed image_max_pixels")
    environment = os.environ if environ is None else environ
    artifact_value = environment.get("VLM_JSPACE_ARTIFACT_ROOT", run.get("artifact_root"))
    if not isinstance(artifact_value, str) or not artifact_value.strip():
        raise DemoError("run.artifact_root must be a non-empty path")
    return DemoConfig(
        model_id=model_id,
        model_revision=revision,
        device=cast(Literal["cuda", "cpu"], device),
        dtype=cast(Literal["bfloat16", "float16", "float32"], dtype),
        split="validation",
        image_ids=image_ids,
        layers=layers,
        source_position=cast(SourcePosition, source_position),
        score_position="pre_generation",
        strength=float(strength),
        random_seeds=random_seeds,
        max_new_tokens=cast(int, max_new_tokens),
        image_min_pixels=min_pixels,
        image_max_pixels=max_pixels,
        run_seed=seed,
        artifact_root=Path(artifact_value).expanduser(),
    )


def parse_canonical_label(text: str) -> DamageClass | None:
    """Accept exactly one canonical label; blends and commentary remain invalid."""
    normalized = " ".join(text.strip().casefold().split())
    return normalized if normalized in EXPECTED_DAMAGE_CLASSES else None


def select_target(labels: Sequence[DamageClass], sample_index: int) -> tuple[DamageClass, str]:
    """Deterministically alternate target-present and target-absent cases."""
    if sample_index % 2 == 0 and labels:
        return labels[0], "present"
    absent = next((label for label in EXPECTED_DAMAGE_CLASSES if label not in labels), None)
    if absent is None:
        raise DemoError("cannot select a target-absent label for an image containing all classes")
    return absent, "absent"


def summarize_records(records: Sequence[Mapping[str, object]]) -> dict[str, Any]:
    conditions: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    condition_summaries: dict[str, Counter[str]] = {}
    comparisons = 0
    images: set[str] = set()
    for record in records:
        image = record.get("image_identity")
        condition = record.get("condition")
        if not isinstance(image, str) or not isinstance(condition, str):
            raise DemoError("demo record is missing image_identity or condition")
        images.add(image)
        conditions[condition] += 1
        summary = condition_summaries.setdefault(condition, Counter())
        summary["records"] += 1
        presence = record.get("target_presence")
        if presence in {"present", "absent"}:
            summary[f"target_{presence}_records"] += 1
            if record.get("target_hit") is True:
                summary[f"target_{presence}_hits"] += 1
        if record.get("status") == "not_run":
            outcomes["not_run"] += 1
            summary["not_run"] += 1
        elif record.get("error") is not None:
            outcomes["failed"] += 1
            summary["failed"] += 1
        elif record.get("output_valid") is not True:
            outcomes["invalid"] += 1
            summary["invalid"] += 1
        else:
            summary["valid"] += 1
            if record.get("target_hit") is True:
                summary["target_hits"] += 1
            if condition != "baseline":
                if record.get("prediction_changed") is True:
                    outcomes["changed"] += 1
                else:
                    outcomes["unchanged"] += 1
        if condition != "baseline":
            comparisons += 1
    per_condition = {
        condition: {
            key: values[key]
            for key in (
                "records",
                "valid",
                "invalid",
                "failed",
                "not_run",
                "target_hits",
                "target_present_records",
                "target_present_hits",
                "target_absent_records",
                "target_absent_hits",
            )
        }
        for condition, values in sorted(condition_summaries.items())
    }
    random_summary = per_condition.get("random", {})
    return {
        "sample_count": len(images),
        "record_count": len(records),
        "comparison_count": comparisons,
        "condition_counts": dict(sorted(conditions.items())),
        "outcome_counts": {
            key: outcomes[key] for key in ("changed", "unchanged", "invalid", "failed", "not_run")
        },
        "condition_summaries": per_condition,
        "random_pooled": {
            "records": random_summary.get("records", 0),
            "target_hits": random_summary.get("target_hits", 0),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the bounded steering experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="generate paired GPU experiment artifacts")
    run.add_argument("--config", type=Path, default=Path("configs/demo-pilot.toml"))
    run.add_argument("--limit", type=int, choices=range(1, 11), default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_demo_config(args.config)
        from .steering import run_experiment

        command = [
            "python",
            "-m",
            "vlm_jspace.steering_demo",
            "run",
            "--config",
            str(args.config),
        ]
        if args.limit is not None:
            command.extend(("--limit", str(args.limit)))
        run_id = run_experiment(config, limit=args.limit, command=command)
        print(json.dumps({"run_id": run_id, "artifact_root": str(config.artifact_root)}))
        return 0
    except ValueError as exc:
        parser.error(str(exc))
    return 2


def _table(root: Mapping[str, object], name: str) -> dict[str, object]:
    value = root.get(name)
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise DemoError(f"{name} must be a TOML table")
    return cast(dict[str, object], value)


def _only(table: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(table.keys() - allowed)
    if unknown:
        raise DemoError(f"unknown {name} key(s): {', '.join(unknown)}")


def _string(table: Mapping[str, object], key: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DemoError(f"{key} must be a non-empty string")
    return value


def _integers(table: Mapping[str, object], key: str) -> tuple[int, ...]:
    value = table.get(key)
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise DemoError(f"{key} must be an integer array")
    return tuple(value)


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


if __name__ == "__main__":
    raise SystemExit(main())
