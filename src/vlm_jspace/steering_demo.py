"""Paired steering runner CLI and CPU-only recorded-result viewer."""

from __future__ import annotations

import argparse
import html
import json
import os
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from .artifacts import RunManifest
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


@dataclass(frozen=True)
class RecordedRun:
    run_dir: Path
    manifest: RunManifest
    records: tuple[dict[str, Any], ...]
    summary: dict[str, Any]

    @property
    def case_keys(self) -> tuple[str, ...]:
        images = sorted({str(record["image_identity"]) for record in self.records})
        keys: list[str] = []
        for image in images:
            layers = sorted(
                {
                    int(record["layer"])
                    for record in self.records
                    if record.get("image_identity") == image and record.get("layer") is not None
                }
            )
            keys.extend(
                (f"{image} · layer {layer}" for layer in layers),
            )
            if not layers:
                keys.append(f"{image} · baseline only")
        return tuple(keys)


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


def load_recorded_runs(artifact_root: str | Path) -> tuple[RecordedRun, ...]:
    root = Path(artifact_root).expanduser()
    if not root.is_dir():
        return ()
    loaded: list[RecordedRun] = []
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        try:
            manifest = RunManifest.from_dict(_read_json(run_dir / "manifest.json"))
            if manifest.status not in {
                "running",
                "completed",
                "failed",
                "interrupted",
            } or manifest.run_kind in {
                "synthetic_test",
                "engineering_smoke",
            }:
                continue
            if manifest.config.get("synthetic") is not False:
                continue
            if manifest.config.get("demo_schema_version") != DEMO_SCHEMA_VERSION:
                continue
            records = tuple(_read_jsonl(run_dir / "predictions.jsonl"))
            summary = summarize_records(records)
            metrics = _read_json(run_dir / "metrics.json")
            if not isinstance(metrics, dict) or metrics.get("summary") != summary:
                raise DemoError(f"saved metrics disagree with records in {run_dir.name}")
            loaded.append(RecordedRun(run_dir, manifest, records, summary))
        except (DemoError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return tuple(sorted(loaded, key=lambda run: run.manifest.created_at_utc, reverse=True))


def render_case(
    run: RecordedRun, case_key: str, *, cardd_root: str | Path | None
) -> tuple[str | None, str, str, list[list[object]], str, dict[str, object]]:
    if case_key.endswith(" · baseline only"):
        image_identity = case_key.removesuffix(" · baseline only")
        layer = None
    else:
        try:
            image_identity, layer_text = case_key.rsplit(" · layer ", 1)
            layer = int(layer_text)
        except (ValueError, AttributeError) as exc:
            raise DemoError("invalid recorded case selection") from exc
    rows = [
        record
        for record in run.records
        if record.get("image_identity") == image_identity
        and (
            record.get("condition") == "baseline"
            or (layer is not None and record.get("layer") == layer)
        )
    ]
    if not rows:
        raise DemoError("recorded case is missing")
    baseline = next((row for row in rows if row.get("condition") == "baseline"), rows[0])
    labels = baseline.get("annotated_labels", [])
    target = next((row.get("target_label") for row in rows if row.get("layer") == layer), None)
    setup = next((row for row in rows if row.get("layer") == layer), baseline)
    image_path = _authorized_image_path(cardd_root, baseline.get("image_relative_path"))
    labels_text = (
        ", ".join(str(value) for value in labels) if isinstance(labels, list) else "unknown"
    )
    labels_markdown = f"**Annotated damage labels:** {html.escape(labels_text)}"
    setup_markdown = (
        f"**Target:** {html.escape(str(target))}  \n"
        f"**Layer:** {layer if layer is not None else 'not reached'}"
        f"{' (zero-indexed post-block residual)' if layer is not None else ''}  \n"
        f"**Activation source:** {html.escape(str(setup.get('source_position_name')))} "
        f"at token {setup.get('source_position_index')}  \n"
        f"**Scoring position:** {html.escape(str(setup.get('score_position_name')))} "
        f"at token {setup.get('score_position_index')}  \n"
        f"**Strength:** {setup.get('strength_l2')} L2 units"
    )
    condition_order = {"baseline": 0, "no_op": 1, "targeted": 2, "random": 3}
    table = []
    for row in sorted(
        rows,
        key=lambda item: (
            condition_order.get(str(item.get("condition")), 9),
            item.get("random_seed") or -1,
        ),
    ):
        table.append(
            [
                row.get("condition"),
                row.get("random_seed"),
                row.get("raw_response"),
                row.get("parsed_label"),
                row.get("output_valid"),
                row.get("target_hit"),
                row.get("actual_delta_l2"),
                row.get("target_continuation_log_likelihood"),
                row.get("total_seconds"),
                row.get("error"),
            ]
        )
    summary = run.summary
    summary_rows = [
        "| Condition | Records | Valid | Present hits | Absent hits | Invalid | Failed | Not run |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, values in summary["condition_summaries"].items():
        summary_rows.append(
            f"| {condition} | {values['records']} | {values['valid']} | "
            f"{values['target_present_hits']}/{values['target_present_records']} | "
            f"{values['target_absent_hits']}/{values['target_absent_records']} | "
            f"{values['invalid']} | {values['failed']} | {values['not_run']} |"
        )
    pilot_markdown = (
        f"### Recorded pilot summary — {run.manifest.status}\n"
        f"{summary['sample_count']} images · {summary['record_count']} records  \n"
        + "\n".join(summary_rows)
        + f"\n\nChanged: {summary['outcome_counts']['changed']} · "
        f"Unchanged: {summary['outcome_counts']['unchanged']} · "
        f"Invalid: {summary['outcome_counts']['invalid']} · "
        f"Failed: {summary['outcome_counts']['failed']} · "
        f"Not run: {summary['outcome_counts']['not_run']}"
    )
    provenance = {
        "run_id": run.manifest.run_id,
        "evidence_scope": run.manifest.config.get("evidence_scope"),
        "model": run.manifest.resources.model_id,
        "model_revision": run.manifest.resources.model_revision,
        "git_commit": run.manifest.code.git_commit,
        "git_dirty": run.manifest.code.git_dirty,
        "run_status": run.manifest.status,
        "diagnostic": run.manifest.diagnostic,
        "sample_count": summary["sample_count"],
        "configuration": run.manifest.config,
    }
    return image_path, labels_markdown, setup_markdown, table, pilot_markdown, provenance


def build_replay_app(artifact_root: str | Path, *, cardd_root: str | Path | None = None) -> Any:
    """Build the viewer without importing torch, transformers, or loading a model."""
    import gradio as gr

    runs = load_recorded_runs(artifact_root)
    title = "Vehicle Damage: Baseline and Exploratory Activation Steering"
    if not runs:
        with gr.Blocks(title=title, analytics_enabled=False) as empty:
            gr.Markdown(f"# {title}\n\n**Recorded results.**")
            gr.Markdown(
                "No real terminal demo records were found. Run an experiment and copy its "
                "artifact directory here. Synthetic fixtures are intentionally hidden."
            )
        return empty

    by_id = {run.manifest.run_id: run for run in runs}
    first_run = runs[0]
    first_case = first_run.case_keys[0]
    initial = render_case(first_run, first_case, cardd_root=cardd_root)

    def choose_run(
        run_id: str,
    ) -> tuple[dict[str, object], str | None, str, str, list[list[object]], str, dict[str, object]]:
        run = by_id[run_id]
        case = run.case_keys[0]
        values = render_case(run, case, cardd_root=cardd_root)
        return gr.update(choices=run.case_keys, value=case), *values

    def choose_case(
        run_id: str, case: str
    ) -> tuple[str | None, str, str, list[list[object]], str, dict[str, object]]:
        return render_case(by_id[run_id], case, cardd_root=cardd_root)

    headers = [
        "Condition",
        "Random seed",
        "Raw response",
        "Parsed label",
        "Valid",
        "Target hit",
        "Actual Δ L2",
        "Target continuation log-likelihood",
        "Latency (s)",
        "Error",
    ]
    with gr.Blocks(title=title, analytics_enabled=False) as app:
        gr.Markdown(
            f"# {title}\n\n**Recorded results.** No model weights are loaded in replay mode."
        )
        with gr.Row():
            run_input = gr.Dropdown(
                choices=tuple(by_id), value=first_run.manifest.run_id, label="Recorded run"
            )
            case_input = gr.Dropdown(
                choices=first_run.case_keys, value=first_case, label="Image / layer"
            )
        with gr.Row():
            image_output = gr.Image(
                value=initial[0], label="Authorized local image", interactive=False
            )
            with gr.Column():
                labels_output = gr.Markdown(initial[1])
                setup_output = gr.Markdown(initial[2])
        comparison_output = gr.Dataframe(
            value=initial[3],
            headers=headers,
            interactive=False,
            wrap=True,
            label="Paired comparison",
        )
        summary_output = gr.Markdown(initial[4])
        provenance_output = gr.JSON(value=initial[5], label="Run provenance")
        case_outputs = [
            image_output,
            labels_output,
            setup_output,
            comparison_output,
            summary_output,
            provenance_output,
        ]
        run_input.change(
            choose_run,
            inputs=[run_input],
            outputs=[case_input, *case_outputs],
        )
        case_input.change(choose_case, inputs=[run_input, case_input], outputs=case_outputs)
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run or replay the bounded steering demo")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="generate paired GPU experiment artifacts")
    run.add_argument("--config", type=Path, default=Path("configs/demo-pilot.toml"))
    run.add_argument("--limit", type=int, choices=range(1, 11), default=None)
    replay = commands.add_parser("replay", help="view saved results without loading a model")
    replay.add_argument("--artifacts", type=Path, default=Path("runs/demo"))
    replay.add_argument("--cardd-root", type=Path)
    replay.add_argument("--port", type=int, default=7860)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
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
        cardd_root = args.cardd_root or os.environ.get("CARDD_ROOT")
        app = build_replay_app(args.artifacts, cardd_root=cardd_root)
        app.launch(
            server_name="127.0.0.1",
            server_port=args.port,
            share=False,
            show_error=True,
            enable_monitoring=False,
        )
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


def _read_json(path: Path) -> object:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            value = json.loads(line)
            if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
                raise DemoError("prediction JSONL entries must be objects")
            records.append(cast(dict[str, Any], value))
    if not records:
        raise DemoError("prediction JSONL must not be empty")
    return records


def _authorized_image_path(cardd_root: str | Path | None, relative: object) -> str | None:
    if cardd_root is None or not isinstance(relative, str):
        return None
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    root = Path(cardd_root).expanduser().resolve()
    resolved = (root / candidate).resolve()
    return str(resolved) if resolved.is_file() and resolved.is_relative_to(root) else None


if __name__ == "__main__":
    raise SystemExit(main())
