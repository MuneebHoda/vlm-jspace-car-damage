"""Package completed measurements as a private offline viewer and briefing."""
# ruff: noqa: E501 -- HTML/CSS and presentation copy preserve readable literal lines.

from __future__ import annotations

import argparse
import gzip
import html
import importlib
import json
import math
import re
import shutil
import subprocess
import textwrap
import threading
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, atomic_write_text, redact_sensitive, stable_hash
from .data.cardd import EXPECTED_DAMAGE_CLASSES
from .data.manifest import _inside_git_worktree

_PRIVATE_KEYS = {
    "image",
    "image_bytes",
    "raw_image",
    "compact_activations",
    "residuals",
    "pixel_values",
    "password",
    "secret",
    "token",
    "authorization",
    "api_key",
}
_PATH_TEXT = re.compile(r"(?<![\w])/(?:[\w.-]+/)+[^\s\"<>]*|\b[A-Za-z]:\\[^\s\"]*")
_ENGINEERING_STAGES = {"smoke", "pilot", "benchmark"}


def sanitize_record(value: Any) -> Any:
    """Remove local paths, credentials and image/tensor bytes from JSON exports."""
    if isinstance(value, Mapping):
        return {
            str(key): sanitize_record(item)
            for key, item in value.items()
            if str(key).lower() not in _PRIVATE_KEYS
            and not str(key).lower().endswith(("_path", "_root", "_file", "_bytes"))
            and str(key).lower() not in {"path", "file", "dataset_root", "hf_home"}
            and not isinstance(item, bytes)
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_record(item) for item in value if not isinstance(item, bytes)]
    if isinstance(value, str):
        return _PATH_TEXT.sub("<redacted-path>", redact_sensitive(value))
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return None


def load_completed_runs(root: str | Path) -> list[dict[str, Any]]:
    """Read only terminal completed RunStore runs; incomplete cells are never plotted."""
    result: list[dict[str, Any]] = []
    paths = sorted(Path(root).glob("*/manifest.json"))
    manifests = {path.parent.name: json.loads(path.read_text()) for path in paths}
    for path in paths:
        manifest = manifests[path.parent.name]
        if manifest.get("status") != "completed":
            continue
        run: dict[str, Any] = {
            "manifest": manifest,
            "metrics": {},
            "records": [],
            "timings": [],
            "readout_source_rows": 0,
            "readout_selected_rows": 0,
        }
        metrics_path = path.parent / "metrics.json"
        if metrics_path.is_file():
            run["metrics"] = json.loads(metrics_path.read_text())
        run["source_stages"] = run["metrics"].get("source_stages") or sorted(
            {
                str(manifests[parent].get("config", {}).get("stage", "unknown"))
                for parent in manifest.get("parent_run_ids", [])
                if parent in manifests
            }
        )
        best_checkpoint = max(
            (int(group.get("lens_prompts", 0)) for group in run["metrics"].get("groups", [])),
            default=0,
        )
        timings_path = path.parent / "timings.jsonl"
        if timings_path.is_file():
            run["timings"] = [
                json.loads(line) for line in timings_path.read_text().splitlines() if line.strip()
            ]
        for filename in ("predictions.jsonl", "readouts.jsonl", "perturbations.jsonl"):
            records_path = path.parent / filename
            if filename == "readouts.jsonl" and not records_path.is_file():
                records_path = records_path.with_suffix(".jsonl.gz")
            if records_path.is_file():
                opener = gzip.open if records_path.suffix == ".gz" else open
                with opener(records_path, "rt", encoding="utf-8") as stream:
                    lines = stream
                    for line in lines:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if filename == "readouts.jsonl":
                            run["readout_source_rows"] += 1
                            if (
                                row.get("split") != "validation"
                                or row.get("condition") != "original"
                                or (
                                    row.get("method") == "jacobian"
                                    and int(row.get("lens_prompts", 0)) != best_checkpoint
                                )
                            ):
                                continue
                            run["readout_selected_rows"] += 1
                        if row.get("split") == "test":
                            continue
                        row.setdefault("run_id", manifest["run_id"])
                        source_config = manifests.get(row.get("source_run_id"), {}).get(
                            "config", {}
                        )
                        row.setdefault(
                            "experiment_stage",
                            row.get("source_stage")
                            or source_config.get("stage")
                            or manifest.get("config", {}).get("stage"),
                        )
                        row.setdefault(
                            "model_revision", manifest.get("resources", {}).get("model_revision")
                        )
                        if manifest.get("config", {}).get("stage") == "perturb" and row.get(
                            "conditions"
                        ):
                            for measured in row.pop("conditions"):
                                run["records"].append(
                                    {
                                        **row,
                                        "image_condition": row.get("condition"),
                                        **measured,
                                        "record_type": "perturbations",
                                    }
                                )
                        else:
                            row["record_type"] = filename.removesuffix(".jsonl")
                            run["records"].append(row)
        result.append(run)
    return result


def completion_inventory(root: str | Path) -> list[dict[str, Any]]:
    result = []
    for path in sorted(Path(root).glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        metrics_path = path.parent / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        result.append(
            sanitize_record(
                {
                    "run_id": manifest.get("run_id"),
                    "status": manifest.get("status"),
                    "run_kind": manifest.get("run_kind"),
                    "config": manifest.get("config"),
                    "model_revision": manifest.get("resources", {}).get("model_revision"),
                    "lens_hash": manifest.get("resources", {}).get("lens_hash"),
                    "diagnostic": manifest.get("diagnostic"),
                    "completed_checkpoints": metrics.get("checkpoints", []),
                    "all_requested_complete": metrics.get("all_requested_complete"),
                    "stop_reason": metrics.get("stop_reason"),
                }
            )
        )
    return result


def _caption(rows: Sequence[Mapping[str, Any]], lens: bool = False) -> str:
    n = len({row.get("base_image_id", row.get("image_id")) for row in rows})
    split = ",".join(sorted({str(row.get("split", "unspecified")) for row in rows}))
    revision = ",".join(sorted({str(row.get("model_revision", "unknown")) for row in rows}))
    caption = f"N={n} base images; split={split}; model revision={revision}"
    if lens:
        caption += "; lens=" + ",".join(
            sorted(
                {str(row.get("lens_hash", row.get("lens_checkpoint", "ordinary"))) for row in rows}
            )
        )
    if any(row.get("experiment_stage") in _ENGINEERING_STAGES for row in rows):
        caption += "; engineering debug / throughput only"
    else:
        caption += "; exploratory" if split == "train" else "; preliminary validation"
    return caption


def _save_figure(fig: Any, output: Path, name: str, caption: str) -> str:
    fig.text(0.03, 0.015, textwrap.fill(caption, 140), fontsize=7, color="#34495e")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(output / f"{name}.png", dpi=170)
    fig.savefig(output / f"{name}.pdf")
    return f"{name}.png"


def create_figures(runs: Sequence[Mapping[str, Any]], output: Path) -> list[str]:
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")

    files: list[str] = []
    predictions = [
        row for run in runs for row in run["records"] if row["record_type"] == "predictions"
    ]
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        groups[
            (
                row["run_id"],
                str(row.get("split")),
                str(row.get("prompt_id")),
                str(row.get("condition", "original")),
            )
        ].append(row)
    ordered_groups = sorted(groups, key=lambda key: (key[1] != "validation", -len(groups[key])))
    for index, (run_id, split, prompt, condition) in enumerate(ordered_groups):
        rows = groups[(run_id, split, prompt, condition)]
        if condition != "original" or split not in {"train", "validation"}:
            continue
        from .experiments import multilabel_metrics

        metrics = multilabel_metrics(rows)
        classes = metrics["per_class"]
        fig, ax = plt.subplots(figsize=(10, 5))
        names = ["Parse success", "Micro P", "Micro R", "Micro F1", "Macro F1", "Exact-set"]
        values = [
            metrics["parse_success_rate"],
            metrics["micro_precision"],
            metrics["micro_recall"],
            metrics["micro_f1"],
            metrics["macro_f1"],
            metrics["exact_set_accuracy"],
        ]
        ax.bar(names, values, color="#167d9a")
        ax.set(ylim=(0, 1), ylabel="Proportion", title=f"CarDD behavioral baseline - {prompt}")
        ax.tick_params(axis="x", rotation=12)
        for number, value in enumerate(values):
            ax.text(number, min(value + 0.02, 0.97), f"{value:.3f}", ha="center")
        files.append(_save_figure(fig, output, f"behavior-{index}", _caption(rows)))
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(
            EXPECTED_DAMAGE_CLASSES,
            [classes[label]["f1"] for label in EXPECTED_DAMAGE_CLASSES],
            color="#167d9a",
        )
        ax.set(ylim=(0, 1), ylabel="F1", title=f"CarDD multilabel baseline - {prompt}")
        ax.tick_params(axis="x", rotation=15)
        for bar, label in zip(bars, EXPECTED_DAMAGE_CLASSES, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"support={classes[label]['support']}",
                ha="center",
                fontsize=8,
            )
        files.append(_save_figure(fig, output, f"baseline-{index}", _caption(rows)))
        plt.close(fig)
        buckets: dict[str, list[dict[str, Any]]] = {"1 label": [], "2 labels": [], "3+ labels": []}
        for row in rows:
            count = len(row.get("true_labels", []))
            buckets["1 label" if count <= 1 else "2 labels" if count == 2 else "3+ labels"].append(
                row
            )
        fig, ax = plt.subplots(figsize=(9, 4.5))
        names = [name for name, pool in buckets.items() if pool]
        ax.bar(
            names,
            [
                sum(bool(row.get("exact_set_correct")) for row in buckets[name])
                / len(buckets[name])
                for name in names
            ],
            color="#d97b34",
        )
        ax.set(
            ylim=(0, 1),
            ylabel="Exact-set accuracy",
            title=f"Single-label and multilabel behavior - {prompt}",
        )
        for number, name in enumerate(names):
            ax.text(number, 0.95, f"N={len(buckets[name])}", ha="center")
        files.append(_save_figure(fig, output, f"multilabel-{index}", _caption(rows)))
        plt.close(fig)
    controls = [row for row in predictions if row.get("condition") in {"blank", "shuffled"}]
    if controls:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        blank = [row for row in controls if row.get("condition") == "blank"]
        shuffled = [row for row in controls if row.get("condition") == "shuffled"]
        if blank:
            values = [
                sum(bool(row.get("predicted_labels")) for row in blank) / len(blank),
                sum(
                    not bool(row.get("predicted_labels")) and bool(row.get("parse_success"))
                    for row in blank
                )
                / len(blank),
                sum(not bool(row.get("parse_success")) for row in blank) / len(blank),
            ]
            axes[0].bar(
                ["Unsupported\ndamage claim", "Parsed\nabstention", "Parse\nfailure"],
                values,
                color="#b8554b",
            )
        axes[0].set(ylim=(0, 1), title="Blank-image behavior", ylabel="Cell proportion")
        if shuffled:
            values = [
                sum(bool(row.get("exact_set_correct")) for row in shuffled) / len(shuffled),
                sum(bool(row.get("retained_replaced_labels")) for row in shuffled) / len(shuffled),
                sum(not bool(row.get("parse_success")) for row in shuffled) / len(shuffled),
            ]
            axes[1].bar(
                [
                    "Displayed-image\nexact-set accuracy",
                    "Any replaced\nlabel retained",
                    "Parse\nfailure",
                ],
                values,
                color="#167d9a",
            )
        axes[1].set(ylim=(0, 1), title="Shuffled-image behavior")
        files.append(_save_figure(fig, output, "grounding", _caption(controls)))
        plt.close(fig)
    readouts = [row for run in runs for row in run["records"] if row["record_type"] == "readouts"]
    plotting_readouts = [
        row
        for row in readouts
        if row.get("condition") == "original"
        and row.get("experiment_stage") not in _ENGINEERING_STAGES
    ]
    if plotting_readouts:
        preferred_protocol = (
            "label_free"
            if any(row.get("protocol") == "label_free" for row in plotting_readouts)
            else "closed_set"
        )
        plotting_readouts = [
            row for row in plotting_readouts if row.get("protocol") == preferred_protocol
        ]
        preferred_prompt = min(str(row.get("prompt_id")) for row in plotting_readouts)
        best_checkpoint = max(int(row.get("lens_prompts", 0)) for row in plotting_readouts)
        plotting_readouts = [
            row
            for row in plotting_readouts
            if str(row.get("prompt_id")) == preferred_prompt
            and (
                row.get("method") == "ordinary"
                or int(row.get("lens_prompts", 0)) == best_checkpoint
            )
        ]
    points: dict[tuple[str, str, str], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in plotting_readouts:
        if row.get("rank") is not None and row.get("layer") is not None and row.get("is_positive"):
            points[
                (
                    str(row.get("method", "unknown")),
                    str(row.get("position", "unknown")),
                    str(row.get("lens_hash", "ordinary")),
                )
            ][int(row["layer"])].append(float(row["rank"]))
    if points:
        fig, ax = plt.subplots(figsize=(10, 5))
        for (method, position, lens), layers in points.items():
            xs = sorted(layers)
            ax.plot(
                xs,
                [sum(layers[x]) / len(layers[x]) for x in xs],
                marker="o",
                label=f"{method} / {position} / {lens[:8]}",
            )
        ax.set(
            xlabel="Decoder source layer",
            ylabel="Mean frozen concept rank",
            title="Ordinary and Jacobian concept readouts",
        )
        ax.legend(fontsize=7)
        files.append(
            _save_figure(fig, output, "readout-rank", _caption(plotting_readouts, lens=True))
        )
        plt.close(fig)
    perturbations = [
        row for run in runs for row in run["records"] if row["record_type"] == "perturbations"
    ]
    usable = [
        row
        for row in perturbations
        if row.get("strength") is not None and row.get("max_abs_logit_change") is not None
    ]
    if usable:
        fig, ax = plt.subplots(figsize=(10, 5))
        for control in sorted(
            {str(row.get("condition", row.get("intervention", "unknown"))) for row in usable}
        ):
            rows = [
                row
                for row in usable
                if str(row.get("condition", row.get("intervention", "unknown"))) == control
            ]
            ax.scatter(
                [row["strength"] for row in rows],
                [row["max_abs_logit_change"] for row in rows],
                alpha=0.5,
                label=control,
            )
        ax.set(
            xlabel="Requested perturbation strength",
            ylabel="Maximum absolute logit change",
            title="Raw perturbation sensitivity diagnostics",
        )
        ax.legend(fontsize=8)
        random = [row for row in usable if row.get("condition") == "random"]
        matched = sum(row.get("usable_for_beyond_random_sensitivity") is True for row in random)
        caption = _caption(usable, lens=True)
        if random:
            caption += (
                f"; BF16 norm-matched random controls eligible={matched}/{len(random)}; "
                "raw controls retained; no beyond-random contrast"
            )
        files.append(_save_figure(fig, output, "perturbations", caption))
        plt.close(fig)
    for number, run in enumerate(runs):
        if run.get("timings"):
            timings = run["timings"]
            fig, ax = plt.subplots(figsize=(10, 5))
            cumulative = []
            total = 0.0
            for row in timings:
                total += row["seconds"]
                cumulative.append(total)
            ax.plot([row["n_prompts"] for row in timings], cumulative, marker="o", color="#167d9a")
            ax.set(
                xlabel="Completed fitting prompts",
                ylabel="Measured fitting seconds",
                title="Full-width Jacobian lens fitting cost",
            )
            caption = (
                f"N={len(timings)} completed prompts; split=generic WikiText-103 corpus; model revision={run['manifest']['resources']['model_revision']}; lens checkpoints="
                + ",".join(str(cp["sha256"]) for cp in run["metrics"].get("checkpoints", []))
            )
            files.append(_save_figure(fig, output, f"fitting-cost-{number}", caption))
            plt.close(fig)
    files.extend(_readout_figures(runs, readouts, output, plt))
    return files


def _readout_figures(
    runs: Sequence[Mapping[str, Any]], rows: list[dict[str, Any]], output: Path, plt: Any
) -> list[str]:
    """Plot precomputed class/layer metrics without pooling incompatible protocols."""
    files: list[str] = []
    for number, run in enumerate(runs):
        if run.get("source_stages") and set(run["source_stages"]).issubset(_ENGINEERING_STAGES):
            continue
        all_metrics = run["metrics"].get("groups", [])
        preferred_protocol = (
            "label_free"
            if any(metric.get("protocol") == "label_free" for metric in all_metrics)
            else "closed_set"
        )
        primary_metrics = [
            metric
            for metric in all_metrics
            if metric.get("condition") == "original"
            and metric.get("split") == "validation"
            and metric.get("protocol") == preferred_protocol
            and metric.get("position") == "pre_generation"
        ]
        primary_prompt = min(
            (str(metric.get("prompt_id")) for metric in primary_metrics), default=""
        )
        best_checkpoint = max(
            (int(metric.get("lens_prompts", 0)) for metric in primary_metrics), default=0
        )
        grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for metric in primary_metrics:
            if str(metric.get("prompt_id")) != primary_prompt or (
                metric.get("method") != "ordinary"
                and int(metric.get("lens_prompts", 0)) != best_checkpoint
            ):
                continue
            key = tuple(
                metric.get(field)
                for field in (
                    "split",
                    "protocol",
                    "prompt_id",
                    "condition",
                    "position",
                    "method",
                    "lens_prompts",
                    "lens_hash",
                )
            )
            grouped[key].append(metric)
        for group_index, (key, metrics) in enumerate(grouped.items()):
            layers = sorted({metric["layer"] for metric in metrics})
            classes = list(EXPECTED_DAMAGE_CLASSES)
            heatmap = [
                [
                    next(
                        (
                            metric["auroc"]
                            for metric in metrics
                            if metric["class_name"] == label
                            and metric["layer"] == layer
                            and metric.get("auroc") is not None
                        ),
                        float("nan"),
                    )
                    for layer in layers
                ]
                for label in classes
            ]
            fig, ax = plt.subplots(figsize=(10, 5))
            image = ax.imshow(heatmap, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(layers)), layers)
            ax.set_yticks(range(len(classes)), classes)
            ax.set(
                xlabel="Decoder source layer",
                title=f"Class recoverability AUROC - {key[1]} / {key[4]} / {key[5]}",
            )
            fig.colorbar(image, ax=ax, label="AUROC")
            related = [
                row
                for row in rows
                if row["run_id"] == run["manifest"]["run_id"]
                and tuple(
                    row.get(field)
                    for field in (
                        "split",
                        "protocol",
                        "prompt_id",
                        "condition",
                        "position",
                        "method",
                        "lens_prompts",
                        "lens_hash",
                    )
                )
                == key
            ]
            files.append(
                _save_figure(
                    fig,
                    output,
                    f"recoverability-{number}-{group_index}",
                    _caption(related, lens=True),
                )
            )
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(10, 5))
            for bucket in ("positive", "negative", "correct_true_class", "incorrect_true_class"):
                values = [metric[bucket]["mean_rank"] for metric in metrics]
                by_layer = {
                    layer: [
                        float(value)
                        for metric, value in zip(metrics, values, strict=True)
                        if metric["layer"] == layer and value is not None
                    ]
                    for layer in layers
                }
                valid = [layer for layer in layers if by_layer[layer]]
                ax.plot(
                    valid,
                    [sum(by_layer[layer]) / len(by_layer[layer]) for layer in valid],
                    marker="o",
                    label=bucket.replace("_", " "),
                )
            ax.set(
                xlabel="Decoder source layer",
                ylabel="Mean class rank (class means)",
                title=f"Correct and incorrect internal readouts - {key[1]} / {key[5]}",
            )
            ax.legend(fontsize=8)
            files.append(
                _save_figure(
                    fig,
                    output,
                    f"correct-incorrect-{number}-{group_index}",
                    _caption(related, lens=True),
                )
            )
            plt.close(fig)
        paired = run["metrics"].get("paired_ordinary_jacobian", [])
        by_checkpoint: dict[int, list[float]] = defaultdict(list)
        for metric in paired:
            if (
                metric.get("auroc_difference") is not None
                and metric.get("condition") == "original"
                and metric.get("protocol") == preferred_protocol
                and metric.get("position") == "pre_generation"
                and str(metric.get("prompt_id")) == primary_prompt
            ):
                by_checkpoint[int(metric["lens_prompts"])].append(float(metric["auroc_difference"]))
        if by_checkpoint:
            fig, ax = plt.subplots(figsize=(9, 5))
            counts = sorted(by_checkpoint)
            ax.plot(
                counts,
                [sum(by_checkpoint[count]) / len(by_checkpoint[count]) for count in counts],
                marker="o",
            )
            ax.axhline(0, color="#8294a2", linewidth=1)
            ax.set(
                xlabel="Fitting prompts in completed checkpoint",
                ylabel="Mean paired AUROC difference",
                title="Jacobian readout minus ordinary readout",
            )
            related = [row for row in rows if row["run_id"] == run["manifest"]["run_id"]]
            files.append(
                _save_figure(
                    fig, output, f"checkpoint-quality-{number}", _caption(related, lens=True)
                )
            )
            plt.close(fig)
    return files


_STYLE = """body{margin:0;background:#f4f7fa;color:#142c3e;font:16px system-ui}main{max-width:1220px;margin:auto;padding:36px}h1{font-size:38px}h2{font-size:28px}p{line-height:1.5}input,select,button{font:inherit;padding:8px;margin:5px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #ccd8e2;padding:8px;text-align:left;vertical-align:top}pre{white-space:pre-wrap;word-break:break-word}.slide{box-sizing:border-box;min-height:680px;background:white;padding:45px;margin:24px 0;break-after:page}.slide img{max-width:100%;max-height:450px}small{color:#546c7e} @media print{body{background:white}main{padding:0}.slide{margin:0;height:100vh;min-height:0}nav{display:none}}"""


def viewer_html(records: Sequence[Mapping[str, Any]], figures: Sequence[str] = ()) -> str:
    data = (
        json.dumps(sanitize_record(records), allow_nan=False)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
    columns = [
        "image_id",
        "class_name",
        "true_labels",
        "predicted_labels",
        "exact_set_correct",
        "prompt_id",
        "condition",
        "layer",
        "position",
        "method",
        "score",
        "rank",
        "lens_prompts",
        "lens_hash",
        "latency_seconds",
        "peak_vram_bytes",
        "usable_for_beyond_random_sensitivity",
        "norm_match_error_fraction",
        "run_id",
        "inspection_page",
    ]
    gallery = "".join(
        f"<p><a href='{html.escape(name)}'>{html.escape(name)}</a></p>" for name in figures
    )
    return f"""<!doctype html><html><meta charset=utf-8><title>CarDD experiment results</title><style>{_STYLE}</style><main>
<h1>CarDD experiment results</h1><p>Completed measurements only. Test data and image bytes are excluded. Select any row to inspect all exported fields.</p>
<p>Per-image layer pages show validation original-image ordinary readouts and the latest completed Jacobian checkpoint per run. All checkpoint aggregate metrics remain in metrics.json. Canonical gzip run artifacts retain every raw measurement.</p>
<details><summary>Completed figures</summary>{gallery}</details>
<label>Search all fields <input id=q type=search></label><label>Correctness <select id=correct><option value=''>All</option><option value=true>Correct</option><option value=false>Incorrect</option></select></label>
<label>Condition <select id=condition><option value=''>All</option><option>original</option><option>blank</option><option>shuffled</option></select></label><p id=count></p>
<nav><button id=prev>Previous 100</button><span id=page></span><button id=next>Next 100</button></nav>
<div style='overflow:auto'><table><thead><tr>{"".join("<th>" + html.escape(x) + "</th>" for x in columns)}</tr></thead><tbody id=rows></tbody></table></div><h2>Selected record</h2><pre id=detail>Select a row.</pre>
<script type=application/json id=data>{data}</script><script>
const records=JSON.parse(document.getElementById('data').textContent), cols={json.dumps(columns)};
let page=0, lastCount=0; const pageSize=100;
function refresh(){{const q=document.getElementById('q').value.toLowerCase(), c=document.getElementById('correct').value, condition=document.getElementById('condition').value;
const filtered=records.filter(r=>(!q||JSON.stringify(r).toLowerCase().includes(q))&&(!c||String(r.exact_set_correct??r.correct)===c)&&(!condition||r.condition===condition));
lastCount=filtered.length; page=Math.min(page,Math.max(0,Math.ceil(lastCount/pageSize)-1));
document.getElementById('page').textContent=' Page '+(page+1)+' of '+Math.max(1,Math.ceil(lastCount/pageSize))+' ';
document.getElementById('count').textContent=filtered.length+' matching records';const body=document.getElementById('rows');body.replaceChildren();
for(const r of filtered.slice(page*pageSize,(page+1)*pageSize)){{const tr=document.createElement('tr');tr.tabIndex=0;const show=()=>document.getElementById('detail').textContent=JSON.stringify(r,null,2);tr.onclick=show;tr.onkeydown=e=>{{if(e.key==='Enter')show()}};
for(const key of cols){{const td=document.createElement('td');if(key==='inspection_page'&&typeof r[key]==='string'&&/^images[/][a-f0-9]+[.]html$/.test(r[key])){{const link=document.createElement('a');link.href=r[key];link.textContent='Layer records';td.append(link)}}else td.textContent=r[key]===undefined?'':JSON.stringify(r[key]);tr.append(td)}}body.append(tr)}}}}
for(const id of ['q','correct','condition'])document.getElementById(id).addEventListener('input',()=>{{page=0;refresh()}});
document.getElementById('prev').onclick=()=>{{page=Math.max(0,page-1);refresh()}};
document.getElementById('next').onclick=()=>{{if((page+1)*pageSize<lastCount)page++;refresh()}};
refresh();</script></main></html>"""


def briefing_slides(
    runs: Sequence[Mapping[str, Any]], figures: Sequence[str]
) -> list[dict[str, Any]]:
    predictions = [
        row
        for run in runs
        if run["manifest"].get("config", {}).get("stage") not in _ENGINEERING_STAGES
        for row in run["records"]
        if row["record_type"] == "predictions"
    ]
    primary_runs = [
        run
        for run in runs
        if run["manifest"].get("config", {}).get("stage") == "baseline"
        and run["manifest"].get("config", {}).get("subset") == "validation"
    ]
    if primary_runs:
        primary = max(
            primary_runs,
            key=lambda run: len(
                {
                    row.get("image_id")
                    for row in run["records"]
                    if row.get("condition") == "original"
                }
            ),
        )
        predictions = [row for row in primary["records"] if row["record_type"] == "predictions"]
    baseline = [
        row
        for row in predictions
        if row.get("split") == "validation" and row.get("condition", "original") == "original"
    ]
    n = len({row.get("image_id") for row in baseline})
    prompt_summary = []
    for prompt in sorted({str(row.get("prompt_id", "unspecified")) for row in baseline}):
        cells = [row for row in baseline if str(row.get("prompt_id", "unspecified")) == prompt]
        parse = sum(bool(row.get("parse_success")) for row in cells)
        exact = sum(bool(row.get("exact_set_correct")) for row in cells)
        prompt_summary.append(
            f"{prompt}: {len(cells)} cells; parse {parse}/{len(cells)}; exact {exact}/{len(cells)}"
        )
    behavior_body = (
        f"Completed validation images: {n} / 810\n"
        + "\n".join(prompt_summary or ["No completed primary baseline measurements."])
        + "\nParse failures remain in the denominator."
    )
    readout_count = sum(
        row["record_type"] == "readouts" and row.get("experiment_stage") not in _ENGINEERING_STAGES
        for run in runs
        for row in run["records"]
    )
    perturbation_count = sum(
        row["record_type"] == "perturbations" for run in runs for row in run["records"]
    )

    def figure(prefix: str) -> str | None:
        return next((name for name in figures if name.startswith(prefix)), None)

    return [
        {
            "title": "Vehicle damage and internal representations",
            "body": "Qwen2.5-VL-7B on authorized CarDD images\nPreliminary validation evidence - October 2, 2026\nCCC / UIUC capstone",
            "figure": None,
        },
        {
            "title": "Experiment design",
            "body": "Train supports discovery and method development.\nAll 810 validation images are the primary preliminary baseline.\nThe 374-image test split remains frozen.\nOrdinary and Jacobian readouts use matched images, layers and positions.",
            "figure": None,
        },
        {
            "title": "Behavioral baseline",
            "body": behavior_body,
            "figure": figure("behavior") or figure("baseline"),
        },
        {
            "title": "Dependence on visual evidence",
            "body": "Blank images measure unsupported claims and abstention.\nShuffled-image accuracy uses the displayed image's labels.\nRepeated cells share a base image and are not independent samples.",
            "figure": figure("grounding"),
        },
        {
            "title": "Internal readouts and controlled perturbations",
            "body": f"Completed readout records: {readout_count}\nCompleted perturbation records: {perturbation_count}\nConcept-token scoring stays frozen before analysis.\nLogit sensitivity alone does not establish semantic steering.",
            "figure": figure("readout") or figure("perturbations"),
        },
        {
            "title": "Evidence and remaining work",
            "body": f"Completed experiment runs: {len(runs)}\nThe completion inventory lists every unfinished or failed run.\nUnavailable measurements remain visibly pending.\nThe private demo offers saved results if live inference fails.\nFinal held-out evaluation follows the methodology freeze.",
            "figure": None,
        },
    ]


def write_briefing(slides: Sequence[Mapping[str, Any]], output: Path) -> None:
    sections = []
    for number, slide in enumerate(slides, 1):
        image = (
            f"<img src='{html.escape(slide['figure'])}' alt='Completed experiment measurements'>"
            if slide["figure"]
            else ""
        )
        sections.append(
            f"<section class=slide id=slide-{number}><small>{number} / 6</small><h1>{html.escape(slide['title'])}</h1><p>{html.escape(slide['body']).replace(chr(10), '<br>')}</p>{image}</section>"
        )
    atomic_write_text(
        output / "briefing.html",
        f"<!doctype html><html><meta charset=utf-8><title>CarDD research briefing</title><style>{_STYLE}</style><main>{''.join(sections)}</main></html>",
    )
    plt = importlib.import_module("matplotlib.pyplot")
    PdfPages = importlib.import_module("matplotlib.backends.backend_pdf").PdfPages

    with PdfPages(output / "briefing.pdf") as pdf:
        for number, slide in enumerate(slides, 1):
            fig = plt.figure(figsize=(16, 9), facecolor="#f4f7fa")
            fig.text(0.065, 0.9, slide["title"], fontsize=30, weight="bold", color="#142c3e")
            fig.text(
                0.065, 0.83, slide["body"], fontsize=16, color="#34495e", va="top", linespacing=1.5
            )
            if slide["figure"]:
                ax = fig.add_axes((0.05, 0.055, 0.9, 0.48))
                ax.imshow(plt.imread(output / slide["figure"]))
                ax.axis("off")
            fig.text(0.91, 0.03, f"{number} / 6", fontsize=11, color="#546c7e")
            pdf.savefig(fig)
            plt.close(fig)


def package_results(root: str | Path, output: str | Path) -> dict[str, Any]:
    destination = Path(output)
    if destination.is_symlink() or _inside_git_worktree(destination / "index.html"):
        raise ValueError("result packages must remain outside a Git worktree")
    destination.mkdir(parents=True, exist_ok=True)
    runs = load_completed_runs(root)
    records = [row for run in runs for row in run["records"]]
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row.get("image_id"):
            by_image[str(row["image_id"])].append(row)
    pages = {image_id: f"images/{stable_hash(image_id)[:24]}.html" for image_id in by_image}
    for image_id, rows in by_image.items():
        atomic_write_text(destination / pages[image_id], viewer_html(rows))
    index_records = [
        {**row, "inspection_page": pages[str(row["image_id"])]}
        for row in records
        if row["record_type"] != "readouts" and row.get("image_id")
    ]
    exported = sanitize_record(index_records)
    atomic_write_json(destination / "records.json", exported)
    atomic_write_json(
        destination / "metrics.json",
        sanitize_record({run["manifest"]["run_id"]: run["metrics"] for run in runs}),
    )
    atomic_write_json(destination / "completion-inventory.json", completion_inventory(root))
    figures = create_figures(runs, destination)
    atomic_write_text(destination / "index.html", viewer_html(index_records, figures))
    slides = briefing_slides(runs, figures)
    write_briefing(slides, destination)
    narration = [
        "Our project studies vehicle damage recognition and the internal representations that support it. "
        "We use Qwen2.5-VL-7B with real, authorized CarDD photographs. The central question is whether "
        "damage information becomes recoverable inside the model before its final response, and whether "
        "a Jacobian readout improves that recovery compared with an ordinary readout. Today's evidence "
        "is preliminary validation work. Each reported measurement belongs to a completed run with "
        "the model revision and experiment configuration attached. This offline briefing contains "
        "aggregate statistics. The licensed photographs stay in the private local demonstration.",
        "The dataset splits have different jobs. Training images support exploration, concept discovery, "
        "and development of candidate methods. We preserve multilabel examples and sample without "
        "looking at model outputs. The complete set of 810 validation images is our primary preliminary "
        "baseline and the place where we select methods. We leave all 374 test images untouched until "
        "the methodology is frozen. The six-image smoke check and thirty-image pilot establish engineering "
        "correctness. They are debugging stages. We benchmark actual throughput before choosing additional "
        "workloads and keep the ordinary and Jacobian comparisons paired on identical inputs.",
        f"Here is the completed behavioral evidence. {slides[2]['body'].replace(chr(10), ' ')} "
        "The model receives a fixed closed-set prompt and deterministic decoding. Ground-truth labels "
        "never enter its input. The accompanying figures show class support and per-class F1, and the "
        "result files retain precision, recall, exact-set accuracy, and performance by label count. "
        "A malformed response remains a failure in the denominator. Where two prompt paraphrases "
        "complete, we also inspect agreement on the same base images. We preserve poor classes and "
        "incorrect examples rather than choosing only attractive demonstrations.",
        "The visual-grounding controls test whether the image changes the model's behavior. We compare "
        "the original photograph with a compatible blank image and a deterministic shuffled donor. "
        "A blank image has no CarDD damage target, so its relevant outcomes are unsupported damage "
        "claims and abstention. For a shuffled photograph, correctness uses the donor image that the "
        "model actually sees. Separately, we measure retention of labels from the replaced image. "
        "We reuse computation only when the complete model input is identical. Repeated experimental "
        "cells share a base image and are not independent observations.",
        "We capture compact representations at eight decoder layers and the approved final residual. "
        "Image pooling, final-user position, and pre-generation position remain separate. The tokenizer "
        "concept specification is frozen before reading results. Generic WikiText lens fitting stays "
        "independent of CarDD, and completed checkpoints retain their hashes. Matched ordinary and "
        "Jacobian analyses include positive and negative examples and separate correct from incorrect "
        "final predictions. Closed-set prompts already name the taxonomy, so their token ranks alone "
        "cannot establish label-free discovery. Controlled perturbations require no-op parity and "
        "matched random controls. Logit sensitivity alone does not establish semantic steering.",
        "The completion inventory is the boundary of today's claims. It lists completed, failed, and "
        "unfinished runs, including the largest completed compatible lens checkpoint. Missing results "
        "remain visibly pending. For the demonstration, I can open a saved result and inspect its "
        "prediction, internal readouts, and numerical perturbation diagnostics. The private application "
        "also offers live assessment, with saved measurements available if GPU inference fails. The "
        "recorded walkthrough uses authored examples and aggregate statistics. Our next scientific "
        "step follows the recorded evidence, including null results. The final test evaluation waits "
        "until all methodological choices are locked.",
    ]
    script = "# Five-minute presentation script\n\nApproximately 600 words. Spend 50 seconds per slide, including pointing to each figure.\n\n"
    for number, paragraph in enumerate(narration, 1):
        start = (number - 1) * 50
        script += f"## {start // 60}:{start % 60:02d} - {(start + 50) // 60}:{(start + 50) % 60:02d} / Slide {number}\n\n{paragraph}\n\n"
    atomic_write_text(destination / "presentation-script.md", script)
    atomic_write_text(
        destination / "LAUNCH.md",
        (
            "# Private demo and offline results\n\n"
            "On the GPU host, source the project environment, then run:\n\n"
            '```bash\npython -m vlm_jspace.demo --artifact-root "$VLM_JSPACE_ARTIFACT_ROOT" '
            '--dataset-root "$CARDD_ROOT" --manifest "$CARDD_MANIFEST" --port 7860\n```\n\n'
            "On your laptop, use your configured SSH alias:\n\n"
            "```bash\nssh -N -L 7860:127.0.0.1:7860 <gpu-ssh-alias>\n```\n\n"
            "Open http://127.0.0.1:7860. The app binds localhost and never uses a public share. "
            "Open index.html directly for the offline results viewer or briefing.html / briefing.pdf "
            "for the six-slide briefing. These files need no GPU. The exported package contains "
            "aggregate charts and result records, with no licensed image bytes or private paths.\n\n"
            "For an offline-safe recording, upload a project-authored PNG/JPEG and show aggregate "
            "CarDD figures. Do not show licensed CarDD photographs in distributed recording material.\n"
        ),
    )
    summary = {
        "completed_runs": len(runs),
        "records": len(records),
        "figures": figures,
        "slides": 6,
        "test_records_exported": 0,
        "inspection_pages": len(pages),
        "readout_source_rows": sum(run["readout_source_rows"] for run in runs),
        "readout_selected_rows": sum(run["readout_selected_rows"] for run in runs),
        "inspection_selection": "validation/original; ordinary and largest completed lens_prompts per run; all prompts, protocols, layers and positions; full raw rows retained in canonical run artifacts",
    }
    atomic_write_json(destination / "package-summary.json", summary)
    return summary


def record_walkthrough(output: str | Path, seconds_per_slide: float = 7) -> Path:
    """Record only the generated aggregate briefing through an isolated local browser."""
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    destination = Path(output).resolve()
    if not (destination / "briefing.html").is_file() or not 0.1 <= seconds_per_slide <= 60:
        raise ValueError("a generated briefing and 0.1-60 seconds per slide are required")
    wrapper = Path.home() / ".codex" / "skills" / "playwright" / "scripts" / "playwright_cli.sh"
    if wrapper.is_file():
        command = [str(wrapper)]
    elif shutil.which("playwright-cli"):
        command = ["playwright-cli"]
    elif shutil.which("npx"):
        command = ["npx", "--yes", "--package", "@playwright/cli", "playwright-cli"]
    else:
        raise RuntimeError("Playwright CLI or npx is required for the optional recording")
    session = f"vlm-briefing-{uuid.uuid4().hex[:8]}"
    handler = partial(SimpleHTTPRequestHandler, directory=str(destination))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    video = destination / "offline-walkthrough.webm"

    def run(*args: str) -> None:
        result = subprocess.run(
            [*command, f"-s={session}", *args],
            cwd=destination,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if result.returncode:
            raise RuntimeError(f"Playwright {args[0]} failed ({result.returncode})")

    try:
        url = f"http://127.0.0.1:{server.server_port}/briefing.html"
        run("open", url, "--browser", "chrome")
        run("resize", "1280", "720")
        run("snapshot")
        run("video-start", str(video), "--size", "1280x720", "--fps", "15")
        for number in range(1, 7):
            run("video-chapter", f"Slide {number}: aggregate evidence")
            run("goto", f"{url}#slide-{number}")
            run(
                "run-code",
                f"async page => {{ await page.waitForTimeout({int(seconds_per_slide * 1000)}); }}",
            )
        run("video-stop")
    finally:
        try:
            run("close")
        finally:
            server.shutdown()
            server.server_close()
    if not video.is_file() or not video.stat().st_size:
        raise RuntimeError("the browser did not produce a nonempty walkthrough video")
    return video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--record",
        action="store_true",
        help="record aggregate-only offline briefing with available Playwright CLI",
    )
    args = parser.parse_args(argv)
    summary = package_results(args.artifact_root, args.output_dir)
    if args.record:
        summary["recording"] = record_walkthrough(args.output_dir).name
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
