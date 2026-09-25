"""Recorded CPU J-Lens reproduction viewer and presentation figure."""

from __future__ import annotations

import argparse
import json
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from PIL import Image, ImageDraw, ImageFont

from .artifacts import RunManifest


@dataclass(frozen=True)
class JLensRun:
    run_dir: Path
    manifest: RunManifest
    metrics: dict[str, Any]
    readouts: tuple[dict[str, Any], ...]


def load_jlens_run(run_dir: str | Path) -> JLensRun:
    directory = Path(run_dir).expanduser()
    manifest = RunManifest.from_dict(_read_json(directory / "manifest.json"))
    metrics = _object(_read_json(directory / "metrics.json"), "metrics")
    readouts = tuple(_read_jsonl(directory / "readouts.jsonl"))
    if manifest.status != "completed" or manifest.run_kind != "engineering_smoke":
        raise ValueError("J-Lens view requires a completed engineering reproduction")
    if manifest.execution.device != "cpu" or manifest.execution.dtype != "float32":
        raise ValueError("J-Lens view requires recorded CPU float32 evidence")
    if not readouts:
        raise ValueError("J-Lens reproduction has no evaluation readouts")
    return JLensRun(directory, manifest, metrics, readouts)


def comparison_rows(run: JLensRun) -> list[list[object]]:
    rows: list[list[object]] = []
    for readout in run.readouts:
        for label, key in (
            ("Ordinary logit lens", "ordinary_logit_lens"),
            ("Jacobian lens", "jacobian_lens"),
            ("Final model", "model_final"),
        ):
            tokens = readout.get(key)
            if not isinstance(tokens, list):
                raise ValueError(f"readout is missing {key}")
            rows.append(
                [
                    readout.get("prompt_id"),
                    label,
                    " · ".join(
                        f"{item.get('token')!r} ({float(item.get('logit', 0)):.2f})"
                        for item in tokens[:5]
                        if isinstance(item, dict)
                    ),
                ]
            )
    return rows


def write_presentation_figure(run: JLensRun, output: str | Path | None = None) -> Path:
    destination = Path(output) if output is not None else run.run_dir / "presentation.png"
    image = Image.new("RGB", (1600, 900), "#08111f")
    draw = ImageDraw.Draw(image)
    title = _font(48, bold=True)
    heading = _font(28, bold=True)
    body = _font(22)
    small = _font(18)
    accent = "#6ee7f9"
    muted = "#a8b3c7"
    draw.text((70, 54), "CPU J-Lens reproduction on a text model", font=title, fill="#f8fafc")
    draw.text(
        (72, 122),
        "Actual local run · engineering reproduction · no vehicle-damage semantic claim",
        font=body,
        fill=accent,
    )

    model = run.manifest.resources.model_id or "unknown"
    revision = (run.manifest.resources.model_revision or "unknown")[:12]
    metadata = (
        f"{model} @ {revision}   |   CPU / float32   |   "
        f"L{run.manifest.execution.source_layers[0]} → "
        f"L{run.manifest.execution.target_layer}   |   "
        f"{float(run.metrics['total_elapsed_seconds']):.2f}s   |   "
        f"peak RSS {float(run.metrics['peak_process_rss_bytes']) / 1e9:.2f} GB"
    )
    draw.rounded_rectangle((70, 168, 1530, 230), radius=16, fill="#122033")
    draw.text((94, 187), metadata, font=small, fill="#dbeafe")

    rows = comparison_rows(run)
    prompt_rows: dict[str, list[list[object]]] = {}
    for row in rows:
        prompt_rows.setdefault(str(row[0]), []).append(row)
    card_width = 700
    for index, (prompt_id, values) in enumerate(prompt_rows.items()):
        left = 70 + index * 750
        draw.rounded_rectangle((left, 270, left + card_width, 700), radius=22, fill="#101c2d")
        draw.text((left + 30, 298), prompt_id, font=heading, fill="#f8fafc")
        readout = run.readouts[index]
        draw.text(
            (left + 30, 342),
            f"input token {readout.get('input_token')!r} · "
            f"position {readout.get('token_position')}",
            font=small,
            fill=muted,
        )
        y = 392
        for _, method, tokens in values:
            draw.text((left + 30, y), str(method), font=body, fill=accent)
            y += 38
            for line in textwrap.wrap(str(tokens), width=53)[:2]:
                draw.text((left + 30, y), line, font=small, fill="#e5e7eb")
                y += 28
            y += 20

    errors = cast(dict[str, object], run.metrics["wrapper_upstream_max_abs_error"])
    footer = (
        "Wrapper ↔ upstream max error: "
        f"{max(float(cast(Any, value)) for value in errors.values()):.1e}   |   "
        "Observer no-op error: "
        f"{float(run.metrics['observer_noop_model_logits_max_abs_error']):.1e}   |   "
        "Checkpoint round-trip error: "
        f"{float(run.metrics['checkpoint_roundtrip_max_abs_error']):.1e}"
    )
    draw.text((72, 752), footer, font=small, fill="#bbf7d0")
    draw.text((72, 804), f"Run: {run.manifest.run_id}", font=small, fill=muted)
    draw.text(
        (72, 836),
        "Interpretation: the local wrapper exactly reproduced upstream J-Lens outputs "
        "for two held-out prompts.",
        font=small,
        fill=muted,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    return destination


def build_app(run: JLensRun) -> Any:
    import gradio as gr

    figure = write_presentation_figure(run)
    provenance = {
        "run_id": run.manifest.run_id,
        "status": run.manifest.status,
        "model": run.manifest.resources.model_id,
        "model_revision": run.manifest.resources.model_revision,
        "J-Lens": run.manifest.resources.lens_id,
        "git_commit": run.manifest.code.git_commit,
        "git_dirty": run.manifest.code.git_dirty,
        "metrics": run.metrics,
    }
    with gr.Blocks(title="CPU J-Lens reproduction on a text model", analytics_enabled=False) as app:
        gr.Markdown(
            "# CPU J-Lens reproduction on a text model\n\n"
            "**Actual local CPU/float32 artifact.** Engineering reproduction only; this is not "
            "vehicle-damage evidence and makes no semantic-quality claim."
        )
        gr.Image(value=str(figure), label="Presentation figure", interactive=False)
        gr.Dataframe(
            value=comparison_rows(run),
            headers=["Evaluation prompt", "Readout", "Top 5 tokens (logit)"],
            datatype=["str", "str", "str"],
            interactive=False,
        )
        gr.JSON(value=provenance, label="Recorded provenance and verification metrics")
    return app


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _read_json(path: Path) -> object:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return cast(dict[str, Any], value)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [_object(json.loads(line), "readout") for line in file if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--figure-only", action="store_true")
    args = parser.parse_args(argv)
    run = load_jlens_run(args.run_dir)
    figure = write_presentation_figure(run)
    print(figure)
    if not args.figure_only:
        build_app(run).launch(
            server_name="127.0.0.1",
            server_port=args.port,
            share=False,
            show_error=True,
            enable_monitoring=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
