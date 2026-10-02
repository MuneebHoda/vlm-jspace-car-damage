"""CPU-only recorded replay for clean-reference J-Space restoration runs."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from PIL import Image

from .artifacts import RunManifest


@dataclass(frozen=True)
class RecordedRestoration:
    run_dir: Path
    manifest: RunManifest
    records: tuple[dict[str, Any], ...]
    metrics: dict[str, Any]

    @property
    def evaluation_ids(self) -> tuple[str, ...]:
        configured = self.manifest.config.get("dataset")
        if isinstance(configured, dict) and isinstance(configured.get("evaluation_ids"), list):
            return tuple(f"validation:{value}" for value in configured["evaluation_ids"])
        return tuple(
            dict.fromkeys(
                str(record["image_identity"])
                for record in self.records
                if record.get("stage") == "evaluation"
            )
        )

    @property
    def case_choices(self) -> tuple[str, ...]:
        choices: list[str] = []
        categories: dict[str, list[str]] = {"Improved": [], "Unchanged": [], "Regressed": []}
        for identity in self.evaluation_ids:
            degraded = _condition(self.records, identity, "degraded")
            jspace = _condition(self.records, identity, "jspace")
            if degraded is None and jspace is None:
                continue
            degraded_correct = bool(degraded and degraded.get("correct") is True)
            jspace_correct = bool(jspace and jspace.get("correct") is True)
            category = (
                "Improved"
                if not degraded_correct and jspace_correct
                else "Regressed"
                if degraded_correct and not jspace_correct
                else "Unchanged"
            )
            categories[category].append(identity)
        for category in ("Improved", "Unchanged", "Regressed"):
            if categories[category]:
                choices.append(f"{category} · {categories[category][0]}")
        choices.extend(
            f"All · {identity}"
            for identity in self.evaluation_ids
            if _has_image(self.records, identity)
        )
        return tuple(choices)


def load_restoration_runs(root: str | Path) -> tuple[RecordedRestoration, ...]:
    artifact_root = Path(root).expanduser()
    if not artifact_root.is_dir():
        return ()
    loaded = []
    for run_dir in artifact_root.iterdir():
        if not run_dir.is_dir():
            continue
        try:
            manifest = RunManifest.from_dict(_json(run_dir / "manifest.json"))
            if manifest.config.get("restoration_schema_version") != 1:
                continue
            records = tuple(_jsonl(run_dir / "predictions.jsonl"))
            metrics_value = _json(run_dir / "metrics.json")
            if not isinstance(metrics_value, dict):
                continue
            loaded.append(
                RecordedRestoration(
                    run_dir,
                    manifest,
                    records,
                    cast(dict[str, Any], metrics_value),
                )
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return tuple(sorted(loaded, key=lambda item: item.manifest.created_at_utc, reverse=True))


def render_restoration_case(
    run: RecordedRestoration,
    choice: str,
    *,
    cardd_root: str | Path | None,
) -> tuple[Any, ...]:
    try:
        identity = choice.split(" · ", 1)[1]
    except IndexError as exc:
        raise ValueError("invalid showcase selection") from exc
    rows = [
        record
        for record in run.records
        if record.get("stage") == "evaluation" and record.get("image_identity") == identity
    ]
    if not rows:
        raise ValueError("selected showcase has no recorded evaluation rows")
    representative = rows[0]
    clean_path = _authorized_path(cardd_root, representative.get("image_relative_path"))
    clean_image: object = clean_path
    degraded_image: object = None
    factor = representative.get("degradation_factor")
    if clean_path is not None and isinstance(factor, int) and factor > 1:
        with Image.open(clean_path) as opened:
            rgb = opened.convert("RGB")
        reduced = (max(1, rgb.width // factor), max(1, rgb.height // factor))
        degraded_image = rgb.resize(reduced, Image.Resampling.BOX).resize(
            rgb.size, Image.Resampling.BICUBIC
        )
    clean = _condition(rows, identity, "clean")
    degraded = _condition(rows, identity, "degraded")
    label = html.escape(str(representative.get("ground_truth_label")))
    left_markdown = (
        f"**Annotated label:** {label}  \n"
        f"**Clean answer:** {_answer(clean)}  \n"
        f"**Degraded answer:** {_answer(degraded)}  \n"
        f"**Degradation:** {factor}× downsample, then restored to original geometry"
    )
    jspace = _condition(rows, identity, "jspace")
    token_ids = jspace.get("jspace_token_ids", []) if jspace else []
    tokens = jspace.get("jspace_decoded_tokens", []) if jspace else []
    coefficients = jspace.get("jspace_coefficients", []) if jspace else []
    token_table = [
        [token_id, repr(token), coefficient]
        for token_id, token, coefficient in zip(token_ids, tokens, coefficients, strict=False)
    ]
    middle_markdown = (
        f"**Selected k:** {representative.get('sparsity')}  \n"
        f"**Support used:** {jspace.get('jspace_support_size') if jspace else 'not available'}  \n"
        f"**Relative reconstruction error:** "
        f"{_formatted(jspace.get('jspace_relative_error') if jspace else None)}  \n"
        "Coefficients are nonnegative activation magnitudes, not probabilities. "
        "The remainder is delta − delta_J and is not claimed globally orthogonal."
    )
    order = {
        "clean": 0,
        "degraded": 1,
        "no_op": 2,
        "full_delta": 3,
        "jspace": 4,
        "ordinary_logit_lens": 5,
        "remainder": 6,
        "random": 7,
    }
    output_table = [
        [
            row.get("condition"),
            row.get("random_seed"),
            row.get("raw_response"),
            row.get("parsed_label"),
            row.get("correct"),
            row.get("status"),
            row.get("actual_delta_l2"),
            row.get("ground_truth_log_likelihood"),
            row.get("error"),
        ]
        for row in sorted(
            rows,
            key=lambda value: (
                order.get(str(value.get("condition")), 99),
                int(value.get("random_seed") or -1),
            ),
        )
    ]
    scoreboard, aggregate_table = _scoreboard(run)
    accuracy_figure = (
        str(run.run_dir / "accuracy-and-transitions.png")
        if (run.run_dir / "accuracy-and-transitions.png").is_file()
        else None
    )
    coefficient_figure = (
        str(run.run_dir / "sparse-coefficients.png")
        if (run.run_dir / "sparse-coefficients.png").is_file()
        else None
    )
    provenance = {
        "run_id": run.manifest.run_id,
        "status": run.manifest.status,
        "diagnostic": run.manifest.diagnostic,
        "git_commit": run.manifest.code.git_commit,
        "git_dirty": run.manifest.code.git_dirty,
        "model_revision": run.manifest.resources.model_revision,
        "lens_sha256": run.manifest.resources.lens_hash,
        "dictionary_sha256": run.manifest.resources.jspace_dictionary_hash,
        "dataset_manifest_sha256": run.manifest.resources.dataset_manifest_hash,
        "selection": run.metrics.get("selection"),
        "scope_note": (
            "The clean reference supplies extra information. This does not establish autonomous "
            "robustness, image enhancement, or a global-workspace claim for this VLM."
        ),
    }
    return (
        clean_image,
        degraded_image,
        left_markdown,
        middle_markdown,
        token_table,
        output_table,
        scoreboard,
        aggregate_table,
        accuracy_figure,
        coefficient_figure,
        provenance,
    )


def build_restoration_app(
    artifact_root: str | Path, *, cardd_root: str | Path | None = None
) -> Any:
    import gradio as gr

    runs = tuple(run for run in load_restoration_runs(artifact_root) if run.case_choices)
    title = "Recovering car-damage recognition with sparse J-Space interventions"
    if not runs:
        with gr.Blocks(title=title, analytics_enabled=False) as empty:
            gr.Markdown(f"# {title}\n\nNo recorded evaluation cases are available yet.")
        return empty
    by_id = {run.manifest.run_id: run for run in runs}
    first = runs[0]
    first_choice = first.case_choices[0]
    initial = render_restoration_case(first, first_choice, cardd_root=cardd_root)

    def choose_run(run_id: str) -> tuple[object, ...]:
        run = by_id[run_id]
        choice = run.case_choices[0]
        return gr.update(choices=run.case_choices, value=choice), *render_restoration_case(
            run, choice, cardd_root=cardd_root
        )

    def choose_case(run_id: str, choice: str) -> tuple[object, ...]:
        return render_restoration_case(by_id[run_id], choice, cardd_root=cardd_root)

    with gr.Blocks(title=title, analytics_enabled=False) as app:
        gr.Markdown(
            f"# {title}\n\n"
            "Recorded Qwen results. The clean reference is privileged information; repairs are "
            "paired interventions, not image enhancement."
        )
        with gr.Row():
            run_input = gr.Dropdown(choices=tuple(by_id), value=first.manifest.run_id, label="Run")
            case_input = gr.Dropdown(
                choices=first.case_choices, value=first_choice, label="Frozen showcase rule"
            )
        scoreboard = gr.Markdown(initial[6])
        aggregate = gr.Dataframe(
            value=initial[7],
            headers=[
                "Condition",
                "Accuracy",
                "Δ pp",
                "Corrected",
                "Broken",
                "Net",
                "Invalid",
                "Failed",
                "Missing",
            ],
            interactive=False,
            wrap=True,
            label="Held-out aggregate (fixed denominator)",
        )
        with gr.Row():
            with gr.Column():
                gr.Markdown("## Inputs and original answers")
                clean_output = gr.Image(
                    value=initial[0], label="Clean reference", interactive=False
                )
                degraded_output = gr.Image(
                    value=initial[1], label="Degraded input", interactive=False
                )
                left_output = gr.Markdown(initial[2])
            with gr.Column():
                gr.Markdown("## Sparse J-Space decomposition")
                middle_output = gr.Markdown(initial[3])
                tokens_output = gr.Dataframe(
                    value=initial[4],
                    headers=["Token ID", "Decoded token", "Coefficient"],
                    interactive=False,
                    wrap=True,
                )
            with gr.Column():
                gr.Markdown("## Paired repair outputs")
                outputs_output = gr.Dataframe(
                    value=initial[5],
                    headers=[
                        "Condition",
                        "Seed",
                        "Raw answer",
                        "Parsed",
                        "Correct",
                        "Status",
                        "Actual L2",
                        "GT log-likelihood",
                        "Error",
                    ],
                    interactive=False,
                    wrap=True,
                )
        with gr.Row():
            accuracy_output = gr.Image(
                value=initial[8], label="Accuracy and corrected/broken", interactive=False
            )
            coefficients_output = gr.Image(
                value=initial[9], label="Sparse coefficient summary", interactive=False
            )
        provenance_output = gr.JSON(value=initial[10], label="Provenance and scope")
        outputs = [
            clean_output,
            degraded_output,
            left_output,
            middle_output,
            tokens_output,
            outputs_output,
            scoreboard,
            aggregate,
            accuracy_output,
            coefficients_output,
            provenance_output,
        ]
        run_input.change(choose_run, inputs=[run_input], outputs=[case_input, *outputs])
        case_input.change(choose_case, inputs=[run_input, case_input], outputs=outputs)
    return app


def _scoreboard(run: RecordedRestoration) -> tuple[str, list[list[object]]]:
    evaluation = run.metrics.get("evaluation", {})
    conditions = evaluation.get("conditions", {}) if isinstance(evaluation, dict) else {}
    rows = []
    for condition in (
        "clean",
        "degraded",
        "no_op",
        "full_delta",
        "jspace",
        "ordinary_logit_lens",
        "remainder",
        "random_mean",
    ):
        value = conditions.get(condition, {}) if isinstance(conditions, dict) else {}
        rows.append(
            [
                condition,
                _percent(value.get("accuracy")),
                _formatted(value.get("accuracy_percentage_points_vs_degraded")),
                value.get("corrected"),
                value.get("broken"),
                value.get("net"),
                value.get("invalid"),
                value.get("failed"),
                value.get("missing"),
            ]
        )
    selection = run.metrics.get("selection", {})
    observed = evaluation.get("observed_record_count", 0) if isinstance(evaluation, dict) else 0
    planned = evaluation.get("planned_record_count", 0) if isinstance(evaluation, dict) else 0
    markdown = (
        f"## Aggregate scoreboard — {run.manifest.status}\n\n"
        f"Selected: degradation **{selection.get('degradation_factor')}×**, "
        f"post-block layer **{selection.get('source_layer')}**, "
        f"k = **{selection.get('sparsity')}**.  \n"
        f"Recorded held-out conditions: **{observed}/{planned}**. Failures and missing rows "
        "remain in the fixed accuracy denominator."
    )
    return markdown, rows


def _condition(
    records: tuple[dict[str, Any], ...] | list[dict[str, Any]], identity: str, condition: str
) -> dict[str, Any] | None:
    return next(
        (
            record
            for record in records
            if record.get("image_identity") == identity
            and record.get("condition") == condition
            and record.get("random_seed") is None
        ),
        None,
    )


def _has_image(records: tuple[dict[str, Any], ...], identity: str) -> bool:
    return any(
        record.get("stage") == "evaluation" and record.get("image_identity") == identity
        for record in records
    )


def _answer(record: dict[str, Any] | None) -> str:
    if record is None:
        return "not recorded"
    return html.escape(str(record.get("raw_response") or record.get("status") or "unavailable"))


def _formatted(value: object) -> str:
    return f"{float(value):.3f}" if isinstance(value, (int, float)) else "—"


def _percent(value: object) -> str:
    return f"{100 * float(value):.1f}%" if isinstance(value, (int, float)) else "—"


def _authorized_path(root: str | Path | None, relative: object) -> str | None:
    if root is None or not isinstance(relative, str):
        return None
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    resolved_root = Path(root).expanduser().resolve()
    resolved = (resolved_root / candidate).resolve()
    return str(resolved) if resolved.is_file() and resolved.is_relative_to(resolved_root) else None


def _json(path: Path) -> object:
    with path.open() as file:
        return json.load(file)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    result = []
    with path.open() as file:
        for line in file:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("recorded prediction must be an object")
            result.append(cast(dict[str, Any], value))
    return result
