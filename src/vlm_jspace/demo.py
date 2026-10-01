"""Private localhost CarDD assessment and measured representation inspection."""

from __future__ import annotations

import argparse
import html
import importlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from .artifacts import sha256_file
from .data.cardd import EXPECTED_DAMAGE_CLASSES
from .reporting import load_completed_runs, sanitize_record

UPLOAD_BYTES = 10 * 1024 * 1024
_DEBUG_STAGES = {"smoke", "pilot", "benchmark", "engineering_smoke", "synthetic_test"}


def primary_readouts(records: list[dict[str, Any]], revision: str) -> list[dict[str, Any]]:
    """Use one largest compatible lens and one observation of each original input."""
    eligible = [
        row
        for row in records
        if row.get("record_type") == "readouts"
        and row.get("split") == "validation"
        and row.get("condition") == "original"
        and row.get("model_revision") == revision
        and (row.get("source_stage") or row.get("experiment_stage")) not in _DEBUG_STAGES
    ]
    fitted = [row for row in eligible if row.get("method") == "jacobian"]
    latest = max(
        fitted,
        key=lambda row: (
            int(row.get("lens_prompts", 0)),
            str(row.get("run_id", "")),
            str(row.get("lens_hash", "")),
        ),
        default=None,
    )
    selected: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in eligible:
        if (
            row.get("method") == "jacobian"
            and latest
            and (
                row.get("lens_prompts") != latest.get("lens_prompts")
                or row.get("lens_hash") != latest.get("lens_hash")
            )
        ):
            continue
        key = tuple(
            row.get(field)
            for field in (
                "image_id",
                "behavior_prompt_id",
                "protocol",
                "prompt_id",
                "layer",
                "position",
                "class_name",
                "method",
            )
        )
        previous = selected.get(key)

        def priority(item: dict[str, Any]) -> tuple[bool, str]:
            return (
                (item.get("source_stage") or item.get("experiment_stage")) == "baseline",
                str(item.get("run_id", "")),
            )

        if previous is None or priority(row) > priority(previous):
            selected[key] = row
    return [selected[key] for key in sorted(selected, key=lambda key: tuple(map(str, key)))]


def behavior_summary(assessment: dict[str, Any]) -> str:
    if "predicted_labels" not in assessment:
        return str(assessment.get("status", "Load a completed example or upload an image."))

    def labels(values: list[str]) -> str:
        return ", ".join(html.escape(str(value)) for value in values) or "None"

    reference = labels(assessment["true_labels"]) if "true_labels" in assessment else "Not supplied"
    predicted = (
        labels(assessment["predicted_labels"]) if assessment.get("parse_success") else "Unavailable"
    )
    correct = assessment.get("exact_set_correct")
    correctness = "Yes" if correct is True else "No" if correct is False else "Not evaluated"
    latency = assessment.get("latency_seconds")
    timing = f"{latency:.2f} seconds" if isinstance(latency, (int, float)) else "Not recorded"
    peak_bytes = assessment.get("peak_vram_bytes")
    memory = (
        f"{peak_bytes / 1024**3:.2f} GiB"
        if isinstance(peak_bytes, (int, float)) and peak_bytes >= 0
        else "Unknown"
    )
    run_id = html.escape(str(assessment.get("run_id") or "Unknown"))
    text = html.escape(str(assessment.get("generated_text", "")), quote=False)
    revision = html.escape(str(assessment.get("model_revision", "Not recorded")))
    output = (
        f"### {html.escape(str(assessment.get('image_id', 'Image assessment')))}\n\n"
        f"**Reference labels:** {reference}\n\n**Predicted labels:** {predicted}\n\n"
        f"**Valid JSON:** {'Yes' if assessment.get('parse_success') else 'No'}"
        f" · **Exact label match:** {correctness} · **Latency:** {timing}\n\n"
        f"**Peak allocated GPU memory:** {memory} · **Run ID:** `{run_id}`\n\n"
        f"**Prompt:** {html.escape(str(assessment.get('prompt_id', 'Not recorded')))}\n\n"
        f"**Model revision:** `{revision}`\n\n**Generated response:**\n\n```json\n{text}\n```"
    )
    if assessment.get("qa_mock"):
        output = (
            "**Mocked CPU interface QA. These values are not model measurements.**\n\n" + output
        )
    if assessment.get("fallback_reason"):
        output = "**Live inference unavailable. Showing a completed saved result.**\n\n" + output
    return output


def concept_table(readouts: list[dict[str, Any]], protocol: str) -> list[list[Any]]:
    paired: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in readouts:
        if row.get("protocol") == protocol:
            key = (row.get("layer"), row.get("position"), row.get("class_name"))
            paired.setdefault(key, {})[row["method"]] = row
    result = []
    multiple = len({key[:2] for key in paired}) > 1
    order: dict[str, int] = {label: index for index, label in enumerate(EXPECTED_DAMAGE_CLASSES)}
    for key, methods in sorted(
        paired.items(),
        key=lambda item: (order.get(str(item[0][2]), 99), str(item[0][0]), str(item[0][1])),
    ):
        ordinary, jacobian = methods.get("ordinary", {}), methods.get("jacobian", {})
        label = f"{key[2]} (L{key[0]}, {key[1]})" if multiple else str(key[2])
        result.append(
            [
                label,
                ordinary.get("rank"),
                jacobian.get("rank"),
                round(ordinary["score"], 4) if "score" in ordinary else None,
                round(jacobian["score"], 4) if "score" in jacobian else None,
            ]
        )
    return result[:24]


def perturbation_table(rows: list[dict[str, Any]], strength: str) -> list[list[Any]]:
    selected = [
        row
        for row in rows
        if row.get("strength") is None or float(row["strength"]) == float(strength)
    ]
    order = {
        name: index
        for index, name in enumerate(
            ("baseline", "no_op", "zero_strength", "positive", "negative", "random")
        )
    }
    result = []
    for row in sorted(selected, key=lambda row: order.get(str(row.get("condition", "")), 99)):
        matched = "Not applicable"
        if row.get("condition") == "random":
            matched = (
                "Yes"
                if row.get("usable_for_beyond_random_sensitivity") is True
                else "Unusable"
                if row.get("usable_for_beyond_random_sensitivity") is False
                else "Not verified"
            )
        result.append(
            [
                str(row.get("condition", "unknown")).replace("_", " "),
                row.get("strength"),
                row.get("max_abs_logit_change"),
                row.get("l2_logit_change"),
                row.get("kl_baseline_to_changed"),
                row.get("actual_applied_intervention_norm", row.get("intervention_norm")),
                matched,
            ]
        )
    return result[:24]


def validate_upload(path: str | Path) -> Image.Image:
    """Verify original file bytes before decoding an uploaded PNG/JPEG."""
    source = Path(path)
    if source.stat().st_size > UPLOAD_BYTES:
        raise ValueError("Upload exceeds the 10 MiB limit")
    if source.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Select a PNG or JPEG image")
    try:
        with Image.open(source) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise ValueError("The file content must be PNG or JPEG")
            if image.width * image.height > 40_000_000:
                raise ValueError("Image dimensions exceed 40 megapixels")
            image.verify()
        with Image.open(source) as image:
            return image.convert("RGB").copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot decode the uploaded image") from exc


def load_authorized_image(root: Path, row: dict[str, Any]) -> Image.Image:
    relative = Path(row["relative_path"])
    source = (root / relative).resolve()
    if relative.is_absolute() or not source.is_relative_to(root.resolve()):
        raise ValueError("Invalid dataset image location")
    if row.get("split") == "test":
        raise ValueError("The test split remains frozen")
    expected_hash = row.get("source_content_sha256")
    if expected_hash and sha256_file(source) != expected_hash:
        raise ValueError("Image content differs from the audited manifest")
    with Image.open(source) as image:
        return image.convert("RGB").copy()


def saved_result(
    records: list[dict[str, Any]], image_id: str, prompt_id: str
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in records
        if row.get("record_type") == "predictions"
        and row.get("image_id") == image_id
        and row.get("prompt_id") == prompt_id
        and row.get("condition", "original") == "original"
    ]
    return max(
        candidates,
        key=lambda row: (
            row.get("split") == "validation",
            row.get("experiment_stage") == "baseline",
            str(row.get("run_id", "")),
        ),
        default=None,
    )


def build_app(
    artifact_root: Path, dataset_root: Path | None = None, manifest_path: Path | None = None
) -> Any:
    gr = importlib.import_module("gradio")
    from .models.qwen_vl import PINNED_QWEN_7B

    runs = load_completed_runs(artifact_root)
    records = [row for run in runs for row in run["records"]]
    inspection_records = primary_readouts(records, PINNED_QWEN_7B.model_revision)
    manifest = json.loads(manifest_path.read_text()) if manifest_path else {"images": []}
    frozen_test_hashes = {
        row["source_content_sha256"]
        for row in manifest["images"]
        if row.get("split") == "test" and row.get("source_content_sha256")
    }
    authorized = {
        row["identity"]: row
        for row in manifest["images"]
        if row["split"] != "test" and row.get("eligible")
    }
    ids = sorted(
        {
            str(row["image_id"])
            for row in records
            if row.get("record_type") == "predictions"
            and (not manifest_path or row.get("image_id") in authorized)
        }
    )
    validation_ids = {
        str(row["image_id"])
        for row in records
        if row.get("record_type") == "predictions"
        and row.get("split") == "validation"
        and row.get("experiment_stage") == "baseline"
    }
    perturb_ids = {
        str(row["image_id"])
        for row in records
        if row.get("record_type") == "perturbations" and row.get("split") == "validation"
    }
    default_id = next(
        iter(sorted(set(ids) & validation_ids & perturb_ids)),
        next(iter(sorted(set(ids) & validation_ids)), ids[0] if ids else None),
    )
    chosen_diagnostics = [
        row
        for row in records
        if row.get("record_type") == "perturbations" and row.get("image_id") == default_id
    ]
    layer_counts = Counter(
        int(row["layer"]) for row in chosen_diagnostics if row.get("layer") is not None
    )
    all_layers = sorted(
        {int(row["layer"]) for row in inspection_records if row.get("layer") is not None}
    )
    default_layer = (
        str(max(layer_counts, key=lambda value: (layer_counts[value], value)))
        if layer_counts
        else (str(all_layers[-1]) if all_layers else "All")
    )
    all_positions = sorted(
        {str(row["position"]) for row in inspection_records if row.get("position")}
    )
    default_position = (
        "pre_generation"
        if "pre_generation" in all_positions
        else (
            "final_user"
            if "final_user" in all_positions
            else all_positions[0]
            if all_positions
            else "All"
        )
    )
    measured_strengths = sorted(
        {
            float(row["strength"])
            for row in records
            if row.get("record_type") == "perturbations" and row.get("strength") is not None
        }
    )
    default_strength = (
        str(min(measured_strengths, key=lambda value: abs(value - 0.01)))
        if measured_strengths
        else "0.01"
    )
    runtime: Any = None
    export_cache = tempfile.TemporaryDirectory(prefix="vlm-demo-export-")

    def present(
        image: Any, payload: dict[str, Any], layer: str, position: str, strength: str
    ) -> tuple[Any, ...]:
        assessment = payload.get("assessment") or {
            "status": "No completed assessment for this selection"
        }
        readouts = payload.get("readouts") or []
        perturbations = payload.get("perturbations") or []
        checkpoints = sorted(
            {int(row["lens_prompts"]) for row in readouts if row.get("method") == "jacobian"}
        )
        norms = [row["residual_norm"] for row in readouts if row.get("residual_norm") is not None]
        if readouts:
            description = (
                f"Layer {layer}, position {position}. Residual norm {norms[0]:.3f}."
                if norms
                else f"Layer {layer}, position {position}."
            )
            description += (
                f" Jacobian lens: {checkpoints[-1]} fitting prompts."
                if checkpoints
                else " No compatible fitted Jacobian lens is available."
            )
            description += (
                " Scores are intermediate readout proxies. "
                "Closed-set prompts include the class names."
            )
        elif assessment.get("residual_norms"):
            live_norms = [
                row
                for row in assessment["residual_norms"]
                if (layer == "All" or str(row["layer"]) == layer)
                and (position == "All" or row["position"] == position)
            ]
            description = (
                "Live residuals captured. "
                + (
                    f"Selected residual norm: {live_norms[0]['residual_norm']:.3f}. "
                    if live_norms
                    else ""
                )
                + "Paired ordinary/Jacobian scores require a completed compatible analysis."
            )
        else:
            description = "No compatible completed readout for this selection."
        return (
            image,
            assessment,
            readouts or {"status": "No compatible completed readout for this selection"},
            perturbations or {"status": "No completed perturbation diagnostic for this selection"},
            payload,
            behavior_summary(assessment),
            concept_table(readouts, "closed_set"),
            concept_table(readouts, "label_free"),
            description,
            perturbation_table(perturbations, strength),
        )

    def inspect(
        image_id: str, prompt: str, layer: str, position: str, strength: str = default_strength
    ) -> tuple[Any, ...]:
        assessment = saved_result(records, image_id, prompt)
        image = None
        if dataset_root and image_id in authorized:
            try:
                image = load_authorized_image(dataset_root, authorized[image_id])
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
        readouts = [
            row
            for row in inspection_records
            if row["record_type"] == "readouts"
            and row.get("image_id") == image_id
            and row.get("behavior_prompt_id", row.get("prompt_id", prompt)) == prompt
            and (layer == "All" or str(row.get("layer")) == layer)
            and (position == "All" or row.get("position") == position)
        ]
        perturbations = [
            row
            for row in records
            if row["record_type"] == "perturbations"
            and row.get("image_id") == image_id
            and row.get("prompt_id", prompt) == prompt
            and (layer == "All" or str(row.get("layer")) == layer)
            and (position == "All" or row.get("position") == position)
        ]
        payload = sanitize_record(
            {
                "assessment": assessment,
                "readouts": readouts,
                "perturbations": perturbations,
                "mode": "completed precomputed measurements",
            }
        )
        return present(image, payload, layer, position, strength)

    def inspect_current(
        image_id: str,
        prompt: str,
        layer: str,
        position: str,
        strength: str,
        payload: dict[str, Any] | None,
    ) -> tuple[Any, ...]:
        if payload and payload.get("mode") == "live inference":
            return present(gr.skip(), payload, layer, position, strength)
        return inspect(image_id, prompt, layer, position, strength)

    def assess(upload: str | None, prompt: str, selected_id: str) -> tuple[Any, ...]:
        nonlocal runtime
        if upload is None and (not dataset_root or selected_id not in authorized):
            raise gr.Error("Upload a PNG/JPEG or select an authorized completed example")
        if upload and frozen_test_hashes and sha256_file(upload) in frozen_test_hashes:
            raise gr.Error("Uploaded file matches a record in the frozen test split")
        image = None
        try:
            if upload:
                image = validate_upload(upload)
            else:
                assert dataset_root is not None
                image = load_authorized_image(dataset_root, authorized[selected_id])
            from .experiments import ExperimentRuntime

            if runtime is None:
                runtime = ExperimentRuntime(PINNED_QWEN_7B, device="cuda")
            result = runtime.assess_image(image, prompt_id=prompt, capture=True)
            compact = result.pop("compact_activations", None)
            if compact is not None:
                residuals = compact["residuals"]
                result["residual_norms"] = [
                    {
                        "layer": int(layer),
                        "position": position,
                        "residual_norm": float(
                            residuals[layer_index, position_index].float().norm().cpu()
                        ),
                    }
                    for layer_index, layer in enumerate(compact["layers"])
                    for position_index, position in enumerate(compact["positions"])
                ]
            result["image_id"] = selected_id if upload is None else "user-upload"
            result["mode"] = "live inference"
            if upload is None:
                labels = authorized[selected_id]["labels"]
                result.update(
                    true_labels=labels,
                    exact_set_correct=bool(result["parse_success"])
                    and set(result["predicted_labels"]) == set(labels),
                )
            result = sanitize_record(result)
            return present(
                image.copy(),
                {"assessment": result, "mode": "live inference"},
                default_layer,
                default_position,
                default_strength,
            )
        except Exception as exc:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            fallback = saved_result(records, selected_id, prompt) if upload is None else None
            if fallback:
                output = inspect(
                    selected_id, prompt, default_layer, default_position, default_strength
                )
                output[1]["fallback_reason"] = type(exc).__name__
                return present(
                    output[0], output[4], default_layer, default_position, default_strength
                )
            if isinstance(exc, ValueError):
                raise gr.Error(str(exc)) from exc
            raise gr.Error(
                f"Live inference unavailable ({type(exc).__name__}). "
                "Use a completed precomputed example."
            ) from exc
        finally:
            if image is not None:
                image.close()

    def export(payload: dict[str, Any] | None) -> str:
        if not payload:
            raise gr.Error("Load or run an assessment before exporting")
        destination = Path(export_cache.name) / "result.json"
        destination.write_text(json.dumps(sanitize_record(payload), indent=2, allow_nan=False))
        return str(destination)

    layers = ["All", *[str(value) for value in sorted(set(all_layers) | set(layer_counts))]]
    positions = ["All", *all_positions]
    with gr.Blocks(
        title="CarDD Research Workbench", delete_cache=(3600, 3600), analytics_enabled=False
    ) as app:
        gr.Markdown(
            "# CarDD Research Workbench\n"
            "Qwen2.5-VL-7B assessment and completed internal measurements. "
            "Preliminary validation evidence. Semantic steering remains disabled."
        )
        with gr.Row():
            selected = gr.Dropdown(ids, value=default_id, label="Authorized completed image ID")
            prompt = gr.Dropdown(
                ["closed_v1", "closed_v2"], value="closed_v1", label="Frozen prompt"
            )
        upload = gr.File(
            label="User-owned or authorized PNG/JPEG, up to 10 MiB",
            file_types=[".png", ".jpg", ".jpeg"],
            type="filepath",
            height=140,
        )
        with gr.Row():
            saved_button = gr.Button("Load completed measurements", variant="primary")
            live_button = gr.Button("Run live assessment")
            reset_button = gr.Button("Reset")
        payload = gr.State()
        with gr.Tab("Real Image Assessment"):
            with gr.Row():
                image_out = gr.Image(
                    label="Private authorized image", type="pil", interactive=False
                )
                summary_out = gr.Markdown("Load a completed example or upload an image.")
        with gr.Tab("Layer Inspection"):
            with gr.Row():
                layer = gr.Dropdown(layers, value=default_layer, label="Layer")
                position = gr.Dropdown(positions, value=default_position, label="Position")
            layer_summary = gr.Markdown(
                "Select a completed example to inspect its representations."
            )
            gr.Markdown("### Label-free prompt\nCategory names are absent from this prompt.")
            label_free_table = gr.Dataframe(
                headers=[
                    "Concept",
                    "Ordinary rank",
                    "Jacobian rank",
                    "Ordinary score",
                    "Jacobian score",
                ],
                interactive=False,
                label="Label-free concept readouts",
            )
            gr.Markdown("### Closed-set prompt\nThis prompt includes all damage category names.")
            closed_table = gr.Dataframe(
                headers=[
                    "Concept",
                    "Ordinary rank",
                    "Jacobian rank",
                    "Ordinary score",
                    "Jacobian score",
                ],
                interactive=False,
                label="Closed-set concept readouts",
            )
        with gr.Tab("Perturbation Diagnostics"):
            gr.Markdown(
                "Baseline, no-op, zero-strength, positive, negative and matched random controls. "
                "A logit change measures sensitivity. Random controls marked unusable cannot "
                "support a comparison beyond random perturbations."
            )
            strength = gr.Dropdown(
                [str(value) for value in measured_strengths] or ["0.01"],
                value=default_strength,
                label="Measured strength (requested residual-norm fraction)",
            )
            perturb_table = gr.Dataframe(
                headers=[
                    "Control",
                    "Strength",
                    "Max logit change",
                    "L2 logit change",
                    "KL",
                    "Applied norm",
                    "Random match",
                ],
                interactive=False,
                label="Measured perturbation controls",
            )
        with gr.Accordion("Full measurement record and provenance", open=False):
            assessment_out = gr.JSON(label="Complete assessment")
            readouts_out = gr.JSON(label="Selected ordinary / Jacobian readouts and source run IDs")
            perturbations_out = gr.JSON(label="Completed numerical diagnostics")
        export_button = gr.Button("Export result JSON")
        download = gr.File(label="JSON export without image bytes or private paths")
        outputs = [
            image_out,
            assessment_out,
            readouts_out,
            perturbations_out,
            payload,
            summary_out,
            closed_table,
            label_free_table,
            layer_summary,
            perturb_table,
        ]
        selection_inputs = [selected, prompt, layer, position, strength]
        saved_button.click(inspect, selection_inputs, outputs)
        live_button.click(
            assess, [upload, prompt, selected], outputs, concurrency_limit=1, concurrency_id="gpu"
        )
        current_inputs = [*selection_inputs, payload]
        layer.change(inspect_current, current_inputs, outputs)
        position.change(inspect_current, current_inputs, outputs)
        strength.change(inspect_current, current_inputs, outputs)
        export_button.click(export, [payload], [download])
        reset_button.click(
            lambda: (
                None,
                None,
                {},
                {},
                {},
                None,
                "Load a completed example or upload an image.",
                [],
                [],
                "Select a completed example to inspect its representations.",
                [],
                None,
            ),
            outputs=[upload, *outputs, download],
        )
    app.queue(default_concurrency_limit=1, max_size=8)
    app._vlm_export_cache = export_cache
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--port", default=7860, type=int)
    args = parser.parse_args(argv)
    if bool(args.dataset_root) != bool(args.manifest):
        parser.error("--dataset-root and --manifest must be provided together")
    app = build_app(args.artifact_root, args.dataset_root, args.manifest)
    app.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        max_file_size="10mb",
        show_error=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
