"""Private localhost CarDD assessment and measured representation inspection."""

from __future__ import annotations

import argparse
import importlib
import json
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from .artifacts import sha256_file
from .reporting import load_completed_runs, sanitize_record

UPLOAD_BYTES = 10 * 1024 * 1024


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
    return next(
        (
            row
            for row in records
            if row.get("record_type") == "predictions"
            and row.get("image_id") == image_id
            and row.get("prompt_id") == prompt_id
            and row.get("condition", "original") == "original"
        ),
        None,
    )


def build_app(
    artifact_root: Path, dataset_root: Path | None = None, manifest_path: Path | None = None
) -> Any:
    gr = importlib.import_module("gradio")

    runs = load_completed_runs(artifact_root)
    records = [row for run in runs for row in run["records"]]
    manifest = json.loads(manifest_path.read_text()) if manifest_path else {"images": []}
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
    runtime: Any = None
    export_cache = tempfile.TemporaryDirectory(prefix="vlm-demo-export-")

    def inspect(
        image_id: str, prompt: str, layer: str, position: str
    ) -> tuple[Any, Any, Any, Any, Any]:
        assessment = saved_result(records, image_id, prompt)
        image = None
        if dataset_root and image_id in authorized:
            try:
                image = load_authorized_image(dataset_root, authorized[image_id])
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
        readouts = [
            row
            for row in records
            if row["record_type"] == "readouts"
            and row.get("image_id") == image_id
            and row.get("behavior_prompt_id", row.get("prompt_id", prompt)) == prompt
            and (layer == "All" or str(row.get("layer")) == layer)
            and (position == "All" or row.get("position") == position)
        ]
        perturbations = [
            row
            for row in records
            if row["record_type"] == "perturbations" and row.get("image_id") == image_id
        ]
        payload = sanitize_record(
            {
                "assessment": assessment,
                "readouts": readouts,
                "perturbations": perturbations,
                "mode": "completed precomputed measurements",
            }
        )
        return (
            image,
            payload["assessment"] or {"status": "No completed assessment for this selection"},
            payload["readouts"] or {"status": "No compatible completed readout for this selection"},
            payload["perturbations"]
            or {"status": "No completed perturbation diagnostic for this selection"},
            payload,
        )

    def assess(upload: str | None, prompt: str, selected_id: str) -> tuple[Any, Any, Any, Any, Any]:
        nonlocal runtime
        if upload is None and (not dataset_root or selected_id not in authorized):
            raise gr.Error("Upload a PNG/JPEG or select an authorized completed example")
        image = None
        try:
            if upload:
                image = validate_upload(upload)
            else:
                assert dataset_root is not None
                image = load_authorized_image(dataset_root, authorized[selected_id])
            from .experiments import ExperimentRuntime
            from .models.qwen_vl import PINNED_QWEN_7B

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
            return (
                image.copy(),
                result,
                {
                    "status": (
                        "Live residual norms appear in the assessment. Select a completed "
                        "example for paired ordinary/Jacobian measurements."
                    )
                },
                {
                    "status": (
                        "Semantic steering remains disabled. "
                        "Select completed perturbation diagnostics."
                    )
                },
                {"assessment": result},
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
                output = inspect(selected_id, prompt, "All", "All")
                output[1]["fallback_reason"] = type(exc).__name__
                return output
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

    layers = [
        "All",
        *sorted({str(row["layer"]) for row in records if row.get("layer") is not None}, key=int),
    ]
    positions = ["All", *sorted({str(row["position"]) for row in records if row.get("position")})]
    with gr.Blocks(
        title="CarDD Research Workbench", delete_cache=(3600, 3600), analytics_enabled=False
    ) as app:
        gr.Markdown(
            "# CarDD Research Workbench\n"
            "Qwen2.5-VL-7B assessment and completed internal measurements. "
            "Preliminary validation evidence. Semantic steering remains disabled."
        )
        with gr.Row():
            selected = gr.Dropdown(
                ids, value=ids[0] if ids else None, label="Authorized completed image ID"
            )
            prompt = gr.Dropdown(
                ["closed_v1", "closed_v2"], value="closed_v1", label="Frozen prompt"
            )
        upload = gr.File(
            label="User-owned or authorized PNG/JPEG, up to 10 MiB",
            file_types=[".png", ".jpg", ".jpeg"],
            type="filepath",
        )
        with gr.Row():
            saved_button = gr.Button("Load completed measurements", variant="primary")
            live_button = gr.Button("Run live assessment")
            reset_button = gr.Button("Reset")
        payload = gr.State()
        with gr.Tab("Real Image Assessment"):
            image_out = gr.Image(label="Private authorized image", type="pil")
            assessment_out = gr.JSON(label="Assessment, correctness, runtime and provenance")
        with gr.Tab("Layer Inspection"):
            with gr.Row():
                layer = gr.Dropdown(layers, value="All", label="Layer")
                position = gr.Dropdown(positions, value="All", label="Position")
            readouts_out = gr.JSON(
                label="Ordinary / Jacobian concept scores, ranks, norms and lens provenance"
            )
        with gr.Tab("Perturbation Diagnostics"):
            gr.Markdown(
                "Baseline, no-op, zero-strength, positive, negative and matched random controls. "
                "A logit change measures sensitivity."
            )
            perturbations_out = gr.JSON(label="Completed numerical diagnostics")
        export_button = gr.Button("Export result JSON")
        download = gr.File(label="JSON export without image bytes or private paths")
        outputs = [image_out, assessment_out, readouts_out, perturbations_out, payload]
        saved_button.click(inspect, [selected, prompt, layer, position], outputs)
        live_button.click(
            assess, [upload, prompt, selected], outputs, concurrency_limit=1, concurrency_id="gpu"
        )
        layer.change(inspect, [selected, prompt, layer, position], outputs)
        position.change(inspect, [selected, prompt, layer, position], outputs)
        export_button.click(export, [payload], [download])
        reset_button.click(
            lambda: (None, None, {}, {}, {}, None, None),
            outputs=[
                upload,
                image_out,
                assessment_out,
                readouts_out,
                perturbations_out,
                payload,
                download,
            ],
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
