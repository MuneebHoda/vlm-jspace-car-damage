"""A9 resumable positional Jacobians; every saved row chunk is immutable."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from .artifacts import atomic_write_json
from .compact_report import load_artifact
from .compact_transport import _deterministic_gradients, transport_rows
from .experiments import prepared_input_hash
from .followup_sparse import tensor_material_sha256
from .jspace import build_token_dictionary
from .models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from .models.restoration import prefix_token_groups
from .position_storage import ready, save_numerical
from .position_study import VARIANTS, CompletionBudget, position_sets, reduce_gradient


def rows(
    runtime: Any, prepared: Any, variant: str, dimensions: list[int], check: Any
) -> tuple[torch.Tensor, dict[str, Any]]:
    length = prepared.model_inputs["input_ids"].shape[1]
    if not prepared.model_inputs["attention_mask"].eq(1).all() or any(
        p.requires_grad for p in runtime.model.parameters()
    ):
        raise ValueError("frozen model and unpadded single-prefix input required")
    images = list(prefix_token_groups(prepared)["image"])
    source_positions, targets = position_sets(length, images, variant)
    started = time.perf_counter()
    specs = [ResidualHookSpec("source", 0), ResidualHookSpec("target", 27)]
    with (
        _deterministic_gradients(True),
        torch.enable_grad(),
        scoped_decoder_residual_hooks(
            runtime.architecture.decoder_blocks, specs, mode="gradient", gradient_root_layer=0
        ) as trace,
    ):
        check()
        runtime.model.model(**prepared.on(runtime.device), use_cache=False, return_dict=True)
        result = reduce_gradient(
            trace.activations["source"],
            trace.activations["target"],
            source_positions,
            targets,
            dimensions,
        )
    if runtime.device.type == "cuda":
        torch.cuda.synchronize(runtime.device)
    return result, {
        "seconds": time.perf_counter() - started,
        "dimensions": dimensions,
        "source_positions": source_positions,
        "target_positions": targets,
        "input_sha256": prepared_input_hash(prepared),
        "variant": variant,
        "orientation": "target_by_source",
        "source_layer": 0,
        "target_layer": 27,
        "final_norm_in_jacobian": False,
        "target_reduction": "sum",
        "source_reduction": "mean",
    }


def fit(
    runtime: Any, contexts: list[Any], root: Path, ids: torch.Tensor, budget: CompletionBudget
) -> dict[str, torch.Tensor]:
    dictionaries = {}
    for variant in VARIANTS:
        matrices = []
        for index, prepared in enumerate(contexts):
            directory = root / "fit" / variant / str(index)
            directory.mkdir(parents=True, exist_ok=True)
            probe_path = directory / "probe.pt"
            if not ready(probe_path):
                probe, info = rows(runtime, prepared, variant, list(range(64)), budget.check)
                replay, _ = rows(runtime, prepared, variant, [0, 1, 2, 3], budget.check)
                if not torch.allclose(probe[:4], replay, rtol=0, atol=1e-6):
                    raise ValueError("A9 deterministic positional gradient probe differs")
                legacy = None
                if variant == "pooled_pooled":
                    legacy, _ = transport_rows(
                        runtime,
                        prepared,
                        [0, 1, 2, 3],
                        deterministic_backward=True,
                        check=budget.check,
                    )
                    if not torch.allclose(probe[:4], legacy, rtol=0, atol=1e-6):
                        raise ValueError("pooled estimator differs from original transport")
                save_numerical(
                    probe_path,
                    {"probe": probe, "replay": replay, "legacy": legacy, "metadata": info},
                )
            chunks = []
            for first in range(0, 3584, 64):
                budget.check()
                path = directory / f"rows-{first:04d}.pt"
                if not ready(path):
                    value, metadata = rows(
                        runtime, prepared, variant, list(range(first, first + 64)), budget.check
                    )
                    save_numerical(path, {"rows": value, "metadata": metadata})
                payload = load_artifact(path)
                if payload["metadata"]["input_sha256"] != prepared_input_hash(prepared) or payload[
                    "metadata"
                ]["dimensions"] != list(range(first, first + 64)):
                    raise ValueError("resumed positional row lineage differs")
                chunks.append(payload["rows"])
                atomic_write_json(
                    root / "progress.json",
                    {
                        "phase": "fitting",
                        "variant": variant,
                        "context": index,
                        "completed_rows": first + 64,
                        "elapsed_time_is_not_a_stop_rule": True,
                    },
                )
            matrix = torch.cat(chunks)
            probe_record = load_artifact(probe_path)
            if matrix.shape != (3584, 3584) or not torch.allclose(
                matrix[:64], probe_record["probe"], rtol=0, atol=1e-6
            ):
                raise ValueError("full positional matrix differs from independent probe")
            save_numerical(
                directory / "matrix.pt", {"matrix": matrix, "variant": variant, "context": index}
            )
            matrices.append(matrix)
        average = torch.zeros_like(matrices[0])
        for matrix in matrices:
            average += matrix / 6
        save_numerical(
            root / "transports" / (variant + ".pt"),
            {
                "matrix": average,
                "variant": variant,
                "context_count": 6,
                "context_rule": "equal_three_photos_two_prompts",
                "position_estimator": "reference_position_rule"
                if variant == "pooled_pooled"
                else "explicit_alternative_position_rule",
            },
        )
        path = root / "dictionaries" / (variant + ".pt")
        if not ready(path):
            dictionary = build_token_dictionary(
                runtime.model.get_output_embeddings().weight,
                runtime.architecture.final_norm.weight,
                ids,
                jacobian=average,
                device=runtime.device,
            )
            save_numerical(
                path,
                {
                    "dictionary": dictionary.cpu(),
                    "eligible_ids": ids,
                    "variant": variant,
                    "transport_material_sha256": tensor_material_sha256(average),
                },
            )
        payload = load_artifact(path)
        if not torch.equal(payload["eligible_ids"], ids) or payload[
            "transport_material_sha256"
        ] != tensor_material_sha256(average):
            raise ValueError("positional dictionary lineage differs")
        dictionaries[variant] = payload["dictionary"].to(runtime.device)
    return dictionaries
