"""Frozen full-vocabulary sparse audit on saved, label-free CarDD train states."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import shutil
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .analysis import load_unembedding
from .artifacts import atomic_write_json, collect_code_provenance, sha256_file, stable_hash
from .concepts import validate_spec
from .data.manifest import _inside_git_worktree
from .jspace import (
    JSpaceError,
    SparseDecomposition,
    build_token_dictionary,
    decoded_tokens,
    eligible_token_ids,
    nonnegative_gradient_pursuit,
)

LAYERS = (19, 22, 26)
SPARSITIES = (5, 10, 25)
PROMPTS = ("label_free_v1", "label_free_v2")
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


def tensor_material_sha256(value: Tensor, chunk_rows: int = 4096) -> str:
    """Hash actual ordered tensor bytes, shape and dtype without a dense disk copy."""
    tensor = value.detach().contiguous()
    digest = hashlib.sha256()
    digest.update(stable_hash({"shape": list(tensor.shape), "dtype": str(tensor.dtype)}).encode())
    if not tensor.ndim:
        tensor = tensor.reshape(1)
    for start in range(0, tensor.shape[0], chunk_rows):
        raw = tensor[start : start + chunk_rows].cpu().contiguous().view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def dictionary_provenance(
    dictionary: Tensor, head: Tensor, gain: Tensor, ids: Tensor, jacobian: Tensor | None
) -> dict[str, Any]:
    return {
        "dictionary_material_sha256": tensor_material_sha256(dictionary),
        "unembedding_material_sha256": tensor_material_sha256(head),
        "rms_gain_material_sha256": tensor_material_sha256(gain),
        "eligible_ids_material_sha256": tensor_material_sha256(ids),
        "jacobian_material_sha256": tensor_material_sha256(jacobian)
        if jacobian is not None
        else None,
        "transport": "J identity" if jacobian is None else "saved J100",
        "orientation": "unit rows of (W_U * learned_final_RMS_gain) @ J",
        "dtype": str(dictionary.dtype),
        "shape": list(dictionary.shape),
        "normalization": "L2 row unit; final scalar RMS normalization omitted",
    }


def exhaustive_nonnegative_oracle(target: Tensor, dictionary: Tensor, k: int) -> float:
    """Exact tiny support enumeration; boundary optima occur in smaller subsets."""
    if dictionary.shape[0] > 12 or k > 4:
        raise ValueError("exhaustive oracle is restricted to at most 12 rows and k<=4")
    vector, rows = target.double().cpu(), dictionary.double().cpu()
    best = float(torch.linalg.vector_norm(vector))
    for count in range(1, min(k, len(rows)) + 1):
        for support in itertools.combinations(range(len(rows)), count):
            active = rows[list(support)].T
            coefficients = torch.linalg.lstsq(active, vector).solution
            if bool(coefficients.ge(-1e-10).all()):
                error = float(torch.linalg.vector_norm(vector - active @ coefficients.clamp_min(0)))
                best = min(best, error)
    return best


def audit_sparse_pursuit() -> dict[str, Any]:
    """Audit mathematics and report greedy gaps rather than assuming global optimality."""
    head = torch.tensor([[1.0, 2.0], [-1.0, 1.0], [2.0, -1.0]])
    gain, ids = torch.tensor([2.0, 0.5]), torch.arange(3)
    jacobian = torch.tensor([[2.0, 1.0], [-0.5, 1.0]])
    actual = build_token_dictionary(head, gain, ids, jacobian=jacobian, device="cpu")
    expected = (head * gain) @ jacobian
    expected /= torch.linalg.vector_norm(expected, dim=1, keepdim=True)
    torch.testing.assert_close(actual, expected)
    ordinary = build_token_dictionary(head, gain, ids, jacobian=None, device="cpu")
    identity = build_token_dictionary(head, gain, ids, jacobian=torch.eye(2), device="cpu")
    torch.testing.assert_close(identity, ordinary, rtol=0, atol=0)
    examples = []
    for seed in (17, 18, 19):
        generator = torch.Generator().manual_seed(seed)
        dictionary = torch.randn(8, 4, generator=generator)
        dictionary /= torch.linalg.vector_norm(dictionary, dim=1, keepdim=True)
        target = torch.randn(4, generator=generator)
        full = nonnegative_gradient_pursuit(
            target, dictionary, torch.arange(8), k=2, scan_chunk_size=8
        )
        chunked = nonnegative_gradient_pursuit(
            target, dictionary, torch.arange(8), k=2, scan_chunk_size=3
        )
        if full.token_ids != chunked.token_ids:
            raise AssertionError("chunked and full scans selected different toy support")
        torch.testing.assert_close(full.component, chunked.component)
        torch.testing.assert_close(full.component + full.remainder, target)
        if not all(value >= 0 for value in full.coefficients):
            raise AssertionError("nonnegative pursuit returned a negative coefficient")
        oracle = exhaustive_nonnegative_oracle(target, dictionary, 2)
        examples.append(
            {
                "seed": seed,
                "greedy_error_l2": full.reconstruction_error_l2,
                "exhaustive_error_l2": oracle,
                "optimization_gap_l2": full.reconstruction_error_l2 - oracle,
                "solver": full.solver_diagnostics,
            }
        )
    return {
        "passed": True,
        "orientation": "passed",
        "identity": "passed",
        "nonnegative_coefficients": "passed",
        "reconstruction_identity": "passed",
        "chunked_full_scan_agreement": "passed",
        "tiny_exhaustive_examples": examples,
        "interpretation": "Greedy sparse pursuit is a heuristic, not a global optimizer",
    }


def load_train_states(
    run: Path, cohort: Path, count: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read only frozen train-prefix label-free captures; never open test states."""
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] != "completed" or manifest["resources"]["model_revision"] != REVISION:
        raise ValueError("requires an immutable completed pinned-model train run")
    selection = json.loads(cohort.read_text())
    content = {key: value for key, value in selection.items() if key != "cohort_sha256"}
    if selection.get("cohort_sha256") != stable_hash(content):
        raise ValueError("frozen cohort hash mismatch")
    if selection.get("split") != "train" or selection.get("seed") != 17:
        raise ValueError("sparse states require the frozen seed17 train ordering")
    ordering = selection["image_ids"][:count]
    if len(ordering) != count or any(not value.startswith("train:") for value in ordering):
        raise ValueError("insufficient or non-train frozen prefix")
    selected, cells = set(ordering), {}
    for line in (run / "predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["image_id"] not in selected:
            continue
        if row.get("split") != "train" or row.get("condition", "original") != "original":
            raise ValueError("selected source is not an original train state")
        relative = Path(row["label_free_activation_file"])
        path = (run / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(run.resolve()):
            raise ValueError("capture path escapes its run")
        compact = torch.load(path, map_location="cpu", weights_only=True)
        if (
            compact["model_revision"] != REVISION
            or compact["processor_revision"] != REVISION
            or compact["hook_location"] != "post_decoder_block_pre_rmsnorm"
        ):
            raise ValueError("incompatible capture provenance")
        prompt = compact["prompt_id"]
        if prompt not in PROMPTS:
            raise ValueError("source must be a saved label-free prompt")
        key = (row["image_id"], prompt)
        if key in cells:
            raise ValueError("duplicate source state")
        position = compact["positions"].index("pre_generation")
        cells[key] = {
            "base_image_id": row["image_id"],
            "prompt_id": prompt,
            "true_labels": row["true_labels"],
            "capture_sha256": sha256_file(path),
            "states": {
                layer: compact["residuals"][compact["layers"].index(layer), position].float()
                for layer in LAYERS
            },
        }
    required = [(identity, prompt) for identity in ordering for prompt in PROMPTS]
    if set(cells) != set(required):
        raise ValueError("frozen prefix lacks one of its two saved label-free captures")
    return [cells[key] for key in required], selection


def sparse_metrics(
    result: SparseDecomposition,
    target: Tensor,
    dictionary: Tensor,
    ids: Tensor,
    labels: list[str],
    spec: dict[str, Any],
) -> dict[str, Any]:
    indices = torch.searchsorted(ids.cpu(), torch.tensor(result.token_ids))
    active = dictionary.index_select(0, indices.to(dictionary.device))
    gram = (active @ active.T).cpu()
    off_diagonal = gram[~torch.eye(len(gram), dtype=torch.bool)]
    component, original = result.component.float(), target.float().cpu()
    positive_ids = {token for label in labels for token in spec["concepts"][label]["token_ids"]}
    hits = len(set(result.token_ids) & positive_ids)
    concept_tokens = torch.tensor(sorted(positive_ids), dtype=torch.long)
    locations = torch.searchsorted(ids.cpu(), concept_tokens)
    eligible_hits = int((ids.cpu()[locations.clamp_max(len(ids) - 1)] == concept_tokens).sum())
    fraction = hits / len(result.token_ids)
    chance = eligible_hits / len(ids)
    return {
        "relative_error_l2": result.relative_error,
        "reconstruction_error_l2": result.reconstruction_error_l2,
        "target_norm": float(torch.linalg.vector_norm(original)),
        "component_norm": float(torch.linalg.vector_norm(component)),
        "target_component_cosine": float(
            torch.nn.functional.cosine_similarity(original, component, dim=0)
        ),
        "support_size": len(result.token_ids),
        "token_ids": list(result.token_ids),
        "coefficients": list(result.coefficients),
        "coefficient_l1": sum(result.coefficients),
        "support_pairwise_cosine_mean": float(off_diagonal.mean())
        if off_diagonal.numel()
        else None,
        "positive_damage_token_hits": hits,
        "positive_damage_token_fraction": fraction,
        "eligible_positive_damage_token_fraction": chance,
        "positive_damage_token_enrichment": fraction / chance if chance else None,
        "solver": result.solver_diagnostics,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    supports: dict[tuple[Any, ...], dict[str, set[int]]] = defaultdict(dict)
    failures = [row for row in rows if row["status"] != "completed"]
    for row in rows:
        if row["status"] != "completed":
            continue
        groups[(row["method"], row["layer"], row["k"])].append(row)
        supports[(row["base_image_id"], row["method"], row["layer"], row["k"])][
            row["prompt_id"]
        ] = set(row["token_ids"])
    stability: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for (_, method, layer, k), prompts in supports.items():
        if set(prompts) == set(PROMPTS):
            left, right = [prompts[prompt] for prompt in PROMPTS]
            stability[(method, layer, k)].append(len(left & right) / len(left | right))
    metrics = (
        "relative_error_l2",
        "target_component_cosine",
        "support_size",
        "coefficient_l1",
        "support_pairwise_cosine_mean",
        "positive_damage_token_enrichment",
    )
    summaries = []
    for (method, layer, k), cells in sorted(groups.items()):
        entry: dict[str, Any] = {"method": method, "layer": layer, "k": k, "n": len(cells)}
        for metric in metrics:
            values = [cell[metric] for cell in cells if cell[metric] is not None]
            entry[metric + "_mean"] = float(np.mean(values)) if values else None
            entry[metric + "_median"] = float(np.median(values)) if values else None
        agreement = stability[(method, layer, k)]
        entry["between_prompt_support_jaccard_mean"] = (
            float(np.mean(agreement)) if agreement else None
        )
        entry["n_prompt_pairs"] = len(agreement)
        entry["all_corrections_converged_fraction"] = float(
            np.mean([cell["solver"]["all_corrections_converged"] for cell in cells])
        )
        summaries.append(entry)
    return {
        "groups": summaries,
        "completed_cells": len(rows) - len(failures),
        "failed_cells": len(failures),
        "failures": failures,
        "enrichment_caveat": "Uniform-vocabulary diagnostic; not a calibrated null model",
        "coherence_caveat": "Pairwise geometric direction cosine; not semantic coherence",
        "remainder_caveat": "Remainder is not guaranteed orthogonal or non-workspace",
    }


def run(args: argparse.Namespace) -> Path:
    from dataclasses import asdict

    from jlens.lens import JacobianLens  # type: ignore[import-untyped]
    from transformers import AutoTokenizer

    started = time.perf_counter()
    torch.set_num_threads(args.torch_threads)
    if args.images != 120 or args.expand not in (0, 600) or args.benchmark_cells < 50:
        raise ValueError("approved scope starts at120, optionally expands600, benchmarks>=50")
    if not 0 < args.budget_seconds <= 10800:
        raise ValueError("sparse stage budget must be positive and at most3hours")
    if _inside_git_worktree(args.output / "manifest.json") or args.output.is_symlink():
        raise ValueError("private source-state vectors must remain outside Git")
    if args.output.exists():
        raise ValueError("output must be a new immutable run directory")
    args.output.mkdir(parents=True)
    if shutil.disk_usage(args.output).free < 2 * 1024**3 + 16 * 1024**2:
        raise ValueError("sparse stage cannot start below2GiB reserve plus checkpoint headroom")
    audit = audit_sparse_pursuit()
    atomic_write_json(args.output / "audit.json", audit)
    cells, cohort = load_train_states(args.run, args.cohort, max(args.images, args.expand))
    spec = json.loads((args.run / "concept-spec.json").read_text())
    validate_spec(spec, REVISION)
    metadata = json.loads(args.lens.with_suffix(".json").read_text())
    if (
        metadata["sha256"] != sha256_file(args.lens)
        or metadata["protocol_sha256"] != stable_hash(metadata["protocol"])
        or metadata["protocol"]["model_revision"] != REVISION
        or metadata["n_prompts"] != 100
    ):
        raise ValueError("requires an intact pinned J100 checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=REVISION)
    gain, head, _, _ = load_unembedding(args.model_id, REVISION, args.device)
    ids = eligible_token_ids(head.shape[0], len(tokenizer), set(tokenizer.all_special_ids))
    torch.save(ids, args.output / "eligible-token-ids.pt")
    lens = JacobianLens.load(str(args.lens))
    ordinary = build_token_dictionary(head, gain, ids, jacobian=None, device=args.device)
    shared_hashes = {
        "unembedding_material_sha256": tensor_material_sha256(head),
        "rms_gain_material_sha256": tensor_material_sha256(gain),
        "eligible_ids_material_sha256": tensor_material_sha256(ids),
    }
    dictionaries: dict[str, Any] = {
        "ordinary": {
            **shared_hashes,
            "dictionary_material_sha256": tensor_material_sha256(ordinary),
            "orientation": "unit rows of (W_U * learned_final_RMS_gain) @ identity",
            "shape": list(ordinary.shape),
            "dtype": str(ordinary.dtype),
        }
    }
    atomic_write_json(args.output / "concept-spec.json", spec)
    configuration = {
        "stage": "followup_sparse",
        "images_initial": 120,
        "images_expansion_candidate": args.expand,
        "layers": list(LAYERS),
        "prompts": list(PROMPTS),
        "k": list(SPARSITIES),
        "position": "pre_generation",
        "methods": ["ordinary", "jacobian"],
        "seed": 17,
        "cohort_sha256": cohort["cohort_sha256"],
        "lens_sha256": metadata["sha256"],
        "budget_seconds": args.budget_seconds,
        "benchmark_cells": args.benchmark_cells,
        "eligible_policy": "All tokenizer IDs except declared special IDs; undefined "
        "padded output rows excluded; nonspecial tool/code tokens retained",
        "eligible_tokens": len(ids),
        "test_split_used": False,
    }
    manifest = {
        "schema_version": 1,
        "run_id": args.output.name,
        "status": "running",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config": configuration,
        "config_hash": stable_hash(configuration),
        "code": asdict(collect_code_provenance(Path(__file__).resolve().parents[2])),
        "model_revision": REVISION,
        "source_run_id": args.run.name,
    }
    atomic_write_json(args.output / "manifest.json", manifest)
    rows: list[dict[str, Any]] = []
    done: set[tuple[Any, ...]] = set()
    vector_rows: list[Tensor] = []
    pending: list[dict[str, Any]] = []
    part = 0
    selected_images = args.images
    admission: dict[str, Any] = {}

    def flush() -> None:
        nonlocal part
        if not pending:
            return
        name = f"vectors-{part:05d}.pt"
        torch.save(torch.stack(vector_rows) if vector_rows else torch.empty(0), args.output / name)
        with (args.output / "cells.jsonl").open("a") as stream:
            for row in pending:
                row["vector_file"] = name if row["status"] == "completed" else None
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        pending.clear()
        vector_rows.clear()
        part += 1

    def evaluate(cell: dict[str, Any], layer: int, method: str, dictionary: Tensor, k: int) -> None:
        key = (cell["base_image_id"], cell["prompt_id"], layer, method, k)
        if key in done:
            return
        target = cell["states"][layer]
        row = {
            "base_image_id": cell["base_image_id"],
            "prompt_id": cell["prompt_id"],
            "layer": layer,
            "method": method,
            "k": k,
            "position": "pre_generation",
            "capture_sha256": cell["capture_sha256"],
            "true_labels": cell["true_labels"],
        }
        cell_started = time.perf_counter()
        try:
            result = nonnegative_gradient_pursuit(
                target, dictionary, ids, k=k, scan_chunk_size=len(ids)
            )
            row.update(sparse_metrics(result, target, dictionary, ids, cell["true_labels"], spec))
            row.update(
                {
                    "status": "completed",
                    "decoded_tokens": decoded_tokens(tokenizer, result.token_ids),
                    "vector_index": len(vector_rows),
                }
            )
            vector_rows.append(torch.stack((result.component, result.remainder)))
        except (JSpaceError, RuntimeError) as error:
            row.update({"status": "failed", "error": str(error)[:500]})
        row["seconds"] = time.perf_counter() - cell_started
        rows.append(row)
        pending.append(row)
        done.add(key)
        if len(pending) >= 50:
            flush()
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "cells": len(rows),
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                ),
                flush=True,
            )

    stopped = None
    try:
        for layer in LAYERS:
            jacobian = lens.jacobians[layer].float().to(args.device)
            jdict = build_token_dictionary(head, gain, ids, jacobian=jacobian, device=args.device)
            dictionaries[f"jacobian-layer{layer}"] = {
                **shared_hashes,
                "dictionary_material_sha256": tensor_material_sha256(jdict),
                "jacobian_material_sha256": tensor_material_sha256(jacobian),
                "shape": list(jdict.shape),
                "dtype": str(jdict.dtype),
                "orientation": "unit rows of (W_U * learned_final_RMS_gain) @ J",
            }
            atomic_write_json(args.output / "dictionaries.json", dictionaries)
            if layer == LAYERS[0]:
                for cell, method, k in itertools.product(
                    cells[:18], ("ordinary", "jacobian"), SPARSITIES
                ):
                    if time.perf_counter() - started >= args.budget_seconds:
                        stopped = "stage budget reached during benchmark"
                        break
                    evaluate(cell, layer, method, ordinary if method == "ordinary" else jdict, k)
                    if len(rows) >= args.benchmark_cells:
                        break
                if stopped:
                    break
                elapsed = time.perf_counter() - started
                mean_seconds = float(np.mean([row["seconds"] for row in rows]))
                candidate_cells = args.expand * 2 * len(LAYERS) * 2 * len(SPARSITIES)
                projected = elapsed * 3 + candidate_cells * mean_seconds * 1.25
                expected_bytes = candidate_cells * (2 * head.shape[1] * 4 + 12_000)
                disk_free = shutil.disk_usage(args.output).free
                accepted = bool(
                    args.expand
                    and projected <= args.budget_seconds
                    and disk_free - expected_bytes >= 2 * 1024**3
                )
                selected_images = args.expand if accepted else args.images
                admission = {
                    "benchmark_cells": len(rows),
                    "mean_cell_seconds": mean_seconds,
                    "elapsed_including_setup_seconds": elapsed,
                    "projected_expansion_seconds_with25percent_cell_buffer": projected,
                    "projected_expansion_artifact_bytes": expected_bytes,
                    "free_disk_bytes": disk_free,
                    "expansion_admitted": accepted,
                    "selected_images": selected_images,
                }
                atomic_write_json(args.output / "admission.json", admission)
                print(json.dumps({"event": "admission", **admission}), flush=True)
            for cell, method, k in itertools.product(
                cells[: selected_images * 2], ("ordinary", "jacobian"), SPARSITIES
            ):
                if time.perf_counter() - started >= args.budget_seconds:
                    stopped = "stage budget reached"
                    break
                if len(rows) % 50 == 0 and shutil.disk_usage(args.output).free < (
                    2 * 1024**3 + 16 * 1024**2
                ):
                    stopped = "2GiB disk reserve reached"
                    break
                evaluate(cell, layer, method, ordinary if method == "ordinary" else jdict, k)
            del jdict, jacobian
            if stopped:
                break
    finally:
        flush()
        summary = summarize(rows)
        expected = selected_images * 2 * len(LAYERS) * 2 * len(SPARSITIES)
        summary.update(
            {
                "selected_images": selected_images,
                "unique_source_states_expected": selected_images * 2 * len(LAYERS),
                "expected_cells": expected,
                "attempted_cells": len(rows),
                "missing_cells": expected - len(rows),
                "elapsed_seconds": time.perf_counter() - started,
                "stop_reason": stopped,
                "admission": admission,
            }
        )
        atomic_write_json(args.output / "summary.json", summary)
        manifest.update(
            {
                "status": "completed" if len(rows) == expected else "interrupted",
                "updated_at_utc": datetime.now(UTC).isoformat(),
                "diagnostic": stopped,
            }
        )
        atomic_write_json(args.output / "manifest.json", manifest)
    return Path(args.output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--lens", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--images", type=int, default=120)
    parser.add_argument("--expand", type=int, default=600)
    parser.add_argument("--budget-seconds", type=float, default=10800)
    parser.add_argument("--benchmark-cells", type=int, default=50)
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args()
    if args.audit_only:
        print(json.dumps(audit_sparse_pursuit(), indent=2))
    else:
        if any(getattr(args, field) is None for field in ("run", "cohort", "lens", "output")):
            parser.error("--run, --cohort, --lens, --output required for the actual study")
        print(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
