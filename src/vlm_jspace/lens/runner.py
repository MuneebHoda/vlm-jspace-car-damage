"""Full-width upstream J-Lens fits with frozen corpus prefixes and strict resumes."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import logging
import os
import re
import tempfile
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

import torch

from ..artifacts import (
    ExecutionProvenance,
    LensFitProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    atomic_write_json,
    collect_code_provenance,
    sha256_file,
    stable_hash,
)
from ..concepts import freeze_concepts

JLENS_REVISION = "581d398613e5602a5af361e1c34d3a92ea82ba8e"
CORPUS_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CHECKPOINTS = (1, 5, 10, 25, 50, 100)
ROOT = Path(__file__).resolve().parents[3]


def source_layers(n_layers: int) -> list[int]:
    """Eight evenly spaced post-block sources strictly below the final block."""
    if n_layers < 9:
        raise ValueError("eight source layers require at least nine decoder blocks")
    return [round(index * (n_layers - 2) / 7) for index in range(8)]


def atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def freeze_corpus(tokenizer: Any, path: Path, revision: str) -> dict[str, Any]:
    """Freeze first 100 sufficiently long raw WikiText train rows in official order.

    HF's official raw dataset is parquet-only; the official dataset viewer supplies
    the same raw rows without adding a parquet/datasets dependency. Check the repo
    revision before and after retrieval and retain exact texts for future resumes.
    """
    if path.exists():
        corpus = json.loads(path.read_text())
        validate_corpus(corpus, tokenizer, revision)
        return dict(corpus)
    from huggingface_hub import HfApi

    api = HfApi()
    if api.dataset_info("Salesforce/wikitext").sha != CORPUS_REVISION:
        raise ValueError("WikiText source revision changed; provide the frozen corpus JSON")
    samples: list[dict[str, Any]] = []
    offset = 0
    while len(samples) < 100:
        query = urlencode(
            {
                "dataset": "Salesforce/wikitext",
                "config": "wikitext-103-raw-v1",
                "split": "train",
                "offset": offset,
                "length": 100,
            }
        )
        url = "https://datasets-server.huggingface.co/rows?" + query
        with urlopen(url, timeout=60) as response:
            page = json.load(response)
        rows = page["rows"]
        if not rows:
            raise ValueError("WikiText corpus ended before the required 100 samples")
        for row in rows:
            text = row["row"]["text"]
            ids = list(tokenizer.encode(text, add_special_tokens=True))
            if len(ids) < 128:
                continue
            samples.append(
                {
                    "id": f"wikitext103-train-row-{row['row_idx']}",
                    "text": text,
                    "text_sha256": stable_hash(text),
                    "token_ids_sha256": stable_hash(ids[:128]),
                }
            )
            if len(samples) == 100:
                break
        offset += len(rows)
    if api.dataset_info("Salesforce/wikitext").sha != CORPUS_REVISION:
        raise ValueError("WikiText source changed during retrieval")
    corpus = {
        "schema_version": 1,
        "dataset": "Salesforce/wikitext",
        "dataset_revision": CORPUS_REVISION,
        "config": "wikitext-103-raw-v1",
        "split": "train",
        "tokenizer_revision": revision,
        "ordering": "ascending official row index; first 100 rows with >=128 tokens",
        "max_seq_len": 128,
        "skip_first": 16,
        "force_bos": False,
        "samples": samples,
    }
    corpus["corpus_sha256"] = stable_hash(corpus)
    atomic_write_json(path, corpus)
    return corpus


def validate_corpus(corpus: dict[str, Any], tokenizer: Any, revision: str) -> None:
    content = {key: value for key, value in corpus.items() if key != "corpus_sha256"}
    if corpus.get("corpus_sha256") != stable_hash(content):
        raise ValueError("frozen corpus hash mismatch")
    if (
        corpus.get("tokenizer_revision"),
        corpus.get("max_seq_len"),
        corpus.get("skip_first"),
        corpus.get("force_bos"),
    ) != (revision, 128, 16, False):
        raise ValueError("frozen corpus tokenizer or sequence protocol mismatch")
    samples = corpus.get("samples", [])
    if len(samples) != 100 or len({sample["id"] for sample in samples}) != 100:
        raise ValueError("frozen corpus must contain 100 distinct ordered samples")
    for sample in samples:
        ids = list(tokenizer.encode(sample["text"], add_special_tokens=True))
        if (
            len(ids) < 128
            or sample["text_sha256"] != stable_hash(sample["text"])
            or sample["token_ids_sha256"] != stable_hash(ids[:128])
        ):
            raise ValueError("frozen corpus content/tokenization mismatch")


def validate_resume(state: dict[str, Any], protocol: dict[str, Any]) -> None:
    if state.get("protocol") != protocol or state.get("protocol_sha256") != stable_hash(protocol):
        raise ValueError("incompatible resume: model/tokenizer/corpus/order/layer/protocol changed")
    done = state.get("n_done")
    if not isinstance(done, int) or isinstance(done, bool) or not 0 <= done <= 100:
        raise ValueError("invalid resumed prefix count")
    if state.get("sample_ids") != protocol["sample_ids"][:done]:
        raise ValueError("resume is not an exact frozen corpus prefix")
    if set(state.get("jacobian_sum", {})) != set(protocol["source_layers"]):
        raise ValueError("resume source matrices mismatch")
    width = protocol["d_model"]
    for matrix in state["jacobian_sum"].values():
        if matrix.shape != (width, width) or not torch.isfinite(matrix).all():
            raise ValueError("invalid resumed Jacobian matrix")


def _deadline(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("deadline must include timezone, e.g. 2026-10-02T09:00:00-05:00")
    return parsed.astimezone(UTC)


def _check_upstream_revision() -> None:
    raw = importlib.metadata.distribution("jlens").read_text("direct_url.json")
    revision = json.loads(raw or "{}").get("vcs_info", {}).get("commit_id")
    if revision != JLENS_REVISION:
        raise ValueError("installed jacobian-lens does not match the immutable project revision")


def _prompt_jacobian(
    model: Any, prompt: str, layers: list[int], dim_batch: int, target: int
) -> tuple[dict[int, torch.Tensor], int, list[int]]:
    from jlens.fitting import jacobian_for_prompt  # type: ignore[import-untyped]

    oom_batches: list[int] = []
    while True:
        try:
            matrices, length, valid = jacobian_for_prompt(
                model,
                prompt,
                layers,
                target_layer=target,
                dim_batch=dim_batch,
                max_seq_len=128,
                skip_first=16,
            )
            if length != 128 or valid != 111:
                raise ValueError("fit did not use the frozen 128-token/skip-16 protocol")
            if any(not torch.isfinite(matrix).all() for matrix in matrices.values()):
                raise ValueError("nonfinite fitted Jacobian")
            return matrices, dim_batch, oom_batches
        except torch.cuda.OutOfMemoryError:
            oom_batches.append(dim_batch)
            if dim_batch == 1:
                raise
            dim_batch //= 2
        gc.collect()
        torch.cuda.empty_cache()


def run(args: argparse.Namespace) -> Path:
    from jlens.hf import from_hf  # type: ignore[import-untyped]
    from transformers import AutoTokenizer

    from ..models.qwen_vl import QwenCheckpoint, load_qwen_model

    run_started = time.perf_counter()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("model revision must be an immutable 40-character Git SHA")
    if args.dim_batch not in (8, 4, 2, 1) or not 1 <= args.max_prompts <= 100:
        raise ValueError("dim_batch must be 8/4/2/1 and max_prompts must be 1..100")
    _check_upstream_revision()
    cutoff = _deadline(args.deadline)
    if cutoff is not None and datetime.now(UTC) >= cutoff:
        raise ValueError("GPU deadline already passed")
    torch.manual_seed(17)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    corpus_path = args.corpus or args.artifact_root / "wikitext103-corpus.json"
    corpus = freeze_corpus(tokenizer, corpus_path, args.revision)
    spec = freeze_concepts(tokenizer, args.revision)
    load_started = time.perf_counter()
    model = load_qwen_model(
        QwenCheckpoint(args.model_id, args.revision, args.revision),
        device=args.device,
        dtype=torch.bfloat16,
    )
    lens_model = from_hf(model, tokenizer, compile=False, force_bos=False)
    layers = source_layers(lens_model.n_layers)
    target = lens_model.n_layers - 1
    protocol = {
        "model_id": args.model_id,
        "model_revision": args.revision,
        "tokenizer_revision": args.revision,
        "processor_revision": args.revision,
        "jlens_revision": JLENS_REVISION,
        "dtype": "bfloat16",
        "source_layers": layers,
        "target_layer": target,
        "hook_location": "post_decoder_block_pre_rmsnorm",
        "target_normalization": "one final RMSNorm after transport",
        "d_model": lens_model.d_model,
        "max_seq_len": 128,
        "skip_first": 16,
        "force_bos": False,
        "seed": 17,
        "requested_dim_batch": args.dim_batch,
        "corpus_sha256": corpus["corpus_sha256"],
        "sample_ids": [sample["id"] for sample in corpus["samples"]],
        "ordered_text_hashes": [sample["text_sha256"] for sample in corpus["samples"]],
        "concept_spec_sha256": spec["spec_sha256"],
    }
    state: dict[str, Any] = {
        "protocol": protocol,
        "protocol_sha256": stable_hash(protocol),
        "n_done": 0,
        "sample_ids": [],
        "dim_batch": args.dim_batch,
        "durations": [],
        "jacobian_sum": {
            layer: torch.zeros(lens_model.d_model, lens_model.d_model) for layer in layers
        },
    }
    parents: tuple[str, ...] = ()
    if args.resume:
        resume_path = args.resume / "resume.pt" if args.resume.is_dir() else args.resume
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        validate_resume(state, protocol)
        parents = (resume_path.parent.name,)
    resumed_from_prompts = state["n_done"]
    timestamp = datetime.now(UTC).isoformat()
    run_id = f"lens-{args.command}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    manifest = RunManifest(
        schema_version=1,
        run_id=run_id,
        parent_run_ids=parents,
        run_kind="exploratory",
        created_at_utc=timestamp,
        updated_at_utc=timestamp,
        command=tuple(["python", "-m", "vlm_jspace.lens.runner", args.command]),
        config=protocol,
        config_hash=stable_hash(protocol),
        code=collect_code_provenance(ROOT),
        resources=ResourceProvenance(
            args.model_id,
            args.revision,
            args.revision,
            args.revision,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
        execution=ExecutionProvenance(
            17, "bfloat16", "pytorch", args.device, tuple(layers), target, ("text_valid_positions",)
        ),
        lens_fit=LensFitProvenance(
            ("Salesforce/wikitext@" + CORPUS_REVISION,),
            tuple(protocol["sample_ids"]),
            "mean valid positions per prompt, then mean prompts",
            "sum current and causally reachable target VJPs",
            (),
        ),
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )
    store = RunStore(args.artifact_root)
    with store.track(manifest) as directory:
        atomic_write_json(directory / "concept-spec.json", spec)
        atomic_write_json(
            directory / "corpus-manifest.json",
            {key: value for key, value in corpus.items() if key != "samples"}
            | {
                "samples": [
                    {key: value for key, value in sample.items() if key != "text"}
                    for sample in corpus["samples"]
                ]
            },
        )
        atomic_write_json(directory / "protocol.json", protocol)
        checkpoints: list[dict[str, Any]] = []
        target_count = 1 if args.command == "benchmark" else args.max_prompts
        if state["n_done"]:
            checkpoints.append(save_checkpoint(directory, state, protocol))
        stop_reason = None
        load_seconds = time.perf_counter() - load_started
        while state["n_done"] < target_count:
            projected_prompt = max(state["durations"][-3:], default=args.expected_prompt_seconds)
            if cutoff is not None:
                remaining = (cutoff - datetime.now(UTC)).total_seconds()
                if remaining < projected_prompt * 1.25 + 30:
                    stop_reason = "deadline safety buffer; next full-width prompt would not fit"
                    break
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            started = time.perf_counter()
            matrices, actual_batch, ooms = _prompt_jacobian(
                lens_model,
                corpus["samples"][state["n_done"]]["text"],
                layers,
                state["dim_batch"],
                target,
            )
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            for layer in layers:
                state["jacobian_sum"][layer] += matrices[layer]
            del matrices
            state["n_done"] += 1
            state["sample_ids"] = protocol["sample_ids"][: state["n_done"]]
            state["dim_batch"] = actual_batch
            state["durations"].append(elapsed)
            atomic_torch_save(directory / "resume.pt", state)
            if state["n_done"] in CHECKPOINTS or state["n_done"] == target_count:
                checkpoints.append(save_checkpoint(directory, state, protocol))
            record = {
                "n_prompts": state["n_done"],
                "seconds": elapsed,
                "jacobian_compute_seconds": elapsed,
                "wall_elapsed_since_run_start": time.perf_counter() - run_started,
                "wall_includes_cpu_writes": True,
                "resumed_from_prompts": resumed_from_prompts,
                "dim_batch": actual_batch,
                "oom_batches": ooms,
                "peak_vram_bytes": torch.cuda.max_memory_allocated()
                if args.device.startswith("cuda")
                else None,
            }
            with (directory / "timings.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps({"run_id": run_id, **record}), flush=True)
        if state["n_done"] and not any(
            item["n_prompts"] == state["n_done"] for item in checkpoints
        ):
            checkpoints.append(save_checkpoint(directory, state, protocol))
        mean_seconds = sum(state["durations"]) / max(1, len(state["durations"]))
        metrics = {
            "run_id": run_id,
            "evidence_scope": "text-only lens fitting; no damage claim",
            "n_prompts": state["n_done"],
            "requested_prompts": target_count,
            "all_requested_complete": state["n_done"] >= target_count,
            "stop_reason": stop_reason,
            "model_load_seconds": load_seconds,
            "wall_elapsed_since_run_start": time.perf_counter() - run_started,
            "wall_includes_cpu_writes": True,
            "resumed_from_prompts": resumed_from_prompts,
            "mean_prompt_seconds": mean_seconds,
            "projected_100_prompt_gpu_hours": mean_seconds * 100 / 3600,
            "scientific_fallback_required": mean_seconds * 100 / 3600 > 72,
            "actual_dim_batch": state["dim_batch"],
            "checkpoints": checkpoints,
            "protocol_sha256": stable_hash(protocol),
            "model_revision": args.revision,
            "code": asdict(manifest.code),
            "resume_sha256": sha256_file(directory / "resume.pt")
            if (directory / "resume.pt").exists()
            else None,
        }
        store.write_metrics(run_id, metrics)
        if not state["n_done"]:
            raise ValueError("no full-width fitting prompt completed before deadline")
    return directory


def save_checkpoint(
    directory: Path, state: dict[str, Any], protocol: dict[str, Any]
) -> dict[str, Any]:
    from jlens.lens import JacobianLens  # type: ignore[import-untyped]

    count = state["n_done"]
    path = directory / f"lens-{count:03d}.pt"
    matrices = {layer: matrix / count for layer, matrix in state["jacobian_sum"].items()}
    lens = JacobianLens(jacobians=matrices, n_prompts=count, d_model=protocol["d_model"])
    # Same wire format as upstream, written atomically and reloaded before publishing its hash.
    atomic_torch_save(
        path,
        {
            "J": lens.jacobians,
            "n_prompts": lens.n_prompts,
            "source_layers": list(lens.source_layers),
            "d_model": lens.d_model,
        },
    )
    loaded = JacobianLens.load(str(path))
    error = max(
        (loaded.jacobians[layer] - matrices[layer]).abs().max().item() for layer in matrices
    )
    if error != 0:
        raise ValueError("lens checkpoint round-trip mismatch")
    metadata = {
        "file": path.name,
        "sha256": sha256_file(path),
        "n_prompts": count,
        "protocol": protocol,
        "protocol_sha256": stable_hash(protocol),
        "prefix_sample_ids": state["sample_ids"],
        "roundtrip_max_abs_error": error,
    }
    atomic_write_json(path.with_suffix(".json"), metadata)
    return {key: value for key, value in metadata.items() if key != "protocol"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("benchmark", "fit"))
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--deadline")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dim-batch", type=int, default=8)
    parser.add_argument("--max-prompts", type=int, default=100)
    parser.add_argument("--expected-prompt-seconds", type=float, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    directory = run(args)
    print(json.dumps({"run_id": directory.name, "status": "completed"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
