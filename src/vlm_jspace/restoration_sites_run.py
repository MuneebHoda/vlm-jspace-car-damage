"""Bounded, single-GPU Experiment A runner with immutable resumable cells."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image

from .artifacts import atomic_write_json, collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import CardDImage, load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import DECODING, PROMPTS, REVISION, ExperimentRuntime, prepared_input_hash
from .followup_regions import annotation_masks
from .models.restoration import PatchScope, RestorationSite
from .restoration_sites import (
    FOCAL,
    aligned_rope,
    answer_candidates,
    evaluate,
    generate,
    logit_comparison,
    parity_check,
    prefill,
)

GPU_PROTOCOLS = {
    "experiment-a-restoration-sites-v1": "H100",
    "experiment-a-restoration-sites-v1-a100": "A100",
    "experiment-a2-earlier-prefix-v1-a100": "A100",
    "experiment-a3-token-scope-v1-a100": "A100",
    "experiment-a4-token-groups-v1-a100": "A100",
    "experiment-a4-token-groups-v1-h100": "H100",
    "experiment-a5-spatial-restoration-v1-h100": "H100",
    "experiment-a6-compact-jspace-v1-h100": "H100",
    "experiment-a6-jspace-followup-v1-h100": "H100",
}


def gpu_preflight(config: Mapping[str, Any]) -> dict[str, Any]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible CUDA GPU is required")
    expected = GPU_PROTOCOLS[config["study"]]
    name = torch.cuda.get_device_name(0)
    memory = torch.cuda.get_device_properties(0).total_memory
    if expected not in name or not torch.cuda.is_bf16_supported():
        raise ValueError(f"pilot requires the authorized {expected} with native BF16")
    if (
        config["study"]
        in (
            "experiment-a5-spatial-restoration-v1-h100",
            "experiment-a6-compact-jspace-v1-h100",
            "experiment-a6-jspace-followup-v1-h100",
        )
        and "MIG" in name
    ):
        raise ValueError("A5 requires a full PCI-passthrough GPU, not a MIG partition")
    if expected == "A100" and memory < 75 * 1024**3:
        raise ValueError("A100 protocol requires a full 80 GB GPU")
    if (
        config["study"]
        in (
            "experiment-a4-token-groups-v1-h100",
            "experiment-a5-spatial-restoration-v1-h100",
            "experiment-a6-compact-jspace-v1-h100",
            "experiment-a6-jspace-followup-v1-h100",
        )
        and memory < 75 * 1024**3
    ):
        raise ValueError("H100 protocol requires a full GPU with at least 80 GB")
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": name,
        "total_vram_bytes": memory,
    }


def checkpoint_preflight() -> dict[str, Any]:
    """Require a complete pinned local snapshot before starting the bounded GPU run."""
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(PINNED_QWEN_7B.model_id, revision=REVISION, local_files_only=True)
    )
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    if not shards or any(not (snapshot / shard).is_file() for shard in shards):
        raise ValueError(
            "pinned checkpoint shards must be cached and verified before GPU execution"
        )
    names = [*shards, "config.json", "preprocessor_config.json", "tokenizer_config.json"]
    hashes = {name: sha256_file(snapshot / name) for name in names}
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    if any(
        line.strip() and line.strip() != str(os.getpid()) for line in processes.stdout.splitlines()
    ):
        raise ValueError("GPU has an existing compute process; preserve the collaborator's queue")
    if shutil.disk_usage(snapshot).free < 2 * 1024**3:
        raise OSError("checkpoint filesystem is below the 2 GiB reserve")
    return {
        "revision": REVISION,
        "file_sha256": hashes,
        "weight_bytes": sum((snapshot / name).stat().st_size for name in shards),
    }


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text())
    if config["schema_version"] != 1 or config["study"] not in GPU_PROTOCOLS:
        raise ValueError("use the versioned Experiment A v1 protocol")
    if config["revision"] != REVISION or config["test_split_used"] is not False:
        raise ValueError("only the pinned model and training-only protocol are supported")
    if not 12 <= config["pilot_pairs"] <= 24 or not 0 <= config["confirmation_pairs"] <= 8:
        raise ValueError("pilot/confirmation sample exceeds the authorized bounded design")
    if not 0 < config["execution_budget_seconds"] <= 14400:
        raise ValueError("execution budget must be at most four hours")
    if (
        not config["pilot_pairs"] + config["confirmation_pairs"]
        <= config["max_screen_pairs"]
        <= 200
    ):
        raise ValueError("screening must cover the target and stay within 200 pairs")
    if config["seed"] != 17 or config["parity_atol"] != 1e-5 or config["final_logit_atol"] != 1e-5:
        raise ValueError("v1 seed and numerical tolerances are frozen")
    if config["meaningful_recoveries"] != 3 or config["meaningful_mean_margin_gain"] != 0.5:
        raise ValueError("v1 descriptive expansion rules are frozen")
    if config["candidate_batch_size"] != 1 or config["mask_fill"] != 128:
        raise ValueError("candidate batching and mask fill are frozen in v1")
    if config["reserve_disk_bytes"] < 2 * 1024**3 or config["forecast_buffer"] < 1.25:
        raise ValueError("2 GiB reserve and 25% forecast buffer are required")
    if config["benchmark_cells"] != 23:
        raise ValueError("v1 uses its fixed 23-cell engineering benchmark")
    if tuple(config["prompts"]) != tuple(PROMPTS):
        raise ValueError("prompt identity/order must match the established protocol")
    if config["layers"] != [19, 22, 26, "final"]:
        raise ValueError("v1 layer indices and ordering are frozen")
    if config["stage_b_layers"] != [19, 22, 26] or config["stage_b_scopes"] != [
        "final_user",
        "image",
        "prefix",
    ]:
        raise ValueError("v1 Stage B sites are frozen")
    return config


class CellStore:
    """A cell becomes visible only after a complete atomic write; never replace one."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    def path(self, key: Sequence[Any]) -> Path:
        return self.directory / f"{stable_hash(list(key))}.json"

    def get(self, key: Sequence[Any]) -> dict[str, Any] | None:
        path = self.path(key)
        return cast(dict[str, Any], json.loads(path.read_text())) if path.exists() else None

    def put(self, key: Sequence[Any], record: Mapping[str, Any]) -> dict[str, Any]:
        if self.path(key).exists():
            raise ValueError("refusing to overwrite an immutable experimental cell")
        value = {"cell_key": list(key), **record}
        atomic_write_json(self.path(key), value)
        return value

    def rows(self) -> list[dict[str, Any]]:
        return [json.loads(path.read_text()) for path in sorted(self.directory.glob("*.json"))]


class ExecutionBudget:
    def __init__(
        self, directory: Path, config: Mapping[str, Any], deadline: datetime | None = None
    ) -> None:
        self.directory, self.config = directory, config
        self.deadline = deadline
        self.path = directory / "execution.json"
        self.prior = json.loads(self.path.read_text()) if self.path.exists() else {"sessions": []}
        if "active_since" in self.prior:
            abandoned = datetime.fromisoformat(self.prior.pop("active_since"))
            self.prior["sessions"].append(
                {
                    "status": "unclean_interruption",
                    "ended_at": datetime.now(UTC).isoformat(),
                    "elapsed_seconds": max(0.0, (datetime.now(UTC) - abandoned).total_seconds()),
                    "reason": "Conservatively charged wall time since unclosed session start",
                }
            )
        self.started = time.monotonic()
        self.previous = sum(row["elapsed_seconds"] for row in self.prior["sessions"])
        self.prior["active_since"] = datetime.now(UTC).isoformat()
        atomic_write_json(self.path, self.prior)

    def remaining(self) -> float:
        remaining = float(
            self.config["execution_budget_seconds"]
            - self.previous
            - (time.monotonic() - self.started)
        )
        return (
            min(remaining, (self.deadline - datetime.now(UTC)).total_seconds())
            if self.deadline
            else remaining
        )

    def check(self) -> None:
        if self.remaining() <= 0:
            raise TimeoutError("four-hour cumulative execution cap reached")
        if shutil.disk_usage(self.directory).free < self.config["reserve_disk_bytes"]:
            raise OSError("durable disk reached the 2 GiB reserve")

    def admit(self, name: str, cells: int, seconds_per_cell: float) -> None:
        self.check()
        forecast = cells * seconds_per_cell * self.config["forecast_buffer"]
        record = {
            "cells": cells,
            "seconds_per_cell": seconds_per_cell,
            "forecast_seconds_with_buffer": forecast,
            "remaining_seconds": self.remaining(),
            "admitted": forecast <= self.remaining(),
            "free_disk_bytes": shutil.disk_usage(self.directory).free,
        }
        atomic_write_json(self.directory / f"admission-{name}.json", record)
        if not record["admitted"]:
            raise TimeoutError(f"{name} exceeds measured remaining execution budget")

    def finish(self, status: str, reason: str | None = None) -> None:
        self.prior.pop("active_since", None)
        self.prior["sessions"].append(
            {
                "ended_at": datetime.now(UTC).isoformat(),
                "status": status,
                "reason": reason,
                "elapsed_seconds": time.monotonic() - self.started,
            }
        )
        atomic_write_json(self.path, self.prior)


def _pair(
    runtime: ExperimentRuntime, root: Path, annotation: CardDImage, prompt: str
) -> dict[str, Any]:
    if annotation.split != "train":
        raise ValueError("Experiment A may only read training photographs")
    image_path = root / annotation.relative_path
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    if image.size != (annotation.width, annotation.height):
        raise ValueError("photograph dimensions differ from annotation")
    mask, _, metadata = annotation_masks(annotation, FOCAL)
    if metadata["geometry_failure"]:
        raise ValueError(str(metadata["geometry_failure"]))
    corrupt = image.copy()
    corrupt.paste((128, 128, 128), mask=mask)
    clean_prepared, corrupt_prepared = (
        runtime.prepare(image, prompt),
        runtime.prepare(corrupt, prompt),
    )
    alignment = aligned_rope(runtime, clean_prepared, corrupt_prepared)
    return {
        "clean_image": image,
        "corrupt_image": corrupt,
        "clean_prepared": clean_prepared,
        "corrupt_prepared": corrupt_prepared,
        "alignment": alignment,
        "mask": metadata,
        "image_sha256": sha256_file(image_path),
    }


def _assess(
    runtime: ExperimentRuntime,
    pair: Mapping[str, Any],
    prompt: str,
    candidates: Mapping[str, str],
    clean_logits: torch.Tensor,
    site: RestorationSite | None = None,
    states: Mapping[int, torch.Tensor] | None = None,
    *,
    clean: bool = False,
    zero: bool = False,
) -> dict[str, Any]:
    prefix = "clean" if clean else "corrupt"
    return evaluate(
        runtime,
        pair[f"{prefix}_image"],
        prompt,
        pair[f"{prefix}_prepared"],
        candidates,
        clean_logits,
        site=site,
        states=states,
        zero=zero,
    )


def capture_pair(
    runtime: ExperimentRuntime,
    pair: Mapping[str, Any],
    layers: Sequence[int],
    directory: Path,
    key: Sequence[Any],
    budget: ExecutionBudget,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Preserve native clean/corrupted prefixes privately, with immutable file hashes."""
    budget.check()
    clean_logits, clean_states, _ = prefill(runtime, pair["clean_prepared"], layers=layers)
    _, corrupted_states, _ = prefill(runtime, pair["corrupt_prepared"], layers=layers)
    directory.mkdir(exist_ok=True, mode=0o700)
    path = directory / f"{stable_hash(list(key))}.pt"
    states = {"clean": clean_states, "corrupted": corrupted_states}
    if path.exists():
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if any(
            not torch.equal(previous[condition][layer], state)
            for condition, values in states.items()
            for layer, state in values.items()
        ):
            raise ValueError("recomputed native states differ from immutable private capture")
    else:
        needed = sum(
            tensor.numel() * tensor.element_size()
            for values in states.values()
            for tensor in values.values()
        )
        if shutil.disk_usage(directory).free - needed < budget.config["reserve_disk_bytes"]:
            raise OSError("private state capture would cross the durable disk reserve")
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            torch.save(states, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        atomic_write_json(
            path.with_suffix(".json"),
            {
                "sha256": sha256_file(path),
                "layers": list(layers),
                "clean_input_sha256": prepared_input_hash(pair["clean_prepared"]),
                "corrupted_input_sha256": prepared_input_hash(pair["corrupt_prepared"]),
                "hook_location": "post_decoder_block_pre_final_norm; zero-based block index",
            },
        )
    return clean_logits, clean_states


def _baseline(
    runtime: ExperimentRuntime,
    pair: Mapping[str, Any],
    prompt: str,
    candidates: Mapping[str, str],
    clean_logits: torch.Tensor,
    identity: str,
    condition: str,
) -> dict[str, Any]:
    return {
        "base_image_id": identity,
        "prompt_id": prompt,
        "condition": condition,
        **_assess(runtime, pair, prompt, candidates, clean_logits, clean=condition == "clean"),
    }


def _measure_patch(
    runtime: ExperimentRuntime,
    pair: Mapping[str, Any],
    prompt: str,
    candidates: Mapping[str, str],
    clean_logits: torch.Tensor,
    site: RestorationSite,
    states: Mapping[int, torch.Tensor],
    selected: Mapping[str, Any],
    baseline: Mapping[str, Any],
    stage: str,
    condition: str,
) -> dict[str, Any]:
    result = _assess(runtime, pair, prompt, candidates, clean_logits, site, states)
    return {
        "base_image_id": selected["base_image_id"],
        "prompt_id": prompt,
        "true_labels": selected["true_labels"],
        "condition": condition,
        "stage": stage,
        "alignment": pair["alignment"],
        "privileged_reference": True,
        "margin_gain": result["paired_annotation_margin"] - baseline["paired_annotation_margin"],
        "annotated_ll_gain": result["scores"]["annotated"]["log_likelihood"]
        - baseline["scores"]["annotated"]["log_likelihood"],
        "next_token_kl_gain": baseline["next_token"]["kl_clean_to_changed"]
        - result["next_token"]["kl_clean_to_changed"],
        **result,
    }


def _once(
    store: CellStore, key: Sequence[Any], budget: ExecutionBudget, fn: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    old = store.get(key)
    if old is not None:
        if old["status"] != "completed":
            raise RuntimeError(
                "previous cell failed; preserve this run and start a corrected new run"
            )
        return old
    budget.check()
    started = time.perf_counter()
    try:
        result = fn()
    except Exception as exc:
        # Failures are durable and excluded on resume; implementation changes require a new run.
        metadata: dict[str, Any] = {}
        if len(key) == 3 and isinstance(key[2], str) and key[2].count(":") == 2:
            stage, layer, scope = key[2].split(":")
            metadata = {
                "base_image_id": key[0],
                "prompt_id": key[1],
                "condition": key[2],
                "stage": stage,
                "site": {"layer": int(layer), "scope": scope},
            }
        store.put(
            key,
            {
                "status": "failed",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": time.perf_counter() - started,
                **metadata,
            },
        )
        raise
    return store.put(
        key, {"status": "completed", **result, "wall_seconds": time.perf_counter() - started}
    )


def engineering(
    runtime: ExperimentRuntime,
    root: Path,
    annotation: CardDImage,
    config: Mapping[str, Any],
    layers: Sequence[int],
    store: CellStore,
    budget: ExecutionBudget,
) -> dict[str, Any]:
    engineering_started = time.perf_counter()
    prompt = config["prompts"][0]
    pair = _pair(runtime, root, annotation, prompt)
    clean_logits, states, _ = prefill(runtime, pair["clean_prepared"], layers=layers)
    corrupt_logits, _, _ = prefill(runtime, pair["corrupt_prepared"])
    # Engineering candidates use annotation labels, independent of behavioral eligibility.
    candidates = answer_candidates(annotation.labels, annotation.labels)
    baseline = _once(
        store,
        ["qa", "corrupted"],
        budget,
        lambda: _assess(runtime, pair, prompt, candidates, clean_logits),
    )
    _once(
        store,
        ["qa", "clean"],
        budget,
        lambda: _assess(runtime, pair, prompt, candidates, clean_logits, clean=True),
    )
    sites = [
        RestorationSite.from_prepared(pair["corrupt_prepared"], layer, "pre_generation")
        for layer in layers
    ]
    sites += [
        RestorationSite.from_prepared(pair["corrupt_prepared"], layers[0], scope)
        for scope in ("final_user", "image", "prefix")
    ]
    checks = []
    for site in sites:
        for mode in ("no_op", "zero", "clean_state"):
            selected = {site.layer: states[site.layer]} if mode == "clean_state" else None
            result = _once(
                store,
                ["qa", site.layer, site.scope, mode],
                budget,
                partial(
                    _assess,
                    runtime,
                    pair,
                    prompt,
                    candidates,
                    clean_logits,
                    site,
                    selected,
                    zero=mode == "zero",
                ),
            )
            if result["status"] != "completed":
                raise ValueError("previous engineering cell failed; create a corrected new run")
            if mode != "clean_state":
                parity = parity_check(baseline, result, config["parity_atol"])
                parity_logits, _, _ = prefill(
                    runtime, pair["corrupt_prepared"], site=site, zero=mode == "zero"
                )
                parity["next_token_max_abs_error"] = logit_comparison(
                    corrupt_logits, parity_logits
                )["max_abs_logit_error"]
                if parity["next_token_max_abs_error"] > config["parity_atol"]:
                    raise ValueError("no-op/zero next-token logits changed")
                checks.append({"layer": site.layer, "scope": site.scope, "mode": mode, **parity})
    final_site = sites[len(layers) - 1]
    patched, _, trace = prefill(
        runtime,
        pair["corrupt_prepared"],
        site=final_site,
        states={final_site.layer: states[final_site.layer]},
    )
    sanity = logit_comparison(clean_logits, patched)
    if sanity["max_abs_logit_error"] > config["final_logit_atol"] or trace["max_state_error"] != 0:
        raise ValueError(f"final-block clean next-token sanity failed: {sanity}")
    rows = store.rows()
    if len(rows) != config["benchmark_cells"] or any(row["status"] != "completed" for row in rows):
        raise ValueError("incomplete fixed engineering benchmark")
    return {
        "passed": True,
        "alignment": pair["alignment"],
        "parity": checks,
        "final_block": final_site.layer,
        "final_next_token": sanity,
        "uncorrupted_vs_corrupted": logit_comparison(clean_logits, corrupt_logits),
        "measured_cells": len(rows),
        "seconds_per_cell": max(
            sum(row["wall_seconds"] for row in rows),
            time.perf_counter() - engineering_started,
        )
        / len(rows),
        "peak_vram_bytes": max(row["peak_vram_bytes"] for row in rows),
        "base_image_id": annotation.identity,
        "prompt_id": prompt,
    }


def screen(
    runtime: ExperimentRuntime,
    root: Path,
    annotations: Sequence[CardDImage],
    config: Mapping[str, Any],
    store: CellStore,
    budget: ExecutionBudget,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    total = config["pilot_pairs"] + config["confirmation_pairs"]
    ordered = sorted(annotations, key=lambda item: stable_hash([config["seed"], item.identity]))
    for annotation in ordered:
        for prompt in config["prompts"]:
            if (
                len(store.rows()) >= config["max_screen_pairs"]
                and store.get([annotation.identity, prompt]) is None
            ):
                return selected

            def assess(annotation: CardDImage = annotation, prompt: str = prompt) -> dict[str, Any]:
                try:
                    pair = _pair(runtime, root, annotation, prompt)
                except ValueError as exc:
                    return {
                        "base_image_id": annotation.identity,
                        "prompt_id": prompt,
                        "eligible": False,
                        "exclusion_reason": "geometry_or_alignment_failure",
                        "detail": str(exc),
                        "true_labels": list(annotation.labels),
                    }
                clean = generate(runtime, pair["clean_prepared"])
                corrupt = generate(runtime, pair["corrupt_prepared"])
                reason = (
                    "clean_parse_failure"
                    if not clean["parse_success"]
                    else "clean_did_not_report_lamp"
                    if FOCAL not in clean["predicted_labels"]
                    else "masked_parse_failure"
                    if not corrupt["parse_success"]
                    else "mask_did_not_remove_lamp"
                    if FOCAL in corrupt["predicted_labels"]
                    else None
                )
                return {
                    "base_image_id": annotation.identity,
                    "prompt_id": prompt,
                    "eligible": reason is None,
                    "exclusion_reason": reason,
                    "true_labels": list(annotation.labels),
                    "clean": clean,
                    "corrupted": corrupt,
                    "alignment": pair["alignment"],
                    "mask": pair["mask"],
                    "image_sha256": pair["image_sha256"],
                }

            row = _once(store, [annotation.identity, prompt], budget, assess)
            if row.get("eligible"):
                # Confirmation uses original images absent from the pilot.
                pilot_ids = {item["base_image_id"] for item in selected[: config["pilot_pairs"]]}
                if len(selected) < config["pilot_pairs"] or annotation.identity not in pilot_ids:
                    selected.append(row)
            if len(selected) >= total:
                return selected
    return selected


def site_effect(rows: Sequence[Mapping[str, Any]]) -> tuple[int, float]:
    by_image: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("status") == "completed":
            by_image.setdefault(row["base_image_id"], []).append(row)
    restored = sum(any(row["lamp_reported"] for row in group) for group in by_image.values())
    gain = (
        sum(sum(row["margin_gain"] for row in group) / len(group) for group in by_image.values())
        / len(by_image)
        if by_image
        else 0.0
    )
    return restored, float(gain)


def meaningful(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any], *, behavior_only: bool = False
) -> bool:
    for condition in {row["condition"] for row in rows if row.get("status") == "completed"}:
        recovered, gain = site_effect([row for row in rows if row.get("condition") == condition])
        if recovered >= config["meaningful_recoveries"] or (
            not behavior_only and gain >= config["meaningful_mean_margin_gain"]
        ):
            return True
    return False


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    config = load_config(args.config)
    deadline = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    if deadline.tzinfo is None or deadline <= datetime.now(UTC):
        raise ValueError("reservation end must be a future timezone-aware timestamp")
    root, output = args.dataset_root.resolve(), args.output.resolve()
    if _inside_git_worktree(root) or _inside_git_worktree(output):
        raise ValueError("dataset and private records must be outside every Git worktree")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    gpu_resources = gpu_preflight(config)
    split = load_cardd_split(root, "train")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("training annotation checksum differs from the authorized dataset")
    annotations = [item for item in split.images if item.eligible and FOCAL in item.labels]
    by_id = {item.identity: item for item in annotations}
    source_root = Path(__file__).resolve().parent
    source_hashes = {
        str(path.relative_to(source_root)): sha256_file(path) for path in source_root.rglob("*.py")
    }
    provenance = {
        "config": config,
        "config_sha256": sha256_file(args.config),
        "source_sha256": source_hashes,
        "code": asdict(collect_code_provenance(Path.cwd())),
        "train_annotation_sha256": split.annotation_sha256,
        "model": asdict(PINNED_QWEN_7B),
        "decoding": DECODING,
        "prompts": PROMPTS,
        "reservation_ends_at": deadline.isoformat(),
    }
    manifest = output / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != provenance:
            raise ValueError("resume requires identical code, configuration, dataset and model")
    else:
        atomic_write_json(manifest, provenance)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(output, config, deadline)
        try:
            budget.check()
            checkpoint_record = checkpoint_preflight()
            atomic_write_json(output / "checkpoint.json", checkpoint_record)
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            layers = [
                runtime.architecture.num_layers - 1 if layer == "final" else layer
                for layer in config["layers"]
            ]
            if (
                len(layers) != 4
                or len(set(layers)) != 4
                or any(layer < 0 or layer >= runtime.architecture.num_layers for layer in layers)
            ):
                raise ValueError("v1 benchmark requires four distinct valid decoder layers")
            resources = {
                **gpu_resources,
                "python": platform.python_version(),
                "free_disk_bytes": shutil.disk_usage(output).free,
                "model_load_seconds": runtime.model_load_seconds,
                "native_dtype": str(runtime.dtype),
                "num_decoder_blocks": runtime.architecture.num_layers,
            }
            atomic_write_json(output / "resources.json", resources)
            qa = engineering(
                runtime,
                root,
                sorted(annotations, key=lambda x: x.image_id)[0],
                config,
                layers,
                CellStore(output / "engineering"),
                budget,
            )
            atomic_write_json(output / "engineering.json", qa)
            # Screening is conservatively priced as a complete scoring cell per prompt pair.
            budget.admit("screen", config["max_screen_pairs"], qa["seconds_per_cell"])
            screen_store = CellStore(output / "screen")
            selected_path = output / "selected.json"
            if selected_path.exists():
                selected = json.loads(selected_path.read_text())["pairs"]
            else:
                selected = screen(runtime, root, annotations, config, screen_store, budget)
                atomic_write_json(
                    selected_path,
                    {
                        "pairs": selected,
                        "selection_rule": (
                            "seeded image hash then fixed prompt order; baseline behavior only; "
                            "disjoint confirmation images"
                        ),
                        "screened_pairs": len(screen_store.rows()),
                    },
                )
            if len(selected) < 12:
                raise ValueError(
                    "fewer than 12 eligible training pairs; report all screening exclusions"
                )
            pilot = selected[: config["pilot_pairs"]]
            confirmation = selected[config["pilot_pairs"] :]
            cell_store = CellStore(output / "cells")

            def search(
                pairs: Sequence[Mapping[str, Any]],
                stage: str,
                sites: Sequence[tuple[int, PatchScope]],
                *,
                narrow: bool = False,
            ) -> list[dict[str, Any]]:
                results = []
                for selected_row in pairs:
                    identity, prompt = selected_row["base_image_id"], selected_row["prompt_id"]
                    pair = _pair(runtime, root, by_id[identity], prompt)
                    if (
                        pair["image_sha256"] != selected_row["image_sha256"]
                        or prepared_input_hash(pair["corrupt_prepared"])
                        != selected_row["corrupted"]["prepared_input_sha256"]
                    ):
                        raise ValueError("selected input material changed")
                    clean_logits, states = capture_pair(
                        runtime,
                        pair,
                        sorted({layer for layer, _ in sites}),
                        output / "states",
                        [identity, prompt, sorted({layer for layer, _ in sites})],
                        budget,
                    )
                    candidates = answer_candidates(
                        selected_row["true_labels"], selected_row["clean"]["predicted_labels"]
                    )
                    for condition in ("clean", "corrupted"):
                        _once(
                            cell_store,
                            [identity, prompt, condition],
                            budget,
                            partial(
                                _baseline,
                                runtime,
                                pair,
                                prompt,
                                candidates,
                                clean_logits,
                                identity,
                                condition,
                            ),
                        )
                    baseline = cast(dict[str, Any], cell_store.get([identity, prompt, "corrupted"]))
                    if baseline["status"] != "completed":
                        raise ValueError("failed baseline cannot support an intervention")
                    for condition in ("clean", "corrupted"):
                        measured = cast(
                            dict[str, Any], cell_store.get([identity, prompt, condition])
                        )
                        if (
                            measured["generation"]["generated_token_ids"]
                            != selected_row[condition]["generated_token_ids"]
                        ):
                            raise ValueError(
                                "baseline generation changed after eligibility selection"
                            )
                    for layer, scope in sites:
                        site = RestorationSite.from_prepared(pair["corrupt_prepared"], layer, scope)
                        if narrow and scope == "image":
                            site = RestorationSite.from_prepared(
                                pair["corrupt_prepared"],
                                layer,
                                scope,
                                image_positions=site.positions[::2],
                            )
                        condition = f"{stage}:{layer}:{scope}"

                        measure = partial(
                            _measure_patch,
                            runtime,
                            pair,
                            prompt,
                            candidates,
                            clean_logits,
                            site,
                            {layer: states[layer]},
                            selected_row,
                            baseline,
                            stage,
                            condition,
                        )

                        results.append(
                            _once(cell_store, [identity, prompt, condition], budget, measure)
                        )
                return results

            budget.admit("stage-a", len(pilot) * (2 + len(layers)), qa["seconds_per_cell"])
            stage_a = search(pilot, "A", [(layer, "pre_generation") for layer in layers])
            all_results = list(stage_a)
            if not meaningful(stage_a, config, behavior_only=True):
                sites_b = [
                    (layer, cast(PatchScope, scope))
                    for layer in config["stage_b_layers"]
                    for scope in config["stage_b_scopes"]
                ]
                budget.admit("stage-b", len(pilot) * len(sites_b), qa["seconds_per_cell"])
                all_results.extend(search(pilot, "B", sites_b))
            if meaningful(all_results, config) and confirmation:
                conditions = sorted(
                    {row["condition"] for row in all_results if row["status"] == "completed"}
                )
                ranked = sorted(
                    conditions,
                    key=lambda condition: (
                        -site_effect([row for row in all_results if row["condition"] == condition])[
                            0
                        ],
                        -site_effect([row for row in all_results if row["condition"] == condition])[
                            1
                        ],
                        condition,
                    ),
                )
                best = next(
                    row
                    for row in all_results
                    if row["condition"] == ranked[0] and row["status"] == "completed"
                )["site"]
                neighboring = best["layer"] - 1 if best["layer"] > 0 else best["layer"] + 1
                confirm_sites = [
                    (best["layer"], cast(PatchScope, best["scope"])),
                    (neighboring, cast(PatchScope, best["scope"])),
                ]
                budget.admit("confirmation", len(confirmation) * 5, qa["seconds_per_cell"])
                search(confirmation, "C", confirm_sites)
                if best["scope"] == "image":
                    search(confirmation, "C-subset", confirm_sites[:1], narrow=True)
            atomic_write_json(
                output / "completed.json",
                {
                    "completed_at": datetime.now(UTC).isoformat(),
                    "pilot_pairs": len(pilot),
                    "reserved_confirmation_pairs": len(confirmation),
                    "cells": len(cell_store.rows()),
                    "screened_pairs": len(screen_store.rows()),
                },
            )
        except BaseException as exc:
            budget.finish(
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                f"{type(exc).__name__}: {exc}",
            )
            raise
        else:
            budget.finish("completed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment-a-v1.json"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reservation-ends-at", required=True, help="Actual lease end, ISO timestamp with timezone"
    )
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
