"""A6 bounded native-BF16 compact interventions; execution needs fresh authorization."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import torch

from .artifacts import collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact import (
    BUDGETS,
    METHODS,
    applied_quality,
    bf16_source,
    metrics,
    project,
    random_basis,
    reconstruct,
    signed_pursuit,
)
from .compact_data import A5_ARCHIVE, A5_PRODUCER, save_numerical
from .compact_transport import fit_transport
from .data.cardd import load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import DECODING, PROMPTS, REVISION, ExperimentRuntime, prepared_input_hash
from .followup_sparse import dictionary_provenance, tensor_material_sha256
from .jspace import JSpaceError, build_token_dictionary, eligible_token_ids
from .models.spatial import processor_contract, region_site, verify_vision_order
from .restoration_early_run import freeze
from .restoration_scope_run import assess_scope, measure_baseline, measure_pair
from .restoration_sites import answer_candidates, logit_comparison, parity_check, prefill
from .restoration_sites_run import (
    CellStore,
    ExecutionBudget,
    _once,
    _pair,
    capture_pair,
    checkpoint_preflight,
    gpu_preflight,
)
from .restoration_spatial_run import engineering as spatial_engineering
from .restoration_spatial_run import pair_mapping, recruit

STUDY = "experiment-a6-compact-jspace-v1-h100"
FOLLOWUP_STUDY = "experiment-a6-jspace-followup-v1-h100"
PARENT_ARCHIVE = "792014d8523d4530924cb0335b8a425f2631581b29d297fbf3063b55739bb28f"


def conditions() -> list[tuple[str, int]]:
    return [(name, 0) for name in ("native", "full_delta", "sham")] + [
        (method, k) for k in BUDGETS for method in (*METHODS, *("random_" + s for s in METHODS))
    ]


def name(method: str, k: int) -> str:
    return method if not k else f"{method}_k{k}"


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text())
    study = config.get("study")
    if study not in (STUDY, FOLLOWUP_STUDY):
        raise ValueError("unknown frozen A6 study")
    fixed = {
        "study": study,
        "revision": REVISION,
        "seed": 17,
        "layer": 0,
        "site": "lamp_region",
        "budgets": list(BUDGETS),
        "methods": list(METHODS),
        "prompts": list(PROMPTS),
        "cohort_images": 8,
        "max_screen_images": 60,
        "fit_photographs": 16,
        "development_photographs": 8,
        "fit_contexts": 4,
        "fit_cap_seconds": 2700 if study == FOLLOWUP_STUDY else 1200,
        "benchmark_cells": 70,
        "parity_atol": 1e-5,
        "final_logit_atol": 1e-5,
        "candidate_batch_size": 1,
        "mask_fill": 128,
        "test_split_used": False,
        "forecast_floor_seconds_per_cell": 5.0,
    }
    if (
        any(config.get(k) != v for k, v in fixed.items())
        or config["execution_budget_seconds"] != 14400
        or config["forecast_buffer"] < 1.25
        or config["reserve_disk_bytes"] < 2 * 1024**3
    ):
        raise ValueError("A6 sites, partition sizes, methods, budgets and tolerances are frozen")
    if study == FOLLOWUP_STUDY and (
        config.get("parent_archive_sha256") != PARENT_ARCHIVE
        or config.get("deterministic_gradients") is not True
        or config.get("cohort_policy") != "reuse_verified_A6_cohort_with_known_parent_outcomes"
        or not re.fullmatch(r"[0-9a-f]{64}", config.get("parent_manifest_sha256", ""))
    ):
        raise ValueError("follow-up requires the verified existing A6 cohort")
    return config


def approval(path: Path, study: str = STUDY) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    if (
        study not in (STUDY, FOLLOWUP_STUDY)
        or value.get("study") != study
        or value.get("approved") is not True
        or not 0 < value.get("max_hours", 0) <= 4
        or not 0 < value.get("max_project_service_units", 0) <= 16
        or any(
            value.get(k) != 1
            for k in ("reserved_gpu_count", "visible_gpu_count", "execution_queues")
        )
        or value.get("a5_resources_released_verified") is not True
        or study == FOLLOWUP_STUDY
        and (
            value.get("a6_resources_released_verified") is not True
            or value.get("max_fit_seconds") != 2700
            or not 0 < value.get("remaining_fit_seconds", 2700) <= 2700
        )
    ):
        raise ValueError("fresh explicit A6 single-H100 authorization required")
    return value


def parent_material(
    directory: Path, config: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha256_file(directory / "manifest.json") != config["parent_manifest_sha256"]:
        raise ValueError("parent manifest changed")
    manifest = json.loads((directory / "manifest.json").read_text())
    files = manifest["files"]
    expected = {
        "selected.json",
        *(p.relative_to(directory).as_posix() for p in (directory / "screen").glob("*.json")),
    }
    if (
        manifest["parent_archive_sha256"] != PARENT_ARCHIVE
        or manifest["parent_gpu_producer"] != "379af7280f7631517082d77e6a3555ae036100ee"
        or manifest["parent_outcomes_known"] is not True
        or manifest["new_blind_confirmation"] is not False
        or set(files) != expected
        or len(files) != 25
    ):
        raise ValueError("parent cohort lineage/inventory differs")
    for name, digest in files.items():
        if name != "selected.json" and not re.fullmatch(r"screen/[0-9a-f]{64}\.json", name):
            raise ValueError("unsafe parent artifact path")
        if sha256_file(directory / name) != digest:
            raise ValueError("parent cohort/screen record changed")
    cohort = json.loads((directory / "selected.json").read_text())
    if cohort["original_images"] != 8 or len(cohort["pairs"]) != 10:
        raise ValueError("follow-up must retain all eight photos and ten pairs")
    return cohort, manifest


def training_material(
    directory: Path, config: Mapping[str, Any]
) -> tuple[dict[str, Any], torch.Tensor]:
    if (
        sha256_file(directory / "source.json") != config["source_sha256"]
        or sha256_file(directory / "svd.pt") != config["svd_sha256"]
    ):
        raise ValueError("frozen A6 source/basis changed")
    source = json.loads((directory / "source.json").read_text())
    artifact = torch.load(directory / "svd.pt", map_location="cpu", weights_only=True)
    fit, dev = source["partition"]["fit"], source["partition"]["development"]
    if (
        source["revision"] != REVISION
        or source["a5_archive_sha256"] != A5_ARCHIVE
        or source["a5_producer"] != A5_PRODUCER
        or source["site"] != config["site"]
        or len(set(fit)) != 16
        or len(set(dev)) != 8
        or set(fit) & set(dev)
        or len(set(source["excluded_original_images"])) != 367
        or not set(fit + dev).issubset(source["excluded_original_images"])
        or artifact["fit_images"] != fit
        or source["engineering_image"] not in source["excluded_original_images"]
    ):
        raise ValueError("A6 fitting, development and exposure lineage invalid")
    basis = artifact["vectors"]
    project(torch.zeros(1, 3584), basis, 25)
    if basis.shape != (25, 3584):
        raise ValueError("frozen width-3584 rank-25 basis required")
    return source, basis


def engineering(
    runtime: Any,
    root: Path,
    annotation: Any,
    config: Mapping[str, Any],
    output: Path,
    budget: ExecutionBudget,
) -> dict[str, Any]:
    started = time.perf_counter()
    qa = spatial_engineering(
        runtime, root, annotation, {**config, "benchmark_cells": 64}, output, budget
    )
    store, checks = CellStore(output / "compact-engineering"), []
    for prompt in config["prompts"]:
        pair = _pair(runtime, root, annotation, prompt)
        mapping = pair_mapping(runtime, pair, annotation)
        positions = mapping["positions"][config["site"]]
        site = region_site(pair["corrupt_prepared"], positions)
        logits, clean, _ = prefill(runtime, pair["clean_prepared"], layers=[0])
        _, masked, _ = prefill(runtime, pair["corrupt_prepared"], layers=[0])
        delta = clean[0][positions].double() - masked[0][positions].double()
        full, _ = bf16_source(masked[0], positions, delta)
        if not torch.equal(full[positions], clean[0][positions]):
            raise ValueError("full difference failed exact native BF16 reconstruction")
        candidates = answer_candidates(annotation.labels, annotation.labels)
        rows = {}
        for method, source in [("native", clean), ("full_delta", {0: full}), ("sham", None)]:
            rows[method] = _once(
                store,
                ["qa", prompt, method],
                budget,
                partial(
                    assess_scope, runtime, pair, prompt, candidates, logits, site, source, False
                ),
            )
        native_logits, _, _ = prefill(runtime, pair["corrupt_prepared"], site=site, states=clean)
        delta_logits, _, _ = prefill(runtime, pair["corrupt_prepared"], site=site, states={0: full})
        error = logit_comparison(native_logits, delta_logits)["max_abs_logit_error"]
        if error > 1e-5:
            raise ValueError("full difference changed native next-token logits")
        checks.append(
            {
                **parity_check(rows["native"], rows["full_delta"], 1e-5),
                "next_token_max_abs_error": error,
            }
        )
        baseline = CellStore(output / "engineering").get(["qa", prompt, "masked"])
        if baseline is None:
            raise ValueError("missing engineering masked reference")
        masked_logits, _, _ = prefill(runtime, pair["corrupt_prepared"])
        sham_logits, _, _ = prefill(runtime, pair["corrupt_prepared"], site=site)
        error = logit_comparison(masked_logits, sham_logits)["max_abs_logit_error"]
        if error > 1e-5:
            raise ValueError("sham changed masked next-token logits")
        checks.append(
            {**parity_check(baseline, rows["sham"], 1e-5), "next_token_max_abs_error": error}
        )
    if len(store.rows()) != 6:
        raise ValueError("compact engineering inventory incomplete")
    return {
        **qa,
        "measured_cells": 70,
        "compact_identity": checks,
        "peak_vram_bytes": max(
            qa["peak_vram_bytes"], *(r["peak_vram_bytes"] for r in store.rows())
        ),
        "seconds_per_cell": (time.perf_counter() - started) / 70,
    }


def build_dictionaries(
    runtime: Any,
    fit_contexts: list[Any],
    output: Path,
    budget: ExecutionBudget,
    config: Mapping[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if (output / "dictionaries.json").exists():
        saved = json.loads((output / "dictionaries.json").read_text())
        restored = {}
        for method, record in saved["dictionaries"].items():
            path = output / f"dictionaries/{method}.pt"
            if sha256_file(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("saved dictionary artifact changed")
            tensor = torch.load(path, weights_only=True, map_location="cpu")["dictionary"]
            if tensor_material_sha256(tensor) != record["dictionary_material_sha256"]:
                raise ValueError("dictionary material differs")
            restored[method] = tensor.to(runtime.device)
        return restored, saved["jspace_status"]
    started = time.perf_counter()
    ids = eligible_token_ids(
        runtime.model.get_output_embeddings().weight.shape[0],
        len(runtime.processor.tokenizer),
        set(runtime.processor.tokenizer.all_special_ids),
    )
    head = runtime.model.get_output_embeddings().weight
    gain = runtime.architecture.final_norm.weight

    def save_context(index: int, rows: torch.Tensor) -> None:
        save_numerical(output / f"transport-contexts/{index}.pt", {"matrix": rows})

    def save_probe(rows: torch.Tensor) -> None:
        save_numerical(output / "transport-probes.pt", {"rows": rows})

    transport, metadata = fit_transport(
        runtime,
        fit_contexts,
        cap_seconds=config["fit_cap_seconds"],
        check=budget.check,
        remaining=budget.remaining,
        approved_cap_seconds=2700 if config["study"] == FOLLOWUP_STUDY else 1200,
        save_context=save_context if config["study"] == FOLLOWUP_STUDY else None,
        deterministic_backward=config.get("deterministic_gradients", False),
        save_probe=save_probe if config["study"] == FOLLOWUP_STUDY else None,
    )
    freeze(output / "transport-fit.json", metadata)
    ordinary = build_token_dictionary(head, gain, ids, jacobian=None, device=runtime.device)
    dictionaries = {"ordinary": ordinary}
    records = {"ordinary": dictionary_provenance(ordinary, head, gain, ids, None)}
    save_numerical(
        output / "dictionaries/ordinary.pt", {"dictionary": ordinary.cpu(), "eligible_ids": ids}
    )
    if transport is not None:
        save_numerical(output / "transport.pt", {"matrix": transport})
        try:
            dictionaries["jspace"] = build_token_dictionary(
                head, gain, ids, jacobian=transport, device=runtime.device
            )
        except (torch.cuda.OutOfMemoryError, JSpaceError) as exc:
            torch.cuda.empty_cache()
            metadata = {
                **metadata,
                "status": "blocked",
                "reason": type(exc).__name__,
                "detail": str(exc),
            }
        if "jspace" in dictionaries:
            records["jspace"] = dictionary_provenance(
                dictionaries["jspace"], head, gain, ids, transport
            )
            records["jspace"]["transport"] = "complete block0-to27 four-context fit; not late J100"
            save_numerical(
                output / "dictionaries/jspace.pt",
                {"dictionary": dictionaries["jspace"].cpu(), "eligible_ids": ids},
            )
            if config["study"] == FOLLOWUP_STUDY:
                audit_indices = torch.randperm(
                    len(ids), generator=torch.Generator().manual_seed(17)
                )[:96]
                save_numerical(
                    output / "dictionary-audit.pt",
                    {
                        "indices": audit_indices,
                        "unembedding_rows": head.detach()[ids[audit_indices].to(head.device)].cpu(),
                        "final_norm_gain": gain.detach().cpu(),
                    },
                )
    freeze(
        output / "dictionaries.json",
        {
            "dictionaries": records,
            "jspace_status": metadata,
            "seconds": time.perf_counter() - started,
        },
    )
    return dictionaries, metadata


def component_payloads(
    delta: torch.Tensor, basis: torch.Tensor, dictionaries: Mapping[str, torch.Tensor]
) -> dict[tuple[str, int], dict[str, Any]]:
    result = {("svd", k): project(delta, basis, k) for k in BUDGETS}
    for method, dictionary in dictionaries.items():
        result.update(
            {(method, k): payload for k, payload in signed_pursuit(delta, dictionary).items()}
        )
    return result


def measure_compact(
    runtime: Any,
    pair: Any,
    selected: Any,
    candidates: Any,
    logits: torch.Tensor,
    site: Any,
    source: torch.Tensor,
    baseline: Any,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        **measure_pair(
            runtime, pair, selected, candidates, logits, site, {0: source}, baseline, "C"
        ),
        **metadata,
    }


def search(
    runtime: Any,
    root: Path,
    annotations: Mapping[str, Any],
    cohort: Mapping[str, Any],
    basis: torch.Tensor,
    dictionaries: Mapping[str, torch.Tensor],
    output: Path,
    budget: ExecutionBudget,
    config: Mapping[str, Any],
) -> None:
    store = CellStore(output / "cells")
    for selected in cohort["pairs"]:
        identity, prompt = selected["base_image_id"], selected["prompt_id"]
        pair = _pair(runtime, root, annotations[identity], prompt)
        if (
            pair["image_sha256"] != selected["image_sha256"]
            or pair_mapping(runtime, pair, annotations[identity]) != selected["mapping"]
        ):
            raise ValueError("frozen native photo/map differs")
        logits, _ = capture_pair(
            runtime, pair, [0], output / "states", [identity, prompt, 0], budget
        )
        native = torch.load(
            output / "states" / (stable_hash([identity, prompt, 0]) + ".pt"),
            map_location="cpu",
            weights_only=True,
        )
        clean, masked = native["clean"][0], native["corrupted"][0]
        candidates = answer_candidates(
            selected["true_labels"], selected["clean"]["predicted_labels"]
        )
        baselines = {
            c: _once(
                store,
                [identity, prompt, c],
                budget,
                partial(measure_baseline, runtime, pair, selected, candidates, logits, c),
            )
            for c in ("clean", "corrupted")
        }
        positions = selected["mapping"]["positions"][config["site"]]
        delta = clean[positions].double() - masked[positions].double()
        payloads = component_payloads(delta, basis, dictionaries) if positions else {}
        for method, k in conditions():
            condition = "C:0:" + name(method, k)
            key = [identity, prompt, condition]
            reason = (
                "no_frozen_spatial_positions"
                if not positions
                else "compatible_jspace_arm_blocked"
                if "jspace" in method and "jspace" not in dictionaries
                else None
            )
            if reason:
                row = {
                    "status": "unavailable",
                    "base_image_id": identity,
                    "prompt_id": prompt,
                    "condition": condition,
                    "method": method,
                    "k": k,
                    "reason": reason,
                }
                old = store.get(key)
                if old is None:
                    store.put(key, row)
                elif old != {"cell_key": key, **row}:
                    raise ValueError("unavailable condition changed")
                continue
            site = region_site(pair["corrupt_prepared"], positions)
            component: dict[str, Any] | None = None
            reconstruction = None
            matching = None
            if method in ("native", "full_delta", "sham"):
                source, applied = bf16_source(
                    masked, positions, torch.zeros_like(delta) if method == "sham" else delta
                )
                applied.update(applied_quality(delta, source, masked, positions))
                if method != "sham" and not torch.equal(source[positions], clean[positions]):
                    raise ValueError("native/full-difference restoration mismatch")
            else:
                primary = method.removeprefix("random_")
                component = payloads[primary, k]
                edit = reconstruct(component)
                _, primary_applied = bf16_source(masked, positions, edit)
                if method.startswith("random_"):
                    rank = metrics(delta, edit, component["vectors"], component["coefficients"])[
                        "effective_span_rank"
                    ]
                    seed = int(
                        stable_hash([17, identity, prompt, primary, k, "random-subspace"])[:12], 16
                    )
                    component = {
                        **project(delta, random_basis(delta.shape[1], rank, seed), max(rank, 1)),
                        "seed": seed,
                    }
                    edit = reconstruct(component)
                    matching = primary_applied["applied_bf16_edit_norm"]
                source, applied = bf16_source(masked, positions, edit, norm_target=matching)
                applied.update(applied_quality(delta, source, masked, positions))
                reconstruction = metrics(
                    delta, edit, component["vectors"], component["coefficients"]
                )
                component["applied_bf16_values"] = source[positions].clone()
                artifact = output / "components" / (stable_hash(key) + ".pt")
                applied["component_artifact_sha256"] = save_numerical(artifact, component)
                if method.startswith("random_") and not applied["norm_match_valid"]:
                    unavailable = {
                        "status": "unavailable",
                        "base_image_id": identity,
                        "prompt_id": prompt,
                        "condition": condition,
                        "method": method,
                        "k": k,
                        "reason": "bf16_norm_tolerance_unmet",
                        "application": applied,
                    }
                    old = store.get(key)
                    if old is None:
                        store.put(key, unavailable)
                    elif old != {"cell_key": key, **unavailable}:
                        raise ValueError("unavailable norm control changed")
                    continue

            metadata = {
                "condition": condition,
                "method": method,
                "k": k,
                "component": reconstruction,
                "application": applied,
                "direction_source": "oracle_clean_donor",
                "spatial_site": config["site"],
                "mapping_sha256": stable_hash(selected["mapping"]),
            }
            _once(
                store,
                key,
                budget,
                partial(
                    measure_compact,
                    runtime,
                    pair,
                    selected,
                    candidates,
                    logits,
                    site,
                    source,
                    baselines["corrupted"],
                    metadata,
                ),
            )
        if positions:
            full = store.get([identity, prompt, "C:0:full_delta"])
            reference = store.get([identity, prompt, "C:0:native"])
            sham = store.get([identity, prompt, "C:0:sham"])
            if full is None or reference is None or sham is None:
                raise ValueError("missing positive/identity reference")
            parity_check(reference, full, 1e-5)
            parity_check(baselines["corrupted"], sham, 1e-5)


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    config = load_config(args.config)
    authorized = approval(args.resource_approval, config["study"])
    parent_dir = getattr(args, "a6_parent", None)
    followup = config["study"] == FOLLOWUP_STUDY
    if followup != (parent_dir is not None):
        raise ValueError("only the authorized J-Space follow-up requires --a6-parent")
    parent_cohort, parent_manifest = (
        parent_material(parent_dir, config) if parent_dir is not None else (None, None)
    )
    deadline = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    if (
        deadline.tzinfo is None
        or not 0 < (deadline - datetime.now(UTC)).total_seconds() <= authorized["max_hours"] * 3600
    ):
        raise ValueError("execution deadline must fit new A6 authorization")
    for path in (
        args.output,
        args.training_artifacts,
        args.a5_run,
        args.dataset_root,
        args.resource_approval,
        *([parent_dir] if parent_dir is not None else []),
    ):
        if _inside_git_worktree(path.resolve()):
            raise ValueError(
                "private data, numerical artifacts and approval must remain outside Git"
            )
    source, basis = training_material(args.training_artifacts, config)
    code = asdict(collect_code_provenance(Path.cwd()))
    if code["git_dirty"]:
        raise ValueError("immutable clean A6 GPU producer required")
    output = args.output
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    freeze(
        output / "protocol.json",
        {
            "config": config,
            "config_sha256": sha256_file(args.config),
            "code": code,
            "source": source,
            "training_basis_material_sha256": tensor_material_sha256(basis),
            "approval_sha256": sha256_file(args.resource_approval),
            "decoding": DECODING,
            "prompts": PROMPTS,
            "deadline": deadline.isoformat(),
            "source_modules": {
                str(p.relative_to(Path(__file__).parent)): sha256_file(p)
                for p in Path(__file__).parent.rglob("*.py")
            },
        },
    )
    freeze(output / "training-source.json", source)
    if parent_manifest is not None:
        assert parent_dir is not None
        freeze(output / "followup-parent.json", parent_manifest)
        for name in parent_manifest["files"]:
            freeze(output / name, json.loads((parent_dir / name).read_text()))
    save_numerical(
        output / "basis.pt", {"vectors": basis, "fit_images": source["partition"]["fit"]}
    )
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_float32_matmul_precision("highest")
        budget = ExecutionBudget(output, config, deadline)
        try:
            budget.check()
            resources = gpu_preflight(config)
            checkpoint = checkpoint_preflight()
            if checkpoint != source["checkpoint"]:
                raise ValueError("pinned model checkpoint bytes differ from A5")
            freeze(output / "checkpoint.json", checkpoint)
            split = load_cardd_split(args.dataset_root, "train")
            if split.annotation_sha256 != config["train_annotation_sha256"]:
                raise ValueError("training annotations differ")
            annotations = {
                a.identity: a for a in split.images if a.eligible and "lamp broken" in a.labels
            }
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if runtime.dtype != torch.bfloat16 or len(runtime.architecture.decoder_blocks) != 28:
                raise ValueError("native BF16 28-block model required")
            contract = processor_contract(runtime.processor)
            if contract["implementation_sha256"] != config["processor_source_sha256"]:
                raise ValueError("processor code differs from verified A5 mapping")
            freeze(
                output / "processor-verification.json",
                {**contract, "ordering": verify_vision_order()},
            )
            if (output / "engineering.json").exists():
                qa = json.loads((output / "engineering.json").read_text())
                if not qa["passed"] or qa["measured_cells"] != 70:
                    raise ValueError("resumed engineering gate is incomplete")
            else:
                qa = engineering(
                    runtime,
                    args.dataset_root,
                    annotations[source["engineering_image"]],
                    config,
                    output,
                    budget,
                )
                freeze(output / "engineering.json", qa)
            rate = max(config["forecast_floor_seconds_per_cell"], qa["seconds_per_cell"])
            equivalents = 2 * config["max_screen_images"] * len(PROMPTS) + 2 * config[
                "cohort_images"
            ] * (len(conditions()) + 10)
            if parent_cohort is not None:
                equivalents = len(parent_cohort["pairs"]) * (len(conditions()) + 10)
            budget.admit(
                "all-stages", equivalents + int((config["fit_cap_seconds"] + 1800) / rate) + 1, rate
            )
            a5 = json.loads((args.a5_run / "selected.json").read_text())
            if sha256_file(args.a5_run / "selected.json") != source["a5_cohort_sha256"]:
                raise ValueError("A5 training context lineage differs")
            fitting = [p for p in a5["pairs"] if p["base_image_id"] in source["partition"]["fit"]][
                :4
            ]
            freeze(
                output / "fit-contexts.json",
                {"keys": [[p["base_image_id"], p["prompt_id"]] for p in fitting]},
            )
            contexts = []
            for p in fitting:
                context = _pair(
                    runtime, args.dataset_root, annotations[p["base_image_id"]], p["prompt_id"]
                )
                if (
                    context["image_sha256"] != p["image_sha256"]
                    or prepared_input_hash(context["clean_prepared"])
                    != p["clean"]["prepared_input_sha256"]
                ):
                    raise ValueError("Jacobian training photograph/input differs from A5")
                contexts.append(context["clean_prepared"])
            fit_config = {
                **config,
                "fit_cap_seconds": min(
                    config["fit_cap_seconds"],
                    authorized.get("remaining_fit_seconds", config["fit_cap_seconds"]),
                ),
            }
            dictionaries, fit = build_dictionaries(runtime, contexts, output, budget, fit_config)
            if followup and "jspace" not in dictionaries:
                raise RuntimeError(f"full J-Space construction blocked: {fit['reason']}")
            qa_pair = _pair(
                runtime, args.dataset_root, annotations[source["engineering_image"]], "closed_v1"
            )
            _, qa_native = capture_pair(
                runtime, qa_pair, [0], output / "benchmark-states", ["compact-benchmark"], budget
            )
            saved = torch.load(
                output / "benchmark-states" / (stable_hash(["compact-benchmark"]) + ".pt"),
                weights_only=True,
                map_location="cpu",
            )
            positions = pair_mapping(runtime, qa_pair, annotations[source["engineering_image"]])[
                "positions"
            ][config["site"]]
            if (output / "decomposition-benchmark.json").exists():
                decomposition_seconds = json.loads(
                    (output / "decomposition-benchmark.json").read_text()
                )["seconds_per_pair"]
            else:
                started = time.perf_counter()
                component_payloads(
                    qa_native[0][positions].double() - saved["corrupted"][0][positions].double(),
                    basis,
                    dictionaries,
                )
                decomposition_seconds = time.perf_counter() - started
                freeze(
                    output / "decomposition-benchmark.json",
                    {
                        "seconds_per_pair": decomposition_seconds,
                        "methods": list(dictionaries),
                        "k_max": 25,
                        "native_positions": len(positions),
                    },
                )
            budget.admit(
                "postfit-screen-and-science",
                equivalents + int(16 * decomposition_seconds / rate) + 1,
                rate,
            )
            cohort_path = output / "selected.json"
            if cohort_path.exists():
                cohort = json.loads(cohort_path.read_text())
            else:
                pairs = recruit(
                    runtime,
                    args.dataset_root,
                    list(annotations.values()),
                    set(source["excluded_original_images"]),
                    config,
                    CellStore(output / "screen"),
                    budget,
                )
                cohort = {
                    "pairs": pairs,
                    "original_images": len({p["base_image_id"] for p in pairs}),
                    "frozen_before_compact_outcomes": True,
                }
                freeze(cohort_path, cohort)
            ids = {p["base_image_id"] for p in cohort["pairs"]}
            if (
                ids & set(source["excluded_original_images"])
                or len(ids) > 8
                or not ids
                or not cohort["frozen_before_compact_outcomes"]
            ):
                raise ValueError("confirmatory image separation/freeze violated")
            search(
                runtime,
                args.dataset_root,
                annotations,
                cohort,
                basis,
                dictionaries,
                output,
                budget,
                config,
            )
            freeze(
                output / "completed.json",
                {
                    "planned_cells": len(cohort["pairs"]) * (len(conditions()) + 2),
                    "jspace_status": fit["status"],
                    "part_b_executed": False,
                },
            )
            freeze(output / "resources.json", resources)
        except BaseException as exc:
            budget.finish("failed", f"{type(exc).__name__}: {exc}")
            raise
        else:
            budget.finish("completed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in (
        "config",
        "training-artifacts",
        "a5-run",
        "dataset-root",
        "resource-approval",
        "output",
    ):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--reservation-ends-at", required=True)
    parser.add_argument("--a6-parent", type=Path)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
