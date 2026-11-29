"""A7 private preparation and approval-gated, checkpointed H100 execution."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .artifacts import collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact_data import save_numerical
from .data.cardd import EXPECTED_DAMAGE_CLASSES, load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import DECODING, PROMPTS, ExperimentRuntime, prepared_input_hash
from .models.restoration import RestorationSite
from .models.spatial import processor_contract
from .restoration_early_run import freeze
from .restoration_sites import (
    canonical_answer,
    generate,
    logit_comparison,
    parity_check,
    prefill,
    score_answers,
)
from .restoration_sites_run import CellStore, ExecutionBudget, checkpoint_preflight, gpu_preflight
from .reusable import (
    CONDITIONS,
    STUDY,
    application,
    controls,
    forecast,
    load_config,
    load_prototype,
    select_cohort,
    verify_traces,
)


def private(*paths: Path) -> None:
    if any(_inside_git_worktree(p.resolve()) for p in paths):
        raise ValueError("licensed/private material must remain outside Git")


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Read only training annotations/selected bytes; no model, outcome screening or test access."""
    os.umask(0o077)
    config = load_config(args.config)
    private(
        args.output,
        args.prototype,
        args.exposure,
        args.additional_exclusions,
        args.dataset_root,
        args.training_source,
    )
    if args.output.exists():
        raise ValueError("preparation needs a new private directory")
    proto = load_prototype(args.prototype)
    exposure = json.loads(args.exposure.read_text())
    old = exposure["excluded_original_images"]
    if (
        len(old) != 379
        or len(set(old)) != 379
        or stable_hash(sorted(old)) != config["exposure_content_sha256"]
        or exposure["training_only_prototype_sha256"] != config["prototype_sha256"]
    ):
        raise ValueError("379-photo handoff/prototype lineage differs")
    extra = json.loads(args.additional_exclusions.read_text())
    additions = extra["excluded_original_images"]
    if len(additions) != len(set(additions)) or not extra.get("basis"):
        raise ValueError("document additional exposures explicitly")
    excluded = set(old) | set(additions)
    if not set(proto["training_images"]).issubset(excluded):
        raise ValueError("prototype fitting photos missing from exposure ledger")
    training = json.loads(args.training_source.read_text())
    if sha256_file(
        args.training_source
    ) != "dc5ca2bb09ba1522397a7a9d0bc7bbe0da8b408c394020603d04530453b5bd73" or set(
        proto["training_images"]
    ) != set(training["partition"]["fit"]):
        raise ValueError("prototype training partition/checkpoint lineage differs")
    split = load_cardd_split(args.dataset_root, "train")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("training annotation bytes differ")
    identities = {a.identity for a in split.images}
    if not excluded.issubset(identities):
        raise ValueError("exclusion ledger contains unknown or non-training identities")
    qa = next(a for a in split.images if a.identity == training["engineering_image"])
    chosen = select_cohort(split.images, excluded)
    cohort = []
    for a in chosen:
        cohort.append(
            {
                "base_image_id": a.identity,
                "relative_path": a.relative_path.as_posix(),
                "image_sha256": sha256_file(args.dataset_root / a.relative_path),
                "width": a.width,
                "height": a.height,
                "labels": list(a.labels),
                "stratum": "positive" if "lamp broken" in a.labels else "negative",
            }
        )
    if len({r["image_sha256"] for r in cohort}) != 16:
        raise ValueError("selected photos contain duplicate byte identities")
    args.output.mkdir(parents=True, mode=0o700)
    shutil.copyfile(args.prototype, args.output / "prototype.pt")
    save_numerical(args.output / "controls.pt", controls())
    freeze(args.output / "cohort.json", {"photographs": cohort, "selected_before_inference": True})
    shutil.copyfile(args.config, args.output / "config.json")
    freeze(args.output / "exposure.json", exposure)
    freeze(args.output / "additional-exposure.json", extra)
    freeze(
        args.output / "lineage.json",
        {
            "checkpoint": training["checkpoint"],
            "engineering_image": training["engineering_image"],
            "engineering_photo_sha256": sha256_file(args.dataset_root / qa.relative_path),
            "excluded_original_images": sorted(excluded),
            "training_images": proto["training_images"],
            "legacy_readout_exposure_caveat": exposure["legacy_readout_exposure_caveat"],
            "additional_exposure_review_required": extra.get("reviewed") is not True,
            "train_annotation_sha256": split.annotation_sha256,
        },
    )
    manifest = {
        "study": STUDY,
        "config_sha256": sha256_file(args.config),
        "files": {p.name: sha256_file(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        "scientific_cells": 192,
        "model_inference_performed": False,
        "test_split_used": False,
        "scope": (
            "A1-A6/source-fit plus documented additional exclusions; not globally never-exposed"
        ),
    }
    freeze(args.output / "manifest.json", manifest)
    return {
        "prepared_manifest_sha256": sha256_file(args.output / "manifest.json"),
        "photographs": 16,
        "prior_exclusions": 379,
        "additional_exclusions": len(set(additions) - set(old)),
        "scientific_cells": 192,
        "forecast": forecast(),
        "exposure_review_required": extra.get("reviewed") is not True,
    }


def prepared_material(
    directory: Path, config_path: Path, *, pinned_manifest_sha256: str | None = None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = load_config(config_path)
    if pinned_manifest_sha256 is not None and sha256_file(
        directory / "manifest.json"
    ) != pinned_manifest_sha256:
        raise ValueError("pinned A7 manifest changed")
    m = json.loads((directory / "manifest.json").read_text())
    expected = {
        "prototype.pt",
        "controls.pt",
        "controls.json",
        "cohort.json",
        "config.json",
        "exposure.json",
        "additional-exposure.json",
        "lineage.json",
    }
    if (
        set(m["files"]) != expected
        or m["study"] != STUDY
        or m["config_sha256"] != sha256_file(config_path)
    ):
        raise ValueError("prepared inventory/configuration differs")
    for name, digest in m["files"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError("prepared file changed")
    if json.loads((directory / "config.json").read_text()) != config:
        raise ValueError("prepared frozen config differs")
    proto = load_prototype(directory / "prototype.pt")
    # The pinned manifest already binds the archived random tensors by file digest.
    if pinned_manifest_sha256 is None:
        saved = torch.load(directory / "controls.pt", map_location="cpu", weights_only=True)
        expected_controls = controls()
        if set(saved) != set(expected_controls) or any(
            not torch.allclose(saved[k], v, atol=1e-12, rtol=0)
            for k, v in expected_controls.items()
        ):
            raise ValueError("frozen seeded control directions differ")
    cohort = json.loads((directory / "cohort.json").read_text())
    lineage = json.loads((directory / "lineage.json").read_text())
    handoff = json.loads((directory / "exposure.json").read_text())
    extra = json.loads((directory / "additional-exposure.json").read_text())
    old = handoff["excluded_original_images"]
    if (
        len(set(old)) != 379
        or stable_hash(sorted(old)) != config["exposure_content_sha256"]
        or set(lineage["excluded_original_images"])
        != set(old) | set(extra["excluded_original_images"])
    ):
        raise ValueError("prepared exposure union changed")
    entries = cohort["photographs"]
    if (
        cohort.get("selected_before_inference") is not True
        or len(entries) != 16
        or len({r["base_image_id"] for r in entries}) != 16
        or len({r["image_sha256"] for r in entries}) != 16
        or any(r["base_image_id"] in lineage["excluded_original_images"] for r in entries)
        or any(not r["base_image_id"].startswith("train:") for r in entries)
        or any(sum(r["stratum"] == s for r in entries) != 8 for s in ("positive", "negative"))
        or any(("lamp broken" in r["labels"]) != (r["stratum"] == "positive") for r in entries)
    ):
        raise ValueError("frozen cohort separation/strata invalid")
    return proto, cohort, lineage


def approval(path: Path, prepared: Path, config: Path, producer: str) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    fixed = {
        "study": STUDY,
        "approved": True,
        "reserved_gpu_count": 1,
        "visible_gpu_count": 1,
        "execution_queues": 1,
        "max_model_fit_seconds": 0,
        "a6_resources_released_verified": True,
        "additional_exposure_reviewed": True,
        "final_test_untouched": True,
        "producer_commit": producer,
        "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
        "config_sha256": sha256_file(config),
    }
    if (
        any(value.get(k) != v for k, v in fixed.items())
        or not 0 < value.get("max_hours", 0) <= 4
        or not 0 < value.get("max_project_service_units", 0) <= 16
        or not isinstance(value.get("scientific_reviewer"), str)
        or not value["scientific_reviewer"].strip()
    ):
        raise ValueError("fresh reviewed A7 execution/resource authorization required")
    return value


def candidates(labels: list[str]) -> dict[str, str]:
    without = [x for x in labels if x != "lamp broken"]
    with_lamp = [x for x in EXPECTED_DAMAGE_CLASSES if x in {*without, "lamp broken"}]
    return {
        "annotated": canonical_answer(labels),
        "with_lamp": canonical_answer(with_lamp),
        "without_lamp": canonical_answer(without),
    }


def assess(
    runtime: Any,
    image: Image.Image,
    prompt: str,
    prepared: Any,
    answers: Mapping[str, str],
    reference: torch.Tensor,
    site: RestorationSite | None,
    source: torch.Tensor | None,
    zero: bool = False,
) -> dict[str, Any]:
    logits, _, trace = prefill(
        runtime,
        prepared,
        site=site,
        states={site.layer: source} if source is not None and site else None,
        zero=zero,
    )
    generation = generate(
        runtime,
        prepared,
        site=site,
        states={site.layer: source} if source is not None and site else None,
        zero=zero,
    )
    scores = score_answers(
        runtime,
        image,
        prompt,
        answers,
        prepared,
        site=site,
        states={site.layer: source} if source is not None and site else None,
        zero=zero,
    )
    if not torch.isfinite(logits).all() or any(
        not math.isfinite(s["log_likelihood"])
        or any(not math.isfinite(v) for v in s["token_log_likelihoods"])
        for s in scores.values()
    ):
        raise ValueError("nonfinite logits or complete-answer likelihood")
    return {
        "generation": generation,
        "scores": scores,
        "prefill_trace": trace,
        "next_token": logit_comparison(reference, logits),
        "margin": scores["with_lamp"]["log_likelihood"] - scores["without_lamp"]["log_likelihood"],
        "prepared_input_sha256": prepared_input_hash(prepared),
    }


def persist(
    store: CellStore,
    key: list[str],
    budget: Any,
    metadata: Mapping[str, Any],
    fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    previous = store.get(key)
    if previous is not None:
        if previous["status"] == "failed":
            raise RuntimeError(
                "failed cell is immutable; preserve run before a separately reviewed retry"
            )
        return previous
    budget.check()
    started = time.perf_counter()
    try:
        value = fn()
    except Exception as exc:
        store.put(key, {**metadata, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
        raise
    return store.put(
        key, {**metadata, **value, "status": "completed", "seconds": time.perf_counter() - started}
    )


def execute_pair(
    runtime: Any,
    image: Image.Image,
    entry: Mapping[str, Any],
    prompt: str,
    prototype: Mapping[str, Any],
    random: Mapping[str, torch.Tensor],
    output: Path,
    budget: Any,
    *,
    engineering: bool = False,
) -> list[dict[str, Any]]:
    prepared = runtime.prepare(image, prompt)
    site = RestorationSite.from_prepared(prepared, 0, "image")
    reference, native, _ = prefill(runtime, prepared, layers=[0])
    base = native[0]
    identity = entry["base_image_id"]
    pair_key = [identity, prompt]
    artifact = output / "inputs" / (stable_hash(pair_key) + ".pt")
    input_sha = save_numerical(
        artifact,
        {
            "baseline_state": base,
            "positions": list(site.positions),
            "prefix_length": site.prefix_length,
            **{"input__" + k: v.cpu() for k, v in prepared.model_inputs.items()},
        },
    )
    answers = candidates(list(entry["labels"]))
    store = CellStore(output / "cells")
    planned = (*CONDITIONS, "zero", "native_copy") if engineering else CONDITIONS
    sources: dict[str, tuple[torch.Tensor | None, dict[str, Any]]] = {
        "baseline": (None, {}),
        "sham": (None, {}),
    }
    sources["prototype"] = application(
        base, prepared, prototype=prototype, evaluation_image=identity
    )
    for condition, vector in random.items():
        sources[condition] = application(
            base,
            prepared,
            prototype=prototype,
            evaluation_image=identity,
            control_direction=vector,
            norm_target=sources["prototype"][1]["applied_bf16_edit_norm"],
        )
    if engineering:
        sources.update({"zero": (None, {}), "native_copy": (base, {})})
    rows = []
    for condition in planned:
        source, applied = sources[condition]
        metadata = {
            "base_image_id": identity,
            "prompt_id": prompt,
            "condition": condition,
            "stratum": entry["stratum"],
            "true_labels": list(entry["labels"]),
            "input_artifact_sha256": input_sha,
            "site": asdict(site),
            "application": applied,
        }
        key = [identity, prompt, condition]
        if source is not None:
            applied["artifact_sha256"] = save_numerical(
                output / "edits" / (stable_hash(key) + ".pt"),
                {
                    "applied_rows": source[list(site.positions)].clone(),
                    "application": dict(applied),
                },
            )
        if source is not None and not applied.get("norm_match_valid", True):
            prior = store.get(key)
            value = {**metadata, "status": "unavailable", "reason": "bf16_norm_tolerance_unmet"}
            rows.append(prior if prior is not None else store.put(key, value))
            continue

        def produce(
            condition: str = condition,
            source: torch.Tensor | None = source,
            metadata: Mapping[str, Any] = metadata,
            applied: Mapping[str, Any] = applied,
        ) -> dict[str, Any]:
            value = assess(
                runtime,
                image,
                prompt,
                prepared,
                answers,
                reference,
                None if condition == "baseline" else site,
                source,
                condition == "zero",
            )
            if condition != "baseline":
                verify_traces(
                    {**metadata, **value}, float(applied.get("applied_bf16_edit_norm", 0))
                )
            return value

        row = persist(store, key, budget, metadata, produce)
        rows.append(row)
    baseline = rows[0]
    for row in rows:
        if row["condition"] in ("sham", "zero", "native_copy"):
            parity_check(baseline, row, 1e-5)
            if row["next_token"]["max_abs_logit_error"] > 1e-5:
                raise ValueError("identity changed initial logits")
    if engineering:
        logits, states, _ = prefill(runtime, prepared, layers=[27])
        changed, _, _ = prefill(
            runtime,
            prepared,
            site=RestorationSite.from_prepared(prepared, 27, "prefix"),
            states=states,
        )
        if logit_comparison(logits, changed)["max_abs_logit_error"] > 1e-5:
            raise ValueError("final-block numerical sanity failed")
        save_numerical(
            output / "final-logits" / (prompt + ".pt"), {"reference": logits, "changed": changed}
        )
    return rows


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    torch.set_num_threads(4)
    config = load_config(args.config)
    private(args.prepared, args.output, args.dataset_root, args.resource_approval)
    prototype, cohort, lineage = prepared_material(args.prepared, args.config)
    code = asdict(collect_code_provenance(Path.cwd()))
    if code["git_dirty"] or not code["git_commit"]:
        raise ValueError("GPU execution requires an immutable clean producer checkout")
    authorized = approval(args.resource_approval, args.prepared, args.config, code["git_commit"])
    end = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    if (
        end.tzinfo is None
        or not 900 < (end - datetime.now(UTC)).total_seconds() <= authorized["max_hours"] * 3600
    ):
        raise ValueError("deadline must leave preservation time inside fresh authorization")
    for p in Path(__file__).parent.rglob("*.py"):
        committed = (
            subprocess.check_output(["git", "show", f"HEAD:src/vlm_jspace/{p.name}"])
            if p.parent == Path(__file__).parent
            else subprocess.check_output(
                [
                    "git",
                    "show",
                    f"HEAD:src/vlm_jspace/{p.relative_to(Path(__file__).parent).as_posix()}",
                ]
            )
        )
        if p.read_bytes() != committed:
            raise ValueError("producer module not committed")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    freeze(
        args.output / "protocol.json",
        {
            "config": config,
            "config_sha256": sha256_file(args.config),
            "code": code,
            "prompts": PROMPTS,
            "decoding": DECODING,
            "prepared_manifest_sha256": sha256_file(args.prepared / "manifest.json"),
            "approval_sha256": sha256_file(args.resource_approval),
            "reservation_ends_at": end.isoformat(),
            "source_modules": {
                p.relative_to(Path(__file__).parent).as_posix(): sha256_file(p)
                for p in Path(__file__).parent.rglob("*.py")
            },
        },
    )
    for p in args.prepared.iterdir():
        if p.is_file():
            dest = args.output / "prepared" / p.name
            dest.parent.mkdir(exist_ok=True)
            if dest.exists() and sha256_file(dest) != sha256_file(p):
                raise ValueError("resume preparation differs")
            if not dest.exists():
                shutil.copyfile(p, dest)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(args.output, config, end - timedelta(seconds=900))
        try:
            resources = gpu_preflight({**config, "study": "experiment-a6-jspace-followup-v1-h100"})
            checkpoint = checkpoint_preflight()
            if checkpoint != lineage["checkpoint"]:
                raise ValueError("checkpoint bytes differ from A6")
            freeze(args.output / "checkpoint.json", checkpoint)
            split = load_cardd_split(args.dataset_root, "train")
            if split.annotation_sha256 != config["train_annotation_sha256"]:
                raise ValueError("training annotations differ")
            annotation = {a.identity: a for a in split.images}
            expected = [
                a.identity
                for a in select_cohort(split.images, set(lineage["excluded_original_images"]))
            ]
            if expected != [a["base_image_id"] for a in cohort["photographs"]]:
                raise ValueError("frozen deterministic cohort differs")
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if (
                runtime.dtype != torch.bfloat16
                or len(runtime.architecture.decoder_blocks) != 28
                or any(p.requires_grad for p in runtime.model.parameters())
            ):
                raise ValueError("native BF16 frozen 28-block model required")
            contract = processor_contract(runtime.processor)
            previous = json.loads(
                (
                    Path(__file__).resolve().parents[2] / "configs/experiment-a6-v1-h100.json"
                ).read_text()
            )
            if contract["implementation_sha256"] != previous["processor_source_sha256"]:
                raise ValueError("pinned processor implementation differs")
            freeze(args.output / "processor.json", contract)
            random = torch.load(
                args.prepared / "controls.pt", map_location="cpu", weights_only=True
            )
            qa = annotation[lineage["engineering_image"]]
            if (
                sha256_file(args.dataset_root / qa.relative_path)
                != lineage["engineering_photo_sha256"]
            ):
                raise ValueError("engineering photo changed")
            qa_path = args.output / "engineering.json"
            if qa_path.exists():
                saved_qa = json.loads(qa_path.read_text())
                if saved_qa.get("passed") is not True or saved_qa.get("measured_cells") != 18:
                    raise ValueError("invalid saved engineering gate")
                rate = saved_qa["seconds_per_cell"]
            else:
                started = time.perf_counter()
                for prompt in PROMPTS:
                    with Image.open(args.dataset_root / qa.relative_path) as im:
                        entry = {
                            "base_image_id": qa.identity,
                            "labels": list(qa.labels),
                            "stratum": "engineering",
                        }
                        rows = execute_pair(
                            runtime,
                            im.convert("RGB"),
                            entry,
                            prompt,
                            prototype,
                            random,
                            args.output / "engineering",
                            budget,
                            engineering=True,
                        )
                    if any(r["status"] != "completed" for r in rows):
                        raise ValueError("engineering control unavailable; do not start science")
                rate = max(5.0, (time.perf_counter() - started) / 18)
                freeze(
                    qa_path,
                    {
                        "passed": True,
                        "measured_cells": 18,
                        "seconds_per_cell": rate,
                        "forecast": forecast(rate),
                    },
                )
            store = CellStore(args.output / "cells")
            budget.admit("science", 192 - len(store.rows()), rate)
            for entry in cohort["photographs"]:
                actual = annotation[entry["base_image_id"]]
                path = args.dataset_root / actual.relative_path
                if (
                    sha256_file(path) != entry["image_sha256"]
                    or list(actual.labels) != entry["labels"]
                ):
                    raise ValueError("selected photo/annotation changed")
                for prompt in PROMPTS:
                    budget.admit("next-pair", 6, rate)
                    with Image.open(path) as image:
                        execute_pair(
                            runtime,
                            image.convert("RGB"),
                            entry,
                            prompt,
                            prototype,
                            random,
                            args.output,
                            budget,
                        )
            if len(store.rows()) != 192:
                raise ValueError("scientific inventory incomplete")
            freeze(
                args.output / "completed.json",
                {
                    "planned_cells": 192,
                    "a7_executed": True,
                    "test_split_used": False,
                    "resources": resources,
                },
            )
        except BaseException as exc:
            budget.finish("failed", f"{type(exc).__name__}: {exc}")
            raise
        else:
            budget.finish("completed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for name in (
        "config",
        "prototype",
        "exposure",
        "additional-exclusions",
        "training-source",
        "dataset-root",
        "output",
    ):
        prep.add_argument("--" + name, type=Path, required=True)
    execution = sub.add_parser("run")
    for name in ("config", "prepared", "resource-approval", "dataset-root", "output"):
        execution.add_argument("--" + name, type=Path, required=True)
    execution.add_argument("--reservation-ends-at", required=True)
    sub.add_parser("estimate")
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args), indent=2))
    elif args.command == "run":
        run(args)
    else:
        print(json.dumps(forecast(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
