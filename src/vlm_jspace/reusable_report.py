"""A7 independent saved-artifact replay, photo-level metrics and aggregate figures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any, cast

import torch
from PIL import Image

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact_report import load_artifact, replay_bf16
from .data.cardd import EXPECTED_DAMAGE_CLASSES, load_cardd_split
from .experiments import DECODING, PROMPTS, parse_prediction, prepared_input_hash
from .models.qwen_vl import load_qwen_processor, prepare_qwen_input
from .restoration_sites import parity_check
from .reusable import CONDITIONS, select_cohort
from .reusable_run import candidates, prepared_material


def traces(row: Mapping[str, Any], norm: float | None = None) -> int:
    site = row["site"]
    if site["layer"] != 0 or site["scope"] != "image":
        raise ValueError("source layer/scope differs")
    collection = [
        row["prefill_trace"],
        row["generation"]["trace"],
        *(s["trace"] for s in row["scores"].values()),
    ]
    count = 0
    for trace in collection:
        calls = trace["calls"]
        if (
            trace["max_state_error"] != 0
            or trace["max_unselected_error"] != 0
            or trace["verified_calls"] != len(calls)
            or not calls
        ):
            raise ValueError("missing/failed native or protected-coordinate verification")
        for call in calls:
            if (
                call["layer"] != 0
                or call["positions"] != list(site["positions"])
                or call["sequence_length"] < site["prefix_length"]
                or call["generated_positions_checked"]
                != call["sequence_length"] - site["prefix_length"]
                or call["unselected_max_state_error"] != 0
                or call["dtype"] != "torch.bfloat16"
                or len(call["actual_edit_norms"]) != 1
            ):
                raise ValueError("wrong layer/image scope/generated-position protection")
            if norm is not None and any(
                not math.isfinite(n) or abs(n - norm) > 0.001 * norm + 1e-5
                for n in call["actual_edit_norms"]
            ):
                raise ValueError("actual per-forward norm differs from frozen BF16 edit")
        count += len(calls)
    return count


def interval(values: Sequence[float], *, seed: int = 17, resamples: int = 2000) -> dict[str, Any]:
    if not values:
        return {"mean": None, "ci95": None, "photos": 0}
    g = torch.Generator().manual_seed(seed)
    v = torch.tensor(values, dtype=torch.float64)
    idx = torch.randint(len(v), (resamples, len(v)), generator=g)
    q = torch.quantile(v[idx].mean(dim=1), torch.tensor([0.025, 0.975], dtype=torch.float64))
    return {
        "mean": mean(values),
        "ci95": q.tolist(),
        "photos": len(values),
        "interpretation": (
            "descriptive image bootstrap; no significance test; "
            "degenerate intervals do not imply population certainty"
        ),
    }


def aggregate(rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        (a["base_image_id"], p, c)
        for a in cohort["photographs"]
        for p in PROMPTS
        for c in CONDITIONS
    }
    lookup = {tuple(r["cell_key"]): r for r in rows}
    if (
        len(lookup) != len(rows)
        or not set(lookup).issubset(expected)
        or any(r["status"] not in ("completed", "failed", "unavailable") for r in rows)
    ):
        raise ValueError("duplicate/unexpected scientific cells")
    inventory = Counter(lookup[k]["status"] if k in lookup else "missing" for k in expected)
    table = []

    def valid(r: Mapping[str, Any] | None) -> bool:
        return r is not None and r["status"] == "completed"

    def lamp(r: Mapping[str, Any]) -> float:
        return float(
            r["generation"]["parse_success"]
            and "lamp broken" in r["generation"]["predicted_labels"]
        )

    for stratum in ("positive", "negative"):
        photos = [a for a in cohort["photographs"] if a["stratum"] == stratum]
        for condition in CONDITIONS:
            rates: list[float] = []
            metrics: dict[str, list[float]] = {
                k: []
                for k in (
                    "annotation_exact",
                    "other_labels_added",
                    "other_labels_removed",
                    "correct_nonlamp_lost",
                    "new_lamp",
                    "norm",
                    "annotation_ll_gain",
                    "lamp_margin_gain",
                    *(f"reporting:{label}" for label in EXPECTED_DAMAGE_CLASSES),
                    *(f"delta_reporting:{label}" for label in EXPECTED_DAMAGE_CLASSES),
                )
            }
            counts: Counter[str] = Counter()
            subgroups: dict[str, list[float]] = {"initially_omitted": [], "initially_reported": []}
            for entry in photos:
                values = []
                sub: dict[str, list[float]] = {k: [] for k in metrics}
                sg: dict[str, list[float]] = {k: [] for k in subgroups}
                truth = set(entry["labels"])
                for prompt in PROMPTS:
                    r = lookup.get((entry["base_image_id"], prompt, condition))
                    b = lookup.get((entry["base_image_id"], prompt, "baseline"))
                    counts[r["status"] if r else "missing"] += 1
                    if not valid(r):
                        continue
                    assert r is not None
                    generation = r["generation"]
                    counts["invalid_json"] += not generation["parse_success"]
                    values.append(lamp(r))
                    counts["lamp_reports"] += int(lamp(r))
                    parsed = generation["parse_success"]
                    predicted = set(generation["predicted_labels"])
                    for label in EXPECTED_DAMAGE_CLASSES:
                        sub[f"reporting:{label}"].append(float(parsed and label in predicted))
                    sub["annotation_exact"].append(float(parsed and predicted == truth))
                    app = r.get("application", {})
                    sub["norm"].append(float(app.get("applied_bf16_edit_norm", 0)))
                    if valid(b):
                        assert b is not None
                        sub["annotation_ll_gain"].append(
                            r["scores"]["annotated"]["log_likelihood"]
                            - b["scores"]["annotated"]["log_likelihood"]
                        )
                        sub["lamp_margin_gain"].append(r["margin"] - b["margin"])
                        for label in EXPECTED_DAMAGE_CLASSES:
                            sub[f"delta_reporting:{label}"].append(
                                float(parsed and label in predicted)
                                - float(
                                    b["generation"]["parse_success"]
                                    and label in b["generation"]["predicted_labels"]
                                )
                            )
                        if b["generation"]["parse_success"]:
                            baseline = set(b["generation"]["predicted_labels"])
                            initial = (
                                "initially_reported"
                                if "lamp broken" in baseline
                                else "initially_omitted"
                            )
                            sg[initial].append(lamp(r))
                            if parsed:
                                sub["other_labels_added"].append(
                                    float(len((predicted - baseline) - {"lamp broken"}))
                                )
                                sub["other_labels_removed"].append(
                                    float(len((baseline - predicted) - {"lamp broken"}))
                                )
                                sub["correct_nonlamp_lost"].append(
                                    float(len(((baseline & truth) - {"lamp broken"}) - predicted))
                                )
                                sub["new_lamp"].append(
                                    float(
                                        "lamp broken" not in baseline and "lamp broken" in predicted
                                    )
                                )
                if len(values) == len(PROMPTS):
                    rates.append(mean(values))
                for field, v in sub.items():
                    if len(v) == len(PROMPTS):
                        metrics[field].append(mean(v))
                for group, v in sg.items():
                    if v:
                        subgroups[group].append(mean(v))
            measured = (
                interval(rates)
                if len(rates) == len(photos)
                else {"mean": None, "ci95": None, "photos": len(rates)}
            )
            table.append(
                {
                    "stratum": stratum,
                    "condition": condition,
                    "planned_photos": len(photos),
                    "planned_pairs": 2 * len(photos),
                    "counts": dict(counts),
                    "lamp_reporting": measured,
                    "reporting_rate_bounds": [
                        counts["lamp_reports"] / (2 * len(photos)),
                        (counts["lamp_reports"] + 2 * len(photos) - counts["completed"])
                        / (2 * len(photos)),
                    ],
                    "other_metrics": {
                        k: {
                            "mean": mean(v) if len(v) == len(photos) else None,
                            "complete_photos": len(v),
                            "planned_photos": len(photos),
                        }
                        for k, v in metrics.items()
                    },
                    "baseline_strata_descriptive": {k: interval(v) for k, v in subgroups.items()},
                }
            )
    primary = []
    for entry in cohort["photographs"]:
        if entry["stratum"] != "positive":
            continue
        values = []
        for prompt in PROMPTS:
            matched = [
                lookup.get((entry["base_image_id"], prompt, c))
                for c in ("prototype", "random_1", "random_2", "random_3")
            ]
            if all(valid(r) for r in matched):
                complete = [r for r in matched if r is not None]
                values.append(lamp(complete[0]) - mean(lamp(r) for r in complete[1:]))
        if len(values) == 2:
            primary.append(mean(values))
    return {
        "scientific_cells": len(expected),
        "status_counts": dict(inventory),
        "table": table,
        "primary": interval(primary)
        if len(primary) == 8
        else {"mean": None, "ci95": None, "complete_photos": len(primary), "planned_photos": 8},
        "interpretation": (
            "Training-only exploratory feasibility; "
            "annotation-negative is not proof of undamaged lamps. "
            "Missing/failed/unavailable cells retain planned denominators; "
            "no full-cohort estimate when incomplete."
        ),
    }


def audit(run: Path, dataset_root: Path) -> dict[str, Any]:
    """Rebuild states, quantization, scopes, labels and scores without model inference."""
    protocol = json.loads((run / "protocol.json").read_text())
    prep = run / "prepared"
    if sha256_file(prep / "manifest.json") != protocol["prepared_manifest_sha256"]:
        raise ValueError("prepared run lineage differs")
    prototype, cohort, lineage = prepared_material(prep, prep / "config.json")
    if (
        protocol["config"] != json.loads((prep / "config.json").read_text())
        or protocol["prompts"] != PROMPTS
        or protocol["decoding"] != DECODING
    ):
        raise ValueError("run configuration/prompt/decoding differs")
    repo = Path(__file__).resolve().parents[2]
    producer = protocol["code"]["git_commit"]
    tree = (
        subprocess.check_output(
            ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", producer, "src/vlm_jspace"]
        )
        .decode()
        .splitlines()
    )
    expected_modules = {p.removeprefix("src/vlm_jspace/") for p in tree if p.endswith(".py")}
    lock = subprocess.check_output(["git", "-C", str(repo), "show", f"{producer}:uv.lock"])
    if (
        protocol["code"]["git_dirty"] is not False
        or set(protocol["source_modules"]) != expected_modules
        or hashlib.sha256(lock).hexdigest() != protocol["code"]["dependency_lock_hash"]
    ):
        raise ValueError("producer inventory/lock is incomplete or dirty")
    for module, digest in protocol["source_modules"].items():
        if Path(module).is_absolute() or ".." in Path(module).parts:
            raise ValueError("unsafe producer path")
        raw = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo),
                "show",
                f"{protocol['code']['git_commit']}:src/vlm_jspace/{module}",
            ]
        )
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("producer source hash differs")
    if json.loads((run / "checkpoint.json").read_text()) != lineage["checkpoint"]:
        raise ValueError("model checkpoint lineage differs")
    split = load_cardd_split(dataset_root, "train")
    if split.annotation_sha256 != lineage["train_annotation_sha256"]:
        raise ValueError("training annotations changed")
    annotations = {a.identity: a for a in split.images}
    expected = [
        a.identity for a in select_cohort(split.images, set(lineage["excluded_original_images"]))
    ]
    if expected != [r["base_image_id"] for r in cohort["photographs"]]:
        raise ValueError("independent deterministic cohort replay differs")
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        PINNED_QWEN_7B.model_id, revision=PINNED_QWEN_7B.model_revision, local_files_only=True
    )
    processor = load_qwen_processor(PINNED_QWEN_7B)
    random = load_artifact(prep / "controls.pt")
    qa = json.loads((run / "engineering.json").read_text())
    qa_rows = [json.loads(p.read_text()) for p in (run / "engineering/cells").glob("*.json")]
    qa_lookup = {(r["prompt_id"], r["condition"]): r for r in qa_rows}
    if (
        qa.get("passed") is not True
        or qa.get("measured_cells") != 18
        or len(qa_rows) != 16
        or len(qa_lookup) != 16
    ):
        raise ValueError("engineering gate inventory incomplete")
    for prompt in PROMPTS:
        base_qa = qa_lookup[prompt, "baseline"]
        for condition in (*CONDITIONS[1:], "zero", "native_copy"):
            row = qa_lookup[prompt, condition]
            if row["status"] != "completed":
                raise ValueError("engineering condition failed/unavailable")
            traces(row, float(row["application"].get("applied_bf16_edit_norm", 0)))
            if condition in ("sham", "zero", "native_copy"):
                parity_check(base_qa, row, 1e-5)
        logits = load_artifact(run / "engineering/final-logits" / (prompt + ".pt"))
        if float((logits["reference"] - logits["changed"]).abs().max()) > 1e-5:
            raise ValueError("saved final-block logit sanity differs")
    rows = [json.loads(p.read_text()) for p in (run / "cells").glob("*.json")]
    aggregate(rows, cohort)
    lookup = {tuple(r["cell_key"]): r for r in rows}
    calls, edits = 0, 0
    for entry in cohort["photographs"]:
        annotation = annotations[entry["base_image_id"]]
        path = dataset_root / annotation.relative_path
        if sha256_file(path) != entry["image_sha256"] or list(annotation.labels) != entry["labels"]:
            raise ValueError("evaluation photo/annotation bytes differ")
        for prompt in PROMPTS:
            pair = [entry["base_image_id"], prompt]
            inputs_path = run / "inputs" / (stable_hash(pair) + ".pt")
            if not inputs_path.exists():
                if any(
                    lookup.get((*pair, c), {}).get("status") in ("completed", "unavailable")
                    for c in CONDITIONS
                ):
                    raise ValueError("measured cell lacks saved processor input/state")
                continue
            inputs = load_artifact(inputs_path)
            with Image.open(path) as image:
                prepared = prepare_qwen_input(
                    processor, config, PROMPTS[prompt], image=image.convert("RGB")
                )
            saved_fields = {k.removeprefix("input__") for k in inputs if k.startswith("input__")}
            if saved_fields != set(prepared.model_inputs):
                raise ValueError("processor tensor inventory differs")
            for key, value in prepared.model_inputs.items():
                saved_value = inputs["input__" + key]
                if value.dtype != saved_value.dtype or not torch.equal(value.cpu(), saved_value):
                    raise ValueError("processor input replay differs")
            positions = prepared.positions.image[0].nonzero(as_tuple=True)[0].tolist()
            prefix = prepared.model_inputs["input_ids"].shape[1]
            if (
                positions != inputs["positions"]
                or inputs["baseline_state"].dtype != torch.bfloat16
                or inputs["baseline_state"].shape != (prefix, 3584)
                or inputs["prefix_length"] != prefix
            ):
                raise ValueError("saved image scope/native dtype differs")
            baseline = lookup.get((*pair, "baseline"))
            for condition in CONDITIONS:
                r = lookup.get((*pair, condition))
                if r is None or r["status"] == "failed":
                    continue
                if (
                    [r["base_image_id"], r["prompt_id"], r["condition"]] != r["cell_key"]
                    or r["stratum"] != entry["stratum"]
                    or r["true_labels"] != entry["labels"]
                    or r["input_artifact_sha256"] != sha256_file(inputs_path)
                    or r["site"]["positions"] != positions
                    or r["site"]["prefix_length"] != len(inputs["baseline_state"])
                ):
                    raise ValueError("cell input/scope differs")
                norm = 0.0
                if condition not in ("baseline", "sham"):
                    app = r["application"]
                    artifact = run / "edits" / (stable_hash(r["cell_key"]) + ".pt")
                    if sha256_file(artifact) != app["artifact_sha256"]:
                        raise ValueError("applied edit artifact changed")
                    saved = load_artifact(artifact)
                    direction = (
                        prototype["direction"] if condition == "prototype" else random[condition]
                    )
                    edit = direction.double().expand(len(positions), -1)
                    _, replay = replay_bf16(
                        inputs["baseline_state"],
                        positions,
                        edit,
                        saved["applied_rows"],
                        app["scale"],
                        app["norm_target"],
                    )
                    if (
                        replay["source_sha256"] != app["source_sha256"]
                        or abs(replay["applied_bf16_edit_norm"] - app["applied_bf16_edit_norm"])
                        > 1e-5
                    ):
                        raise ValueError("actual BF16 edit replay differs")
                    norm = replay["applied_bf16_edit_norm"]
                    primary = lookup.get((*pair, "prototype"))
                    if primary is None:
                        raise ValueError("missing prototype norm reference")
                    target = (
                        prototype["training_norm_per_token"] * math.sqrt(len(positions))
                        if condition == "prototype"
                        else primary["application"]["applied_bf16_edit_norm"]
                    )
                    if abs(target - app["norm_target"]) > 1e-5:
                        raise ValueError("frozen magnitude/control norm target differs")
                    if r["status"] == "unavailable":
                        if replay["norm_match_valid"]:
                            raise ValueError("feasible match mislabeled unavailable")
                        continue
                    if not replay["norm_match_valid"]:
                        raise ValueError("unmatched control was measured")
                    edits += 1
                if r["status"] != "completed":
                    raise ValueError("unknown cell status")
                g = r["generation"]
                decoded = cast(Any, processor).tokenizer.decode(
                    g["generated_token_ids"], skip_special_tokens=True
                )
                labels, valid, error = parse_prediction(decoded)
                if decoded != g["generated_text"] or (labels, valid, error) != (
                    g["predicted_labels"],
                    g["parse_success"],
                    g["parse_error"],
                ):
                    raise ValueError("generated answer replay differs")
                if r["prepared_input_sha256"] != prepared_input_hash(prepared):
                    raise ValueError("input hash differs")
                for name, text in candidates(entry["labels"]).items():
                    score = r["scores"][name]
                    if (
                        score["text"] != text
                        or score["token_ids"]
                        != cast(Any, processor).tokenizer.encode(text, add_special_tokens=False)
                        or len(score["token_ids"]) != len(score["token_log_likelihoods"])
                        or not math.isfinite(score["log_likelihood"])
                        or any(not math.isfinite(v) for v in score["token_log_likelihoods"])
                        or abs(
                            float(
                                torch.tensor(
                                    score["token_log_likelihoods"], dtype=torch.float32
                                ).sum()
                            )
                            - score["log_likelihood"]
                        )
                        > 1e-5
                    ):
                        raise ValueError("complete-answer score accounting differs")
                if (
                    not math.isfinite(r["margin"])
                    or abs(
                        r["margin"]
                        - (
                            r["scores"]["with_lamp"]["log_likelihood"]
                            - r["scores"]["without_lamp"]["log_likelihood"]
                        )
                    )
                    > 1e-5
                ):
                    raise ValueError("target margin differs")
                if condition != "baseline":
                    calls += traces(r, norm)
                if condition == "sham" and baseline and baseline["status"] == "completed":
                    parity_check(baseline, r, 1e-5)
    return {
        "independent_replay_passed": True,
        "edits_reconstructed": edits,
        "protected_hook_calls_checked": calls,
        "test_data_accessed": False,
        "new_model_inference": False,
    }


def render(result: Mapping[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, stratum in zip(axes, ("positive", "negative"), strict=True):
        subset = [r for r in result["table"] if r["stratum"] == stratum]
        for i, r in enumerate(subset):
            v = r["lamp_reporting"]["mean"]
            if v is None:
                ax.text(i, 0.05, "NA", ha="center")
            else:
                ax.bar(i, v, color="#087f8c" if r["condition"] == "prototype" else "#536574")
                lo, hi = r["lamp_reporting"]["ci95"]
                ax.errorbar(
                    i,
                    v,
                    yerr=[[max(0, v - lo)], [max(0, hi - v)]],
                    fmt="none",
                    color="black",
                    capsize=3,
                )
                ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
        ax.set(
            title=f"Annotation-lamp-{stratum}: 8 photos",
            ylabel="Photo-averaged lamp reporting",
            ylim=(0, 1.15),
        )
        ax.set_xticks(range(6), [r["condition"] for r in subset], rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(output / "lamp-reporting.png", dpi=180)
    fig.savefig(output / "lamp-reporting.svg")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "dataset-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("report output must be a new directory")
    verified = audit(args.run, args.dataset_root)
    cohort = json.loads((args.run / "prepared/cohort.json").read_text())
    rows = [json.loads(p.read_text()) for p in (args.run / "cells").glob("*.json")]
    result = {
        "study": "experiment-a7-donor-independent-v1-h100",
        **aggregate(rows, cohort),
        "audit": verified,
    }
    if (args.run / "completed.json").exists() and result["status_counts"].get("missing", 0):
        raise ValueError("completed run has missing cells")
    args.output.mkdir(parents=True)
    atomic_write_json(args.output / "aggregate.json", result)
    render(result, args.output)
    print(json.dumps({"audit": verified, "status_counts": result["status_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
