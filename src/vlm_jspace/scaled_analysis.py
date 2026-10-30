"""A8 retrospective analysis of saved A5/A6 tensors and 810-image validation evidence."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

import torch

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .compact import metrics, project, reconstruct
from .compact_diagnostic import summarize
from .compact_report import load_artifact
from .data.manifest import _inside_git_worktree
from .experiments import REVISION
from .scaled_solvers import orthogonal_least_squares, support_geometry
from .scaled_study import precision_plan


def distribution(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "range": None}
    v = torch.tensor(values, dtype=torch.float64)
    return {
        "n": len(values),
        "mean": mean(values),
        "median": median(values),
        "range": [min(values), max(values)],
        "quartiles": torch.quantile(v, torch.tensor([0.25, 0.75], dtype=torch.float64)).tolist(),
    }


def validation(records: Path, matrix: Path) -> dict[str, Any]:
    rows = json.loads(records.read_text())
    rows = [
        r
        for r in rows
        if r.get("split") == "validation"
        and r.get("experiment_stage") == "baseline"
        and r.get("condition") == "original"
    ]
    if len(rows) != 1620 or len({r["base_image_id"] for r in rows}) != 810:
        raise ValueError("exact prior 810-image/two-prompt validation required")
    if any(r["model_revision"] != REVISION for r in rows):
        raise ValueError("incompatible historical validation checkpoint")
    table = []
    labels = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
    for prompt in sorted({r["prompt_id"] for r in rows}):
        subset = [r for r in rows if r["prompt_id"] == prompt]
        if len({r["base_image_id"] for r in subset}) != 810:
            raise ValueError("validation duplicate/missing photo")
        for label in labels:
            positive = [r for r in subset if label in r["true_labels"]]
            negative = [r for r in subset if label not in r["true_labels"]]
            table.append(
                {
                    "prompt": prompt,
                    "class": label,
                    "positive_photos": len(positive),
                    "negative_photos": len(negative),
                    "generated_recall": mean(
                        float(r["parse_success"] and label in r["predicted_labels"])
                        for r in positive
                    ),
                    "annotation_negative_reporting": mean(
                        float(r["parse_success"] and label in r["predicted_labels"])
                        for r in negative
                    ),
                    "omitted_positive_photos": sum(
                        not r["parse_success"] or label not in r["predicted_labels"]
                        for r in positive
                    ),
                }
            )
    with matrix.open(newline="") as stream:
        readouts = list(csv.DictReader(stream))
    if len(readouts) != 48:
        raise ValueError("fixed historical six-class/eight-layer matrix differs")
    return {
        "photos": 810,
        "behavior_assessments": 1620,
        "table": table,
        "fixed_readout_class_layer_rows": readouts,
        "records_sha256": sha256_file(records),
        "readout_matrix_sha256": sha256_file(matrix),
        "native_activation_replay_performed": False,
        "limitation": (
            "Available per-photo behavior and published readout aggregates; native validation "
            "activation files are not present locally. These are previous development data, "
            "not 810 causal interventions or independent confirmation."
        ),
    }


def context_diagnostics(root: Path, contexts: list[torch.Tensor]) -> dict[str, Any]:
    """Existing matrices only; fixed original mean-J25 supports, no selected-context winner."""
    keys = json.loads((root / "fit-contexts.json").read_text())["keys"]
    reference = load_artifact(root / "transport.pt")["matrix"].double()
    ordinary = load_artifact(root / "dictionaries/ordinary.pt")["dictionary"]
    cells = [json.loads(p.read_text()) for p in (root / "cells").glob("*.json")]
    selected = json.loads((root / "selected.json").read_text())["pairs"]
    fixed_support_rows = []
    for pair in selected:
        identity, prompt = pair["base_image_id"], pair["prompt_id"]
        cell = next(
            r
            for r in cells
            if r.get("method") == "jspace"
            and r.get("k") == 25
            and r["base_image_id"] == identity
            and r["prompt_id"] == prompt
        )
        payload = load_artifact(root / "components" / (stable_hash(cell["cell_key"]) + ".pt"))
        native = load_artifact(root / "states" / (stable_hash([identity, prompt, 0]) + ".pt"))
        pos = pair["mapping"]["positions"]["lamp_region"]
        delta = native["clean"][0][pos].double() - native["corrupted"][0][pos].double()
        atoms = ordinary[payload["indices"]].double()
        for index, matrix in enumerate([*contexts, reference]):
            vectors = atoms @ matrix
            vectors /= vectors.norm(dim=1, keepdim=True)
            coeff = torch.linalg.lstsq(vectors.T, delta.T, rcond=1e-6, driver="gelsd").solution.T
            fixed_support_rows.append(
                {
                    "base_image_id": identity,
                    "context": index,
                    "error": float((delta - coeff @ vectors).norm() / delta.norm()),
                }
            )
    return {
        "context_to_saved_mean_cosine": [
            float((a * reference).sum() / (a.norm() * reference.norm())) for a in contexts
        ],
        "prompt_context_counts": {
            prompt: sum(k[1] == prompt for k in keys) for prompt in sorted({k[1] for k in keys})
        },
        "fixed_original_j25_support_error": [
            {
                "context": i,
                "photo_weighted_error": distribution(
                    [
                        mean(
                            r["error"]
                            for r in fixed_support_rows
                            if r["context"] == i and r["base_image_id"] == identity
                        )
                        for identity in sorted({p["base_image_id"] for p in selected})
                    ]
                ),
            }
            for i in range(5)
        ],
        "interpretation": (
            "post-hoc fixed mean-J supports; context4 is saved mean; "
            "no solver refit or independent context selection evidence"
        ),
    }


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    if any(
        _inside_git_worktree(p.resolve())
        for p in [args.a6_run, args.a5_run, args.validation_records, args.output]
    ):
        raise ValueError("private retrospective material must remain outside Git")
    if args.output.exists():
        raise ValueError("use a new retrospective output directory")
    torch.set_num_threads(4)
    started = time.perf_counter()
    args.output.mkdir(parents=True)
    protocol = json.loads((args.a6_run / "protocol.json").read_text())
    if protocol["code"]["git_commit"] != "80e03972bd57f545c80d81b65965bb0d1d5dc440":
        raise ValueError("verified A6 full-J producer required")
    selected = json.loads((args.a6_run / "selected.json").read_text())
    cells = [json.loads(f.read_text()) for f in (args.a6_run / "cells").glob("*.json")]
    if len(cells) != 290 or any(r["status"] != "completed" for r in cells):
        raise ValueError("complete audited 290-cell A6 source required")
    saved = {
        (r.get("base_image_id"), r.get("prompt_id"), r.get("method"), r.get("k")): r for r in cells
    }
    dictionary = load_artifact(args.a6_run / "dictionaries/jspace.pt")["dictionary"]
    basis = load_artifact(args.a6_run / "basis.pt")["vectors"]
    private = []
    for i, pair in enumerate(selected["pairs"]):
        native = load_artifact(
            args.a6_run
            / "states"
            / (stable_hash([pair["base_image_id"], pair["prompt_id"], 0]) + ".pt")
        )
        positions = pair["mapping"]["positions"]["lamp_region"]
        target = native["clean"][0][positions].double() - native["corrupted"][0][positions].double()
        begin = time.perf_counter()
        alternative = orthogonal_least_squares(target, dictionary)
        for k, payload in alternative.items():
            old = saved[pair["base_image_id"], pair["prompt_id"], "jspace", k]
            old_payload = load_artifact(
                args.a6_run / "components" / (stable_hash(old["cell_key"]) + ".pt")
            )
            original_error = old["component"]["relative_error"]
            quality = metrics(
                target, reconstruct(payload), payload["vectors"], payload["coefficients"]
            )
            private.append(
                {
                    "base_image_id": pair["base_image_id"],
                    "prompt_id": pair["prompt_id"],
                    "k": k,
                    "omp_error": original_error,
                    "ols_error": quality["relative_error"],
                    "error_improvement": original_error - quality["relative_error"],
                    "ols_cosine": quality["cosine"],
                    "ols_squared_magnitude": quality["retained_energy"],
                    "selected_indices": payload["indices"],
                    "omp_indices": old_payload["indices"],
                    "omp_geometry": support_geometry(old_payload, basis),
                    "ols_geometry": support_geometry(payload, basis),
                    "geometry_only_no_new_generation": True,
                }
            )
        atomic_write_json(args.output / "private-comparison.json", {"rows": private})
        print(
            json.dumps(
                {
                    "retrospective_pairs_completed": i + 1,
                    "pairs_planned": len(selected["pairs"]),
                    "last_pair_seconds": time.perf_counter() - begin,
                }
            ),
            flush=True,
        )
    comparisons = []
    for k in [10, 25]:
        values = [r for r in private if r["k"] == k]
        photos = {r["base_image_id"] for r in values}
        item: dict[str, Any] = {"k": k, "photos": len(photos), "prompt_pairs": len(values)}
        for field in [
            "omp_error",
            "ols_error",
            "error_improvement",
            "ols_cosine",
            "ols_squared_magnitude",
        ]:
            item[field] = distribution(
                [
                    mean(r[field] for r in values if r["base_image_id"] == identity)
                    for identity in photos
                ]
            )
        for method in ["omp", "ols"]:
            item[method + "_support_condition_number"] = distribution(
                [
                    mean(
                        r[method + "_geometry"]["condition_number"]
                        for r in values
                        if r["base_image_id"] == identity
                    )
                    for identity in photos
                ]
            )
            item[method + "_maximum_atom_coherence"] = distribution(
                [
                    mean(
                        r[method + "_geometry"]["maximum_atom_coherence"]
                        for r in values
                        if r["base_image_id"] == identity
                    )
                    for identity in photos
                ]
            )
        overlaps = []
        for a in range(len(values)):
            for b in range(a):
                if values[a]["base_image_id"] == values[b]["base_image_id"]:
                    continue
                x, y = set(values[a]["selected_indices"]), set(values[b]["selected_indices"])
                overlaps.append(len(x & y) / len(x | y) if x | y else 0)
        item["ols_between_photo_support_jaccard_descriptive"] = distribution(overlaps)
        comparisons.append(item)
    # Reuse saved native A5 states; fitting and development stay explicitly separate.
    source = json.loads((args.a6_run / "training-source.json").read_text())
    a5 = json.loads((args.a5_run / "selected.json").read_text())
    a5_rows = []
    for pair in a5["pairs"]:
        native = load_artifact(
            args.a5_run
            / "states"
            / (stable_hash([pair["base_image_id"], pair["prompt_id"], 0]) + ".pt")
        )
        pos = pair["mapping"]["positions"]["lamp_region"]
        target = native["clean"][0][pos].double() - native["corrupted"][0][pos].double()
        payload = project(target, basis, 25)
        a5_rows.append(
            {
                "base_image_id": pair["base_image_id"],
                "role": "fit"
                if pair["base_image_id"] in source["partition"]["fit"]
                else "development",
                "error": metrics(
                    target, reconstruct(payload), payload["vectors"], payload["coefficients"]
                )["relative_error"],
            }
        )
    a5_summary = []
    for role in ["fit", "development"]:
        values = [r for r in a5_rows if r["role"] == role]
        photos = {r["base_image_id"] for r in values}
        a5_summary.append(
            {
                "role": role,
                "photos": len(photos),
                "prompt_pairs": len(values),
                "svd25_error": distribution(
                    [
                        mean(r["error"] for r in values if r["base_image_id"] == identity)
                        for identity in photos
                    ]
                ),
            }
        )
    contexts = [
        load_artifact(args.a6_run / "transport-contexts" / f"{i}.pt")["matrix"].double()
        for i in range(4)
    ]
    spectra = []
    matrices = [*contexts, load_artifact(args.a6_run / "transport.pt")["matrix"].double()]
    for i, matrix in enumerate(matrices):
        singular = torch.linalg.svdvals(matrix)
        spectra.append(
            {
                "context": str(i) if i < 4 else "equal_prompt_mean",
                "singular_values": singular.tolist(),
                "condition_number": float(singular.max() / singular.min())
                if float(singular.min())
                else None,
                "rank_at_relative_1e6": int((singular > singular.max() * 1e-6).sum()),
            }
        )
        print(json.dumps({"context_spectra_completed": i + 1}), flush=True)
    result = {
        "study": "experiment-a8-v2-retrospective",
        "source_a6_protocol_sha256": sha256_file(args.a6_run / "protocol.json"),
        "source_a5_selection_sha256": sha256_file(args.a5_run / "selected.json"),
        "historical_validation": validation(args.validation_records, args.readout_matrix),
        "a6_original_geometry_and_recovery": summarize(cells),
        "a6_ols_comparison": comparisons,
        "a5_svd25_by_original_role": a5_summary,
        "transport_spectra": spectra,
        "context_diagnostics": context_diagnostics(args.a6_run, contexts),
        "context_pairwise_cosine": [
            [float((a * b).sum() / (a.norm() * b.norm())) for b in contexts] for a in contexts
        ],
        "distinct_fitting_photos": len(
            {r[0] for r in json.loads((args.a6_run / "fit-contexts.json").read_text())["keys"]}
        ),
        "precision_plan": precision_plan(),
        "new_model_inference": False,
        "new_jacobian_fitting": False,
        "new_behavioral_evidence_for_ols": False,
        "test_data_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": (
            "Post-hoc A6/development analysis; no causal explanation is identified. "
            "OLS changes sparse selection, not transport. New independent causal-photo "
            "comparisons are required."
        ),
    }
    atomic_write_json(args.output / "aggregate.json", result)
    render(result, args.output)
    return result


def render(result: Mapping[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    table = result["a6_original_geometry_and_recovery"]
    for method in ["svd", "jspace", "ordinary"]:
        rows = [r for r in table if r["method"] == method]
        axes[0].plot([r["k"] for r in rows], [r["error"] for r in rows], marker="o", label=method)
    ols = result["a6_ols_comparison"]
    axes[0].plot(
        [r["k"] for r in ols],
        [r["ols_error"]["mean"] for r in ols],
        marker="s",
        label="J OLS (no new generation)",
    )
    axes[0].set(
        xlabel="Components K",
        ylabel="Photo-mean relative L2 error",
        title="A6: 8 photos / 10 prompt pairs",
    )
    axes[0].legend(fontsize=8)
    for row in result["transport_spectra"]:
        axes[1].semilogy(
            range(1, len(row["singular_values"]) + 1), row["singular_values"], label=row["context"]
        )
    axes[1].set(
        xlabel="Singular-value index",
        ylabel="Transport singular value",
        title="4 contexts / 3 photos plus mean",
    )
    axes[1].legend(fontsize=7)
    readouts = result["historical_validation"]["fixed_readout_class_layer_rows"]
    for label in sorted({r["class_name"] for r in readouts}):
        rows = [r for r in readouts if r["class_name"] == label]
        axes[2].plot(
            [int(r["layer"]) for r in rows],
            [float(r["jacobian_minus_ordinary_auroc"]) for r in rows],
            label=label,
        )
    axes[2].axhline(0, color="black", lw=0.7)
    axes[2].set(
        xlabel="Source layer (historical text J100)",
        ylabel="J minus ordinary AUROC",
        title="810 prior validation photos",
    )
    axes[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output / "retrospective.png", dpi=180)
    fig.savefig(output / "retrospective.svg")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["a6-run", "a5-run", "validation-records", "readout-matrix", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    analyze(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
