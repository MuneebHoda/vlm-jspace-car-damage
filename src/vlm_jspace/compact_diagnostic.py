"""CPU-only, aggregate diagnostics of the completed A6 follow-up; no model loading."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .compact_report import load_artifact
from .followup_sparse import tensor_material_sha256


def grouped_mean(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["base_image_id"]].append(float(row[field]))
    if not groups:
        raise ValueError("nonempty photo groups required")
    return mean(mean(values) for values in groups.values())


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for method in ("svd", "jspace", "ordinary"):
        for k in (1, 5, 10, 25):
            values = []
            for r in rows:
                if r.get("method") != method or r.get("k") != k or r["status"] != "completed":
                    continue
                c, a = r["component"], r["application"]
                values.append(
                    {
                        "base_image_id": r["base_image_id"],
                        "error": a["applied_relative_error"],
                        "cosine": a["applied_cosine"],
                        "squared_magnitude_ratio": a["applied_retained_energy"],
                        "norm": a["applied_bf16_edit_norm"],
                        "rounding_relative_to_edit": a["bf16_rounding_l2"]
                        / c["reconstructed_norm"],
                        "absolute_error_change_after_bf16": abs(
                            a["applied_relative_error"] - c["relative_error"]
                        ),
                        "absolute_cosine_change_after_bf16": abs(a["applied_cosine"] - c["cosine"]),
                        "applied_rank": a["applied_matrix_rank"],
                        "recovery": float(r["lamp_reported"]),
                    }
                )
            table.append(
                {
                    "method": method,
                    "k": k,
                    "pairs": len(values),
                    "photos": len({v["base_image_id"] for v in values}),
                    **{f: grouped_mean(values, f) for f in values[0] if f != "base_image_id"},
                }
            )
    return table


def build(run: Path, tokenizer_json: Path, output: Path) -> dict[str, Any]:
    from tokenizers import Tokenizer

    if output.exists():
        raise ValueError("diagnostic output must be a new directory")
    torch.set_num_threads(4)
    rows = [json.loads(p.read_text()) for p in (run / "cells").glob("*.json")]
    if len(rows) != 290 or any(r["status"] != "completed" for r in rows):
        raise ValueError("complete 290-cell A6 follow-up required")
    protocol = json.loads((run / "protocol.json").read_text())
    if protocol["code"]["git_commit"] != "80e03972bd57f545c80d81b65965bb0d1d5dc440":
        raise ValueError("unexpected A6 producer")
    dictionary = torch.load(
        run / "dictionaries/jspace.pt", map_location="cpu", mmap=True, weights_only=True
    )
    manifest = json.loads((run / "dictionaries.json").read_text())
    if (
        tensor_material_sha256(dictionary["eligible_ids"])
        != manifest["dictionaries"]["jspace"]["eligible_ids_material_sha256"]
    ):
        raise ValueError("eligible vocabulary differs")
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    counts: Counter[int] = Counter()
    photo_support: dict[int, set[str]] = defaultdict(set)
    coefficients: dict[int, float] = defaultdict(float)
    for r in rows:
        if r.get("method") != "jspace" or r.get("k") != 25:
            continue
        path = run / "components" / (stable_hash(r["cell_key"]) + ".pt")
        if sha256_file(path) != r["application"]["component_artifact_sha256"]:
            raise ValueError("selected-component artifact differs")
        payload = load_artifact(path)
        indices = payload["indices"]
        if not torch.equal(payload["vectors"].float(), dictionary["dictionary"][indices]):
            raise ValueError("selected vectors differ from saved dictionary")
        for index, weight in zip(
            indices, payload["coefficients"].abs().mean(dim=0).tolist(), strict=True
        ):
            token = int(dictionary["eligible_ids"][index])
            counts[token] += 1
            photo_support[token].add(r["base_image_id"])
            coefficients[token] += weight
    vocabulary = [
        {
            "token_id": t,
            "decoded_piece": tokenizer.decode([t]),
            "selected_pairs": n,
            "selected_photos": len(photo_support[t]),
            "sum_mean_absolute_coefficients": coefficients[t],
        }
        for t, n in counts.most_common()
    ]
    contexts = [
        load_artifact(run / "transport-contexts" / f"{i}.pt")["matrix"].double() for i in range(4)
    ]
    # Replay the producer's ordered float32 accumulation without relaxing its equality check.
    replay = torch.zeros_like(contexts[0], dtype=torch.float32)
    for context in contexts:
        replay += context.float() / 4
    average = replay.double()
    saved = load_artifact(run / "transport.pt")["matrix"]
    if not torch.equal(replay, saved):
        raise ValueError("four-context mean differs")
    fit = json.loads((run / "fit-contexts.json").read_text())
    context_summary = {
        "contexts": 4,
        "distinct_fitting_photographs": len({x[0] for x in fit["keys"]}),
        "relative_frobenius_distance_to_mean": [
            float((x - average).norm() / average.norm()) for x in contexts
        ],
        "pairwise_frobenius_cosine": [
            [float((x * y).sum() / (x.norm() * y.norm())) for y in contexts] for x in contexts
        ],
    }
    table = summarize(rows)
    result = {
        "study": "experiment-a6-diagnostics-v1",
        "scientific_status": "exploratory_saved_data_analysis",
        "source_producer": protocol["code"]["git_commit"],
        "source_protocol_sha256": sha256_file(run / "protocol.json"),
        "source_dictionary_manifest_sha256": sha256_file(run / "dictionaries.json"),
        "tokenizer_sha256": sha256_file(tokenizer_json),
        "table": table,
        "jspace_k25_token_distribution": vocabulary,
        "context_diagnostics": context_summary,
        "new_model_inference": False,
        "new_fitting": False,
        "test_data_accessed": False,
        "interpretation": [
            "Poor reconstruction/low alignment are compatible with failure, "
            "not an identified causal explanation.",
            "Four contexts cover three photographs; context dependence is descriptive, "
            "not a transfer intervention.",
            "Vocabulary labels and signed support are candidate descriptions, "
            "not validated concepts.",
            "Squared edit magnitude is not semantic information; "
            "random controls match magnitude by design.",
            "SVD error decreases from K10 to K25 while recovery decreases; "
            "geometry alone is insufficient.",
            "No gain/site/sign/context sweep was run. New contexts, layers and prompts "
            "require separate experiments.",
        ],
    }
    output.mkdir(parents=True)
    atomic_write_json(output / "aggregate.json", result)
    render(table, output)
    return result


def render(table: Sequence[Mapping[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for method, color in [("svd", "#087f8c"), ("jspace", "#bf652f"), ("ordinary", "#536574")]:
        subset = [r for r in table if r["method"] == method]
        for ax, field, title in zip(
            axes,
            ["error", "cosine", "recovery"],
            [
                "Applied relative L2 error",
                "Cosine with original difference",
                "Photo-averaged lamp recovery",
            ],
            strict=True,
        ):
            ax.plot(
                [r["k"] for r in subset],
                [r[field] for r in subset],
                "o-",
                label=method,
                color=color,
            )
            ax.set(xlabel="Shared component budget K", ylabel=title)
            ax.set_xticks([1, 5, 10, 25])
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.2)
    axes[2].axhline(0.875, color="black", linestyle="--", label="native copy")
    axes[0].legend()
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(output / "geometry-and-recovery.png", dpi=180)
    fig.savefig(output / "geometry-and-recovery.svg")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a6-run", "tokenizer-json", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.a6_run, args.tokenizer_json, args.output)
    print(json.dumps({"study": result["study"], "groups": len(result["table"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
