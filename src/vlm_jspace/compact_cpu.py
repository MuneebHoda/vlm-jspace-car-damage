"""A6 CPU replay: disjoint SVD reconstruction of saved real A5 states, no inference."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from statistics import mean, median
from typing import Any

import torch

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .compact import BUDGETS, fit_reusable, fit_svd, metrics, project, random_basis, reconstruct
from .compact_data import load_deltas, prepare_source, save_numerical
from .data.manifest import _inside_git_worktree


def run(args: argparse.Namespace) -> dict[str, Any]:
    os.umask(0o077)
    if _inside_git_worktree(args.output.resolve()) or args.output.exists():
        raise ValueError("CPU replay needs a new private directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    started = time.perf_counter()
    source = prepare_source(
        args.a5_run, args.a5_archive, args.a5_report, args.output / "source.json"
    )
    train = load_deltas(args.a5_run, source, "fit")
    basis = fit_svd(train)
    save_numerical(
        args.output / "svd.pt",
        {
            "vectors": basis,
            "fit_images": source["partition"]["fit"],
            "seed": 17,
            "algorithm": "equal-photo uncentered randomized SVD; q=33,niter=4",
        },
    )
    save_numerical(args.output / "reusable-training-prototype.pt", fit_reusable(train, basis))
    development = load_deltas(args.a5_run, source, "development")
    rows = []
    for identity, deltas in development.items():
        for prompt_index, delta in enumerate(deltas):
            for k in BUDGETS:
                for method, vectors in [
                    ("svd", basis),
                    (
                        "random_unscaled",
                        random_basis(
                            delta.shape[1],
                            min(k, len(basis)),
                            int(stable_hash([17, identity, prompt_index, k])[:12], 16),
                        ),
                    ),
                ]:
                    payload = project(delta, vectors, k)
                    rows.append(
                        {
                            "base_image_id": identity,
                            "prompt_index": prompt_index,
                            "method": method,
                            "k": k,
                            **metrics(
                                delta,
                                reconstruct(payload),
                                payload["vectors"],
                                payload["coefficients"],
                            ),
                        }
                    )
    atomic_write_json(args.output / "private-reconstruction-rows.json", {"rows": rows})
    table = []
    for method in ("svd", "random_unscaled"):
        for k in BUDGETS:
            subset = [r for r in rows if r["method"] == method and r["k"] == k]
            item: dict[str, Any] = {
                "method": method,
                "k": k,
                "photographs": len(development),
                "prompt_pairs": len(subset),
            }
            for field in ("relative_error", "cosine", "retained_energy", "effective_span_rank"):
                values = [
                    mean(
                        r[field]
                        for r in subset
                        if r["base_image_id"] == identity and r[field] is not None
                    )
                    for identity in development
                ]
                item[field] = {"mean": mean(values), "median": median(values)}
            table.append(item)
    result = {
        "study": "experiment-a6-cpu-replay-v1",
        "fit_photographs": len(train),
        "development_photographs": len(development),
        "prior_exposed_photographs": len(source["excluded_original_images"]),
        "source_file_sha256": sha256_file(args.output / "source.json"),
        "source_content_sha256": stable_hash(source),
        "site": source["site"],
        "cpu_seconds": time.perf_counter() - started,
        "new_model_inference": False,
        "new_gpu_reservation": False,
        "test_images_accessed": 0,
        "behavioral_success_claim": False,
        "table": table,
        "jspace": "blocked_pending_real_block0_feasibility_and_complete_fit",
        "ordinary": "implemented_pending_same_checkpoint_dictionary_construction",
    }
    atomic_write_json(args.output / "aggregate.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a5-run", "a5-archive", "a5-report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({k: v for k, v in result.items() if k != "table"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
