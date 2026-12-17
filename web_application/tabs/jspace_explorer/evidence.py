"""Read only the replay export and published evidence for J-Space Studio."""

from __future__ import annotations

import csv
import json
import os
from functools import cache
from pathlib import Path
from typing import Any

from vlm_jspace.artifacts import sha256_file
from vlm_jspace.checkpoints import PINNED_QWEN_7B

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "web_application/experiment_results"
LOCAL_REPLAY = ROOT / "runs/jspace-studio/replay.json"
REVISION = PINNED_QWEN_7B.model_revision
DICTIONARY_SHA256 = "cc5350bf101fe89ae4c39178b8fb046af3c71d856bba721665062c3c425eccc1"
DICTIONARY_SHAPE = (151651, 3584)
METHODS = {
    "native": "Native copy",
    "svd_k25": "SVD",
    "jspace_omp_k25": "J-Space OMP",
    "jspace_ols_k25": "J-Space OLS",
    "random_k25": "Random control",
}
CONTROLS = ("clean", "target_gray", "control_gray", "brightness", "blur")
READOUT_SOURCE = RESULTS / "h100-2026-10-02"
A8_SOURCE = RESULTS / "experiment-a8-v2"
A10_SOURCE = RESULTS / "experiment-a10-remainder-v1/cpu-analysis-recovery-2026-11-27"
A11_SOURCE = RESULTS / "experiment-a11-spatial-selectivity-v2"
A12_SOURCE = RESULTS / "experiment-a12-exploratory"


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


@cache
def concepts() -> dict[str, Any]:
    return read_json(READOUT_SOURCE / "concept-spec.json")["concepts"]


@cache
def published() -> dict[str, Any]:
    evaluation = read_json(A8_SOURCE / "evaluation.json")
    details = read_json(A8_SOURCE / "behavior-details.json")
    behavior = {row["condition"]: row for row in details["conditions"]}
    geometry = {row["method"] + f"_k{row['k']}": row["metrics"] for row in evaluation["geometry"]}
    methods = {}
    for key, label in METHODS.items():
        by_class = behavior[key]["by_class"].values()
        means = geometry.get(key)
        methods[key] = {
            "label": label,
            "restored": sum(row["conditional_restored_pairs"] for row in by_class),
            "lost": sum(row["non_target_loss_assessments"] for row in by_class),
            "energy": means["retained_energy"]["mean"] if means else None,
            "error": means["relative_error"]["mean"] if means else None,
        }

    fixed = read_json(READOUT_SOURCE / "fixed-validation-interpretation.json")
    readouts = []
    for row in fixed["all_class_layer_rows"]:
        for method in ("ordinary", "jacobian"):
            name = row["class_name"]
            readouts.append(
                {
                    "layer": row["layer"],
                    "method": method,
                    "concept": name,
                    "pieces": concepts()[name]["phrases"][0]["tokens"],
                    "score": row[f"{method}_positive_mean_score"],
                    "rank": row[f"{method}_positive_median_rank"],
                }
            )
    regions = read_json(RESULTS / "h100-followup-2026-10-02/aggregate.json")["regions"]
    return {
        "model": PINNED_QWEN_7B.model_id,
        "revision": REVISION,
        "study": {
            "photos": details["planned_photos"],
            "pairs": details["planned_prompt_pairs"],
            "eligible_pairs": details["eligible_pairs"],
            "eligible_photos": details["eligible_photos"],
            "methods": methods,
        },
        "readouts": readouts,
        "readout_photos": fixed["fixed_matrix"]["n_base_images"],
        "controls": {
            key: regions["secondary"][f"{key}:focal_reporting"]
            for key in CONTROLS
            if key != "clean"
        },
        "dictionary": {"size": DICTIONARY_SHAPE[0], "width": DICTIONARY_SHAPE[1]},
    }


@cache
def showcase() -> dict[str, Any]:
    token_scope = read_json(RESULTS / "experiment-a3-v1-a100/aggregate.json")
    token_recoveries = {
        row["scope"]: row["restored_pairs"]
        for row in token_scope["table"]
        if row["scope"] in {"image", "non_image"}
    }
    regional = read_json(RESULTS / "experiment-a5-v1-h100/aggregate.json")
    region_rows = {
        row["scope"]: row
        for row in regional["table"]
        if row["condition"] in {"P:0:lamp_region", "P:0:non_lamp"}
    }
    remainder = read_json(A10_SOURCE / "remainder-aggregate.json")
    rows = {
        (row["stratum"], row["condition"]): row
        for row in remainder["tables"]
        if row["class"] == "all"
    }
    all_pairs = rows["all", "matched_j"]["pairs"]
    eligible = rows["conditional_eligible", "matched_j"]["pairs"]

    def arm(condition: str) -> dict[str, Any]:
        full = rows["all", condition]
        return {
            "reported": full["target_reports"],
            "recovered": rows["conditional_eligible", condition]["target_reports"],
            "applied_norm": full["application"]["applied_bf16_edit_norm"]["mean"],
        }

    probe = read_json(A12_SOURCE / "probe-direct-add.json")
    readouts = read_json(A12_SOURCE / "showcase-readouts.json")
    mask = read_json(RESULTS / "h100-followup-2026-10-02/region-reporting-cohort-audit.json")[
        "cohorts"
    ]["matched_validation_134"]["target_minus_control_averaged_fills_and_prompts"]
    return {
        "a3": {
            "photos": token_scope["cohort"]["original_images"],
            "eligible": token_scope["cohort"]["eligible_pairs"],
            "recovered": token_recoveries,
        },
        "a5": {
            "photos": regional["cohort"]["original_images"],
            "eligible": regional["cohort"]["eligible_pairs"],
            "lamp": region_rows["lamp_region"]["restored_pairs"],
            "outside": region_rows["non_lamp"]["restored_pairs"],
            "fraction": region_rows["lamp_region"]["copied_visual_token_fraction"]["mean"],
        },
        "mask_matched": {
            "n_images": mask["n_images"],
            "delta": mask["mean"],
            "interval": mask["ci95"],
        },
        "a10": {
            "photos": remainder["primary"]["photos"],
            "pairs": all_pairs,
            "eligible": eligible,
            "natural": [arm("natural_j"), arm("natural_remainder")],
            "matched": [arm("matched_j"), arm("matched_remainder")],
            "delta": remainder["primary"]["mean"],
            "interval": remainder["primary"]["ci95"],
        },
        "a11": read_json(A11_SOURCE / "showcase-spatial-comparison.json"),
        "a12": {
            "photos": probe["n_photos"],
            "valid_omissions": probe["valid_omissions"],
            "annotated_omissions": probe["annotated_positive_omissions"],
            "recoveries": probe["gate"]["annotated_recoveries"],
            "annotation_negative_additions": probe["gate"]["annotation_negative_additions"],
            "threshold": probe["gate"]["threshold"],
            "prevalence_ap": readouts["prevalence_ap"],
            "readouts": readouts["readouts"],
            "metrics": {
                metric: [
                    probe["paired_metrics"][metric][policy]["value"]
                    for policy in ("baseline", "direct_add")
                ]
                for metric in ("lamp_precision", "lamp_recall", "micro_f1")
            },
        },
    }


def replay() -> dict[str, Any]:
    path = Path(os.environ.get("JSPACE_STUDIO_REPLAY", LOCAL_REPLAY))
    try:
        bundle = read_json(path)
    except FileNotFoundError:
        return {"cases": [], "reference": None}
    if bundle["version"] != 1 or bundle["revision"] != REVISION:
        raise ValueError("Replay export must use the pinned Qwen2.5-VL-7B schema")
    return {"cases": bundle["cases"], "reference": bundle["reference"]}


@cache
def published_tokens() -> dict[int, dict[str, Any]]:
    tokens = {}
    path = RESULTS / "h100-followup-2026-10-02/sparse-selected-token-frequencies.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["method"], row["layer"], row["k"]) == ("jacobian", "22", "25"):
                tokens[int(row["token_id"])] = {
                    "piece": json.loads(row["decoded_token_json"]),
                    "occurrences": int(row["selected_state_count"]),
                }
    for concept, spec in concepts().items():
        for phrase in spec["phrases"]:
            for token_id, piece in zip(phrase["token_ids"], phrase["tokens"], strict=True):
                tokens.setdefault(token_id, {"piece": piece}).setdefault("concept", concept)
    return tokens


@cache
def saved_dictionary(path: Path, tokenizer_snapshot: Path) -> tuple[Any, dict[int, Any]]:
    """Map token IDs to rows in the exact audited A6 dictionary on the CPU."""
    import torch
    from tokenizers import Tokenizer

    if tokenizer_snapshot.name != PINNED_QWEN_7B.processor_revision:
        raise ValueError("Use the pinned 7B tokenizer snapshot")
    if sha256_file(path) != DICTIONARY_SHA256:
        raise ValueError("Dictionary differs from the audited A6 material")
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    dictionary = payload["dictionary"]
    ids = payload["eligible_ids"].tolist()
    tokenizer = Tokenizer.from_file(str(tokenizer_snapshot / "tokenizer.json"))
    if dictionary.shape != DICTIONARY_SHAPE or len(set(ids)) != DICTIONARY_SHAPE[0]:
        raise ValueError("Dictionary dimensions or token IDs differ")
    if any(tokenizer.id_to_token(token_id) is None for token_id in ids):
        raise ValueError("Tokenizer does not match the eligible dictionary rows")
    pieces = tokenizer.decode_batch([[token_id] for token_id in ids], skip_special_tokens=False)
    return dictionary, {
        token_id: {"piece": piece, "row": index}
        for index, (token_id, piece) in enumerate(zip(ids, pieces, strict=True))
    }


def configured_dictionary() -> tuple[Any, dict[int, Any]]:
    dictionary_path = os.environ.get("JSPACE_STUDIO_DICTIONARY")
    tokenizer_path = os.environ.get("JSPACE_STUDIO_TOKENIZER_SNAPSHOT")
    if dictionary_path and tokenizer_path:
        return saved_dictionary(Path(dictionary_path), Path(tokenizer_path))
    return None, published_tokens()


def dictionary_search(query: str, token_id: int | None) -> dict[str, Any]:
    dictionary, tokens = configured_dictionary()
    query = query.strip().casefold()
    if token_id is not None:
        if token_id not in tokens:
            raise KeyError(token_id)
        matches = [(token_id, tokens[token_id])]
    else:
        matches = [
            (i, row)
            for i, row in tokens.items()
            if query in (row["piece"] or "").casefold() or query == str(i)
        ]
        matches.sort(
            key=lambda item: (
                (item[1]["piece"] or "").strip().casefold() != query,
                -item[1].get("occurrences", 0),
                item[0],
            )
        )
    entries = [
        {"id": i, **{key: value for key, value in row.items() if key != "row"}}
        for i, row in matches[:24]
    ]
    if dictionary is not None and token_id is not None:
        row = dictionary[tokens[token_id]["row"]]
        coordinates = row.abs().topk(14).indices.tolist()
        entries[0]["coordinates"] = [[index, float(row[index])] for index in coordinates]
    return {"entries": entries, "matched": len(matches), "full": dictionary is not None}


def dictionary_compare(left: int, right: int) -> dict[str, Any]:
    dictionary, tokens = configured_dictionary()
    if dictionary is None:
        return {"full": False}
    a, b = (dictionary[tokens[token_id]["row"]].double() for token_id in (left, right))
    denom = (a.norm() * b.norm()).item()
    largest = [row.abs().topk(10).indices.tolist() for row in (a, b)]
    coordinates = sorted(
        set(largest[0]) | set(largest[1]),
        key=lambda i: (-max(abs(float(a[i])), abs(float(b[i]))), i),
    )
    return {
        "full": True,
        "cosine": (a @ b).item() / denom if denom else None,
        "coordinates": [
            [i, float(a[i]), float(b[i]), i in largest[0], i in largest[1]] for i in coordinates
        ],
        "provenance": {
            "source": "A6 full-width J-Space",
            "sha256": DICTIONARY_SHA256,
            "revision": REVISION,
            "source_block": 0,
            "target_block": 27,
            "width": DICTIONARY_SHAPE[1],
        },
    }
