"""A11-v2 TRAIN selection and verification of the private, pre-inference proofs."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from functools import cache, lru_cache
from itertools import product
from pathlib import Path
from typing import Any

import torch

from .artifacts import stable_hash
from .data.cardd import CardDImage
from .experiments import PROMPTS
from .spatial_steering import FROZEN_V2, STUDY_V2, cohort_pairs, spatial_supports


def excluded_ids(
    prototype: Mapping[str, Any], lineage: Mapping[str, Any], pilots: Mapping[str, Any]
) -> set[str]:
    return (
        set(prototype["training_images"])
        | set(lineage["excluded_original_images"])
        | {lineage["engineering_image"]}
        | {r["base_image_id"] for r in pilots["photographs"]}
    )


def frozen_random(a7: Path) -> torch.Tensor:
    direction: torch.Tensor = torch.load(a7 / "controls.pt", map_location="cpu", weights_only=True)[
        "random_1"
    ]
    if (
        direction.shape != (3584,)
        or direction.dtype != torch.float64
        or not bool(torch.isfinite(direction).all())
        or abs(float(direction.norm()) - 1) > 1e-12
    ):
        raise ValueError("invalid frozen A7 seed-1 direction")
    return direction


def pair_slots(cohort: Mapping[str, Any]) -> list[tuple[str, str]]:
    return [(pos, neg) for neg, pos in cohort_pairs(cohort).items()]


def supports(
    record: Mapping[str, Any], maps: Mapping[str, Any], paired: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    return {
        prompt: {
            **spatial_supports(
                {
                    k: v
                    for k, v in maps[prompt].items()
                    if k not in ("selection_sha256", "prepared_input_sha256")
                },
                stratum=record["stratum"],
                identity=record["image_sha256"],
                paired_positive=paired[prompt] if paired is not None else None,
            ),
            "prepared_input_sha256": maps[prompt]["prepared_input_sha256"],
        }
        for prompt in PROMPTS
    }


def support_issue(maps: Mapping[str, Any]) -> str | None:
    for prompt in PROMPTS:
        unavailable = maps[prompt]["unavailable"]
        if unavailable:
            return f"{prompt}:{next(iter(unavailable.values()))}"
    first, second = (maps[p] for p in PROMPTS)
    if any(
        first[k] != second[k]
        for k in ("merged_grid_rc", "target_grid_indices", "wrong_grid_indices")
    ):
        return "prompt_specific_grid_or_support_mismatch"
    return None


def select_cohort(
    original: Mapping[str, Any],
    annotations: Sequence[CardDImage],
    read_entry: Callable[[str], dict[str, Any]],
    read_maps: Callable[[Mapping[str, Any]], dict[str, Any]],
    exclusions: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Keep original slots and find a complete assignment with the fewest replacements."""
    slots = pair_slots(original)
    originals = {r["base_image_id"]: r for r in original["photographs"]}
    original_bytes = {r["image_sha256"] for r in originals.values()}
    excluded_bytes = set(exclusions.values())
    seed = FROZEN_V2["seed"]
    ordered = sorted(
        (
            a
            for a in annotations
            if a.split == "train"
            and a.eligible
            and a.labels
            and a.identity not in originals
            and a.identity not in exclusions
        ),
        key=lambda a: (stable_hash([seed, STUDY_V2, "replacement", a.identity]), a.identity),
    )
    pools = {
        positive: [a.identity for a in ordered if ("lamp broken" in a.labels) == positive]
        for positive in (True, False)
    }

    @cache
    def entry(identity: str) -> dict[str, Any]:
        record = read_entry(identity)
        if identity in originals and record != originals[identity]:
            raise ValueError("original A7 photograph or annotation changed")
        return record

    @lru_cache(maxsize=32)
    def maps(identity: str) -> dict[str, Any]:
        return read_maps(entry(identity))

    @lru_cache(maxsize=32)
    def positive_maps(identity: str) -> dict[str, Any]:
        return supports(entry(identity), maps(identity))

    def excluded(identity: str) -> bool:
        return identity in exclusions or entry(identity)["image_sha256"] in excluded_bytes

    @lru_cache(maxsize=8192)
    def pair_issue(pos: str, neg: str) -> str | None:
        if excluded(pos) or excluded(neg):
            return "frozen_exclusion"
        positive = positive_maps(pos)
        issue = support_issue(positive)
        if issue:
            return f"positive:{issue}"
        issue = support_issue(supports(entry(neg), maps(neg), positive))
        return f"negative:{issue}" if issue else None

    issues = [pair_issue(*slot) for slot in slots]
    fixed = {i: slot for i, slot in enumerate(slots) if issues[i] is None}
    broken = [i for i, issue in enumerate(issues) if issue is not None]

    def fill(
        plan: Sequence[tuple[int, tuple[str | None, str | None]]], used: set[str]
    ) -> dict[int, tuple[str, str]] | None:
        if not plan:
            return {}
        index, (keep_pos, keep_neg) = plan[0]
        positives = [keep_pos] if keep_pos is not None else pools[True]
        negatives = [keep_neg] if keep_neg is not None else pools[False]
        for pos in positives:
            pd = entry(pos)["image_sha256"]
            if pd in used or pd in excluded_bytes or (keep_pos is None and pd in original_bytes):
                continue
            if support_issue(positive_maps(pos)):
                continue
            for neg in negatives:
                nd = entry(neg)["image_sha256"]
                if (
                    nd == pd
                    or nd in used
                    or nd in excluded_bytes
                    or (keep_neg is None and nd in original_bytes)
                ):
                    continue
                if pair_issue(pos, neg) is None:
                    rest = fill(plan[1:], used | {pd, nd})
                    if rest is not None:
                        return {index: (pos, neg), **rest}
        return None

    # Fixed pairs use no replacement bytes. Try plans retaining the most remaining partners.
    modes = []
    for i in broken:
        pos, neg = slots[i]
        options: list[tuple[str | None, str | None]] = []
        if not excluded(pos) and support_issue(positive_maps(pos)) is None:
            options.append((pos, None))
        if not excluded(neg):
            options.append((None, neg))
        modes.append([*options, (None, None)])
    for choices in sorted(product(*modes), key=lambda plan: plan.count((None, None))):
        plan = sorted(zip(broken, choices, strict=True), key=lambda x: x[1] == (None, None))
        assigned = fill(plan, set())
        if assigned is not None:
            chosen = {**fixed, **assigned}
            break
    else:
        raise ValueError("no complete 8+8 geometry-feasible TRAIN assignment")

    selected = [chosen[i] for i in range(len(slots))]
    cohort = {
        "photographs": [
            entry(identity) for stratum in zip(*selected, strict=True) for identity in stratum
        ],
        "selected_before_inference": True,
    }
    geometry = {}
    for pos, neg in selected:
        geometry[pos] = positive_maps(pos)
        geometry[neg] = supports(entry(neg), maps(neg), geometry[pos])
    proof = {
        "selected_before_inference": True,
        "seed": seed,
        "excluded_photo_sha256_by_id": dict(exclusions),
        "pairs": [
            {"original": list(old), "selected": list(new), "original_pair_issue": issue}
            for old, new, issue in zip(slots, selected, issues, strict=True)
        ],
    }
    return cohort, geometry, proof


def validate_selection(
    original: Mapping[str, Any],
    cohort: Mapping[str, Any],
    pilots: Mapping[str, Any],
    prototype: Mapping[str, Any],
    lineage: Mapping[str, Any],
    geometry: Mapping[str, Any],
    proof: Mapping[str, Any],
) -> None:
    """Replay selected shapes and separation from frozen inputs without a processor or images."""
    original_slots, selected_slots = pair_slots(original), pair_slots(cohort)
    originals = {r["base_image_id"]: r for r in original["photographs"]}
    original_bytes = {r["image_sha256"] for r in originals.values()}
    science = {r["base_image_id"]: r for r in cohort["photographs"]}
    engineering = {r["base_image_id"]: r for r in pilots["photographs"]}
    exclusions = proof["excluded_photo_sha256_by_id"]
    excluded_bytes = set(exclusions.values())
    if (
        proof.get("selected_before_inference") is not True
        or cohort.get("selected_before_inference") is not True
        or proof.get("seed") != FROZEN_V2["seed"]
        or set(exclusions) != excluded_ids(prototype, lineage, pilots)
        or any(
            not i.startswith("train:") or not re.fullmatch(r"[0-9a-f]{64}", d)
            for i, d in exclusions.items()
        )
        or exclusions[lineage["engineering_image"]] != lineage["engineering_photo_sha256"]
        or any(exclusions[i] != r["image_sha256"] for i, r in engineering.items())
        or len({r["image_sha256"] for r in engineering.values()}) != 2
        or {r["image_sha256"] for r in engineering.values()}
        & {exclusions[i] for i in prototype["training_images"]}
        or len(proof["pairs"]) != len(selected_slots)
    ):
        raise ValueError("A11-v2 frozen exclusion proof differs")
    for previous, chosen, slot in zip(original_slots, selected_slots, proof["pairs"], strict=True):
        issue = slot["original_pair_issue"]
        excluded = any(
            i in exclusions or originals[i]["image_sha256"] in excluded_bytes for i in previous
        )
        if (
            slot["original"] != list(previous)
            or slot["selected"] != list(chosen)
            or (issue is None) != (previous == chosen)
            or (issue == "frozen_exclusion") != excluded
            or (issue is not None and not isinstance(issue, str))
        ):
            raise ValueError("A11-v2 frozen pair proof differs")
        for identity, old_identity in zip(chosen, previous, strict=True):
            record = science[identity]
            digest = record["image_sha256"]
            if (
                not re.fullmatch(r"[0-9a-f]{64}", digest)
                or identity in exclusions
                or digest in excluded_bytes
                or (identity == old_identity and record != originals[identity])
                or (
                    identity != old_identity and (identity in originals or digest in original_bytes)
                )
            ):
                raise ValueError("A11-v2 photograph violates frozen lineage or slot identity")

    for pairs, records, kind in (
        (selected_slots, science, "photographs"),
        ([tuple(engineering)], engineering, "engineering"),
    ):
        for pos, neg in pairs:
            mapped = geometry[kind]
            positive = supports(records[pos], mapped[pos])
            negative = supports(records[neg], mapped[neg], positive)
            for identity, expected in ((pos, positive), (neg, negative)):
                if (
                    expected != mapped[identity]
                    or support_issue(expected)
                    or any(
                        m["base_image_id"] != identity
                        or not re.fullmatch(r"[0-9a-f]{64}", m["prepared_input_sha256"])
                        for m in expected.values()
                    )
                ):
                    raise ValueError("A11-v2 frozen geometry feasibility proof differs")
