"""Frozen, tokenizer-audited damage readout proxies; never phrase probabilities."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, stable_hash

SYNONYMS = {
    "dent": ("dent", "dented", "dents"),
    "scratch": ("scratch", "scratched", "scratches"),
    "crack": ("crack", "cracked", "cracks"),
    "glass shatter": ("shattered glass", "broken glass", "shattered window"),
    "lamp broken": ("broken lamp", "broken headlight", "broken taillight"),
    "tire flat": ("flat tire", "deflated tire", "flat tyre"),
}


def freeze_concepts(
    tokenizer: Any, revision: str, processor_revision: str | None = None
) -> dict[str, Any]:
    """Audit the fixed synonym list before any predictions; hash every scoring choice."""
    concepts = {}
    special = set(getattr(tokenizer, "all_special_ids", ()))
    for label, synonyms in SYNONYMS.items():
        phrases = []
        for phrase in synonyms:
            ids = list(tokenizer.encode(" " + phrase, add_special_tokens=False))
            if not ids or any(token in special for token in ids):
                raise ValueError(f"invalid concept tokenization: {label}: {phrase}")
            phrases.append(
                {
                    "text": phrase,
                    "token_ids": ids,
                    "tokens": [tokenizer.decode([token]) for token in ids],
                }
            )
        concepts[label] = {
            "phrases": phrases,
            "token_ids": sorted({token for item in phrases for token in item["token_ids"]}),
        }
    spec = {
        "schema_version": 1,
        "tokenizer_revision": revision,
        "processor_revision": processor_revision or revision,
        "tokenization": "one leading space; no special tokens",
        "score_rule": "logmeanexp across synonyms of mean constituent-token log-softmax",
        "rank_rule": "minimum across synonyms of maximum constituent-token vocabulary rank",
        "recall_rule": "rank <= k; all tokens of at least one frozen synonym must rank <= k",
        "interpretation": (
            "Single-position vocabulary readout proxy. Constituent tokens are scored at the "
            "same position, not autoregressively; this is not a phrase probability or a "
            "calibrated probability that damage is present."
        ),
        "concepts": concepts,
    }
    return {**spec, "spec_sha256": stable_hash(spec)}


def validate_spec(spec: dict[str, Any], revision: str | None = None) -> None:
    content = {key: value for key, value in spec.items() if key != "spec_sha256"}
    if spec.get("spec_sha256") != stable_hash(content):
        raise ValueError("concept specification hash mismatch")
    if revision is not None and spec.get("tokenizer_revision") != revision:
        raise ValueError("concept specification tokenizer revision mismatch")
    if set(spec.get("concepts", {})) != set(SYNONYMS):
        raise ValueError("concept specification must cover all six frozen classes")


def concept_scores(logits: Any, spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return batched score/rank tensors using exactly the frozen aggregation."""
    import torch

    validate_spec(spec)
    values = logits.float()
    if values.ndim == 1:
        values = values.unsqueeze(0)
    if values.ndim != 2 or not torch.isfinite(values).all():
        raise ValueError("concept logits must be finite [batch, vocabulary]")
    log_probs = values.log_softmax(-1)
    token_ranks = {}
    for item in spec["concepts"].values():
        for token in item["token_ids"]:
            if token >= values.shape[-1] or token < 0:
                raise ValueError("concept token outside model vocabulary")
            if token not in token_ranks:
                token_ranks[token] = 1 + (values > values[:, token, None]).sum(-1)
    output = {}
    for label, item in spec["concepts"].items():
        scores, ranks = [], []
        for phrase in item["phrases"]:
            ids = phrase["token_ids"]
            scores.append(log_probs[:, ids].mean(-1))
            ranks.append(torch.stack([token_ranks[token] for token in ids], -1).max(-1).values)
        output[label] = {
            "score": torch.stack(scores, -1).logsumexp(-1) - math.log(len(scores)),
            "rank": torch.stack(ranks, -1).min(-1).values,
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    spec = freeze_concepts(
        AutoTokenizer.from_pretrained(args.model_id, revision=args.revision), args.revision
    )
    atomic_write_json(args.output, spec)
    print(spec["spec_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
