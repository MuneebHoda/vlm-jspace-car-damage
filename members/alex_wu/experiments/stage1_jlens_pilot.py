"""Stage 1 pilot: single-image, single-prompt look at RQ1 (does a damage concept
become readable in J-space before the final layer?), built entirely from the
team's existing validated primitives — no new model-loading or Jacobian-math
logic, only composition.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import Tensor, nn


def single_token_candidates(tokenizer: object, words: Sequence[str]) -> dict[str, int]:
    """Keep only words that the tokenizer maps to exactly one token ID.

    The J-Lens readout is a per-token-ID vocabulary score; a multi-token word
    has no single logit to read (see the paper's own stated limitation).
    """
    encode = cast(object, getattr(tokenizer, "encode"))  # noqa: B009 (tokenizer is object-typed)
    kept: dict[str, int] = {}
    for word in words:
        token_ids = encode(word, add_special_tokens=False)  # type: ignore[operator]
        if len(token_ids) == 1:
            kept[word] = token_ids[0]
    if not kept:
        raise ValueError("no single-token candidates among the given words")
    return kept


@torch.no_grad()
def readout_logits(hidden: Tensor, final_norm: nn.Module, lm_head: nn.Module) -> Tensor:
    """Apply the model's own final norm + LM head to one hidden vector.

    This is exactly the J=I case named in docs/methods/jlens-contract.md's
    "Unembedding and readout" section: an ordinary logit lens.
    """
    if hidden.ndim != 1:
        raise ValueError("hidden must be a single [hidden_dim] vector")
    return cast(Tensor, lm_head(final_norm(hidden)))
