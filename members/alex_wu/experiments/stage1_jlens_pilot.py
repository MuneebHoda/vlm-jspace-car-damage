"""Stage 1 pilot: single-image, single-prompt look at RQ1 (does a damage concept
become readable in J-space before the final layer?), built entirely from the
team's existing validated primitives — no new model-loading or Jacobian-math
logic, only composition.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import (
    LABEL_FREE_PROMPT,
    pick_sample_image,
    resolve_device,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

DAMAGE_WORD_CANDIDATES = (" crack", " dent", " scratch", " shattered", " flat", " broken")

# Mirrors stage0_cardd_baseline._TORCH_DTYPES (private there, so redefined here
# rather than importing another module's underscore-prefixed name).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _require_module(value: object, label: str) -> nn.Module:
    """Narrow a dynamically-fetched attribute (nn.Module.__getattr__ returns
    ``Tensor | Module``) to a Module, failing loudly if the assumption is wrong.
    """
    if not isinstance(value, nn.Module):
        raise TypeError(f"{label} must be a torch module")
    return value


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


def sweep_layers(
    num_layers: int, *, fractions: Sequence[float] = (0.25, 0.5, 0.75, 0.9)
) -> list[int]:
    """Pick layer indices at the given fractions through the decoder stack."""
    if num_layers < 2:
        raise ValueError("model must have at least two decoder layers")
    seen: dict[int, None] = {}
    for fraction in fractions:
        if not 0.0 < fraction < 1.0:
            raise ValueError("fractions must be strictly between 0 and 1")
        layer = min(int(num_layers * fraction), num_layers - 2)
        seen[layer] = None
    return sorted(seen)


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the Stage 1 pilot")

    split = load_cardd_split(config.paths.cardd_root, "validation")
    image = pick_sample_image(split)
    pil_image = Image.open(Path(config.paths.cardd_root) / image.relative_path).convert("RGB")

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    lm_head = _require_module(model.lm_head, "model.lm_head")

    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    candidates = single_token_candidates(tokenizer, DAMAGE_WORD_CANDIDATES)
    print(f"image={image.identity} labels={image.labels}")
    print(f"single-token candidates: {candidates}")

    prepared = prepare_qwen_input(processor, model.config, LABEL_FREE_PROMPT, image=pil_image)
    final_position = int(prepared.positions.final_user[0].item())

    layers = sweep_layers(architecture.num_layers)
    specs = [ResidualHookSpec(name=f"layer_{layer}", layer=layer) for layer in layers]
    with scoped_decoder_residual_hooks(architecture.decoder_blocks, specs) as trace:
        model(**prepared.on(device), use_cache=False, return_dict=True)

    for layer in layers:
        # scoped_decoder_residual_hooks(mode="observe") moves captures to CPU;
        # final_norm/lm_head still live on `device`, in the model's load dtype,
        # so match both rather than forcing float32 here.
        hidden = trace.activations[f"layer_{layer}"][0, final_position].to(device, dtype=dtype)
        logits = readout_logits(hidden, architecture.final_norm, lm_head).float()
        scores = {word: float(logits[token_id]) for word, token_id in candidates.items()}
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        print(f"layer {layer}: {ranked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
