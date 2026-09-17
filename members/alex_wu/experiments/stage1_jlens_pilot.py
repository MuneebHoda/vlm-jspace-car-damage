"""Stage 1 pilot: single-image, single-prompt look at RQ1 (does a damage concept
become readable in J-space before the final layer?), built entirely from the
team's existing validated primitives — no new model-loading or Jacobian-math
logic, only composition.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import (
    LABEL_FREE_PROMPT,
    pick_labeled_image,
    resolve_device,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import CardDImage, CardDSplit, load_cardd_split
from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    QwenArchitecture,
    gradient_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

DAMAGE_WORD_CANDIDATES = (" crack", " dent", " scratch", " shattered", " flat", " broken")

# Which class this run's decision rule is about. Crack (checked first) failed
# 2 of 4 on two images -- the class-scan (stage1_class_scan.py) found dent
# emerges earliest and cleanest of all six classes (top-1 at layer 3, the
# very first sampled point), making it the next candidate worth the full
# control treatment. Step A/B themselves score every candidate regardless of
# this value; it only selects which images get pulled for the four conditions.
TARGET_CLASS = "dent"

# Second label-free paraphrase (docs/milestones.md M3 exit criterion: at least
# two paraphrases with complete discovery results). Still names no damage class.
LABEL_FREE_PROMPT_PARAPHRASE = "What's wrong with this car, if anything at all?"

# Genuinely unrelated to vehicles/damage -- not just a wrong damage type
# (scratch/broken/shattered already cover that). Random-label control from
# docs/milestones.md's M3 section. At least one is expected to survive the
# single-token filter; extras are cheap insurance.
RANDOM_LABEL_CANDIDATES = (" weather", " banana", " elephant")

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


def _require_tensor(value: object, label: str) -> Tensor:
    """Narrow a dynamically-fetched attribute to a Tensor, mirroring _require_module."""
    if not isinstance(value, Tensor):
        raise TypeError(f"{label} must be a tensor")
    return value


def shuffle_image_patches(image: Image.Image, *, grid: int, seed: int) -> Image.Image:
    """Cut the image into a grid x grid tile layout and randomly permute the tiles.

    Destroys spatial structure while preserving the same pixel content -- the
    shuffled-image control docs/milestones.md's M3 section calls for.
    """
    if grid < 2:
        raise ValueError("grid must be at least 2")
    width, height = image.size
    if width < grid or height < grid:
        raise ValueError("image must be at least grid x grid pixels")
    col_edges = [round(c * width / grid) for c in range(grid + 1)]
    row_edges = [round(r * height / grid) for r in range(grid + 1)]
    tiles = [
        image.crop((col_edges[c], row_edges[r], col_edges[c + 1], row_edges[r + 1]))
        for r in range(grid)
        for c in range(grid)
    ]
    rng = random.Random(seed)
    order = list(range(len(tiles)))
    rng.shuffle(order)
    shuffled = Image.new(image.mode, (width, height))
    for index, position in enumerate(order):
        r, c = divmod(index, grid)
        shuffled.paste(tiles[position], (col_edges[c], row_edges[r]))
    return shuffled


def normalized_sensitivity(gradient_norm: float, lm_head_row_norm: float) -> float:
    """Divide out the target token's own lm_head row scale.

    Raw VJP-gradient magnitudes aren't directly comparable across different
    target tokens -- a token's own unembedding row norm affects gradient size
    independent of image content (the confound Stage 1's Outcome section
    flagged and left unresolved). Dividing by that row's norm gives a
    per-token-scale-free sensitivity, safe to compare across tokens.
    """
    if lm_head_row_norm <= 0:
        raise ValueError("lm_head_row_norm must be positive")
    return gradient_norm / lm_head_row_norm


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


def pick_distinct_labeled_images(
    split: CardDSplit, label: str, *, count: int, exclude: frozenset[str]
) -> list[CardDImage]:
    """Return the first `count` eligible images with `label`, skipping any whose
    identity is in `exclude`.

    Extends stage0_cardd_baseline.pick_labeled_image with cross-run exclusion,
    so two different classes never end up reading the same forward pass as if
    it were an independent sample -- the bug stage1_class_scan.py's first run
    hit when crack, glass shatter, and tire flat all picked validation:13.
    """
    matching = [
        image
        for image in split.images
        if image.eligible and label in image.labels and image.identity not in exclude
    ]
    if len(matching) < count:
        raise ValueError(
            f"only {len(matching)} eligible unused images with label {label!r}, need {count}"
        )
    return matching[:count]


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


def jacobian_vjp_sensitivity(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    source_layer: int,
    target_token_id: int,
    final_position: int,
    device: torch.device,
) -> Tensor:
    """One VJP row: d(target token's final logit)/d(source layer's hidden state).

    A genuine local linearization computed directly via autograd on the
    model's real forward pass -- not the team's fitted-corpus JacobianLens
    (nothing wraps Qwen2.5-VL in the jlens LensModel protocol yet). This is
    what docs/methods/jlens-contract.md calls one row of J.
    """
    spec = ResidualHookSpec(name="source", layer=source_layer)
    with scoped_decoder_residual_hooks(
        architecture.decoder_blocks,
        [spec],
        mode="gradient",
        gradient_root_layer=source_layer,
    ) as trace:
        logits = gradient_logits(model, prepared, device=device)
        target_logit = logits[0, final_position, target_token_id]
        (gradient,) = torch.autograd.grad(target_logit, trace.activations["source"])
    return gradient[0, final_position].detach().float().cpu()


@dataclass(frozen=True)
class PilotCondition:
    name: str
    image: Image.Image
    prompt: str


def run_condition(
    condition: PilotCondition,
    *,
    model: nn.Module,
    processor: object,
    architecture: QwenArchitecture,
    lm_head: nn.Module,
    lm_head_weight: Tensor,
    layers: Sequence[int],
    candidates: dict[str, int],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, object]:
    """Run Step A + Step B for one (image, prompt) condition; print and return a record."""
    print(f"=== condition: {condition.name} ===")
    prepared = prepare_qwen_input(processor, model.config, condition.prompt, image=condition.image)
    final_position = int(prepared.positions.final_user[0].item())

    specs = [ResidualHookSpec(name=f"layer_{layer}", layer=layer) for layer in layers]
    with scoped_decoder_residual_hooks(architecture.decoder_blocks, specs) as trace:
        model(**prepared.on(device), use_cache=False, return_dict=True)

    step_a: dict[str, dict[str, float]] = {}
    for layer in layers:
        # scoped_decoder_residual_hooks(mode="observe") moves captures to CPU;
        # final_norm/lm_head still live on `device`, in the model's load dtype,
        # so match both rather than forcing float32 here.
        hidden = trace.activations[f"layer_{layer}"][0, final_position].to(device, dtype=dtype)
        logits = readout_logits(hidden, architecture.final_norm, lm_head).float()
        scores = {word: float(logits[token_id]) for word, token_id in candidates.items()}
        step_a[str(layer)] = scores
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        print(f"  Step A layer {layer}: {ranked}")

    print("  --- Step B (raw, normalized) ---")
    step_b: dict[str, dict[str, dict[str, float]]] = {}
    with torch.enable_grad():
        for layer in layers:
            row: dict[str, dict[str, float]] = {}
            for word, token_id in candidates.items():
                sensitivity = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=token_id,
                    final_position=final_position,
                    device=device,
                )
                raw = float(sensitivity.norm())
                row_norm = float(lm_head_weight[token_id].norm())
                row[word] = {"raw": raw, "normalized": normalized_sensitivity(raw, row_norm)}
            step_b[str(layer)] = row
            print(f"  layer {layer}: {row}")

    return {
        "condition": condition.name,
        "prompt": condition.prompt,
        "step_a": step_a,
        "step_b": step_b,
    }


def run_image(
    image: CardDImage,
    cardd_root: Path,
    *,
    model: nn.Module,
    processor: object,
    architecture: QwenArchitecture,
    lm_head: nn.Module,
    lm_head_weight: Tensor,
    layers: Sequence[int],
    candidates: dict[str, int],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Build the four conditions for one CarDD image, run them, and write results."""
    print(f"##### image={image.identity} labels={image.labels} #####")
    real_image = Image.open(cardd_root / image.relative_path).convert("RGB")
    blank_image = Image.new("RGB", real_image.size, color=(128, 128, 128))
    shuffled_image = shuffle_image_patches(real_image, grid=8, seed=0)

    conditions = (
        PilotCondition("real image, original prompt", real_image, LABEL_FREE_PROMPT),
        PilotCondition("real image, paraphrase prompt", real_image, LABEL_FREE_PROMPT_PARAPHRASE),
        PilotCondition("blank image, original prompt", blank_image, LABEL_FREE_PROMPT),
        PilotCondition("shuffled image, original prompt", shuffled_image, LABEL_FREE_PROMPT),
    )

    records = [
        run_condition(
            condition,
            model=model,
            processor=processor,
            architecture=architecture,
            lm_head=lm_head,
            lm_head_weight=lm_head_weight,
            layers=layers,
            candidates=candidates,
            device=device,
            dtype=dtype,
        )
        for condition in conditions
    ]

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / f"discovery-controls-{image.identity.replace(':', '-')}.json"
    with output_path.open("w") as file:
        json.dump(
            {"image": image.identity, "labels": list(image.labels), "conditions": records},
            file,
            indent=2,
            sort_keys=True,
        )
    print(f"wrote results to {output_path}")


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the Stage 1 pilot")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    # Two TARGET_CLASS-labeled images, not one -- same replication logic as
    # the crack run: index=1 checks whether whatever pattern shows up on the
    # first image is specific to it or holds on a different image too.
    images = (
        pick_labeled_image(split, TARGET_CLASS, index=0),
        pick_labeled_image(split, TARGET_CLASS, index=1),
    )

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    lm_head = _require_module(model.lm_head, "model.lm_head")
    lm_head_weight = _require_tensor(lm_head.weight, "lm_head.weight")

    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    all_words = DAMAGE_WORD_CANDIDATES + RANDOM_LABEL_CANDIDATES
    candidates = single_token_candidates(tokenizer, all_words)
    print(f"single-token candidates: {candidates}")

    # Includes 0.1 (layer 3) alongside the original 0.25/0.5/0.75/0.9 points --
    # the class scan found dent's signal emerges right at the earliest sampled
    # layer, which the original 4-point sweep (tuned around crack) didn't cover.
    layers = sweep_layers(architecture.num_layers, fractions=(0.1, 0.25, 0.5, 0.75, 0.9))

    for image in images:
        run_image(
            image,
            cardd_root,
            model=model,
            processor=processor,
            architecture=architecture,
            lm_head=lm_head,
            lm_head_weight=lm_head_weight,
            layers=layers,
            candidates=candidates,
            device=device,
            dtype=dtype,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
