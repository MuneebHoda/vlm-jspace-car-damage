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

# Mirrors stage1_class_scan.CLASS_PROXY_WORDS -- that module imports FROM
# this one (readout_logits, single_token_candidates, sweep_layers), so
# importing back would create a cycle; redefined here instead, same
# reasoning as _TORCH_DTYPES below.
CLASS_PROXY_WORDS: dict[str, str] = {
    "crack": " crack",
    "dent": " dent",
    "scratch": " scratch",
    "glass shatter": " shattered",
    "tire flat": " flat",
    "lamp broken": " broken",
}

# crack and dent already ran through the full discovery-controls pipeline
# (plans/2026-09-15-stage1-discovery-controls.md) -- both failed the
# decision rule. These are the four classes that haven't been checked yet.
REMAINING_CLASSES: tuple[str, ...] = ("scratch", "glass shatter", "lamp broken", "tire flat")

# Images crack and dent's runs already used (crack: validation:13,
# validation:34; dent: validation:16, validation:34) -- excluded so these
# four classes read genuinely unexamined forward passes.
ALREADY_USED_IMAGES: frozenset[str] = frozenset({"validation:13", "validation:34", "validation:16"})

# Second label-free paraphrase (docs/milestones.md M3 exit criterion: at least
# two paraphrases with complete discovery results). Still names no damage class.
LABEL_FREE_PROMPT_PARAPHRASE = "What's wrong with this car, if anything at all?"

# Genuinely unrelated to vehicles/damage -- not just a wrong damage type
# (scratch/broken/shattered already cover that). Random-label control from
# docs/milestones.md's M3 section. At least one is expected to survive the
# single-token filter; extras are cheap insurance.
RANDOM_LABEL_CANDIDATES = (" weather", " banana", " elephant")

CONDITION_REAL_ORIGINAL = "real image, original prompt"
CONDITION_REAL_PARAPHRASE = "real image, paraphrase prompt"
CONDITION_BLANK = "blank image, original prompt"
CONDITION_SHUFFLED = "shuffled image, original prompt"

# Fixed across every candidate class for comparability -- not re-picked per
# class's own best layer, which would be cherry-picking. 25% depth on the
# 36-layer 3B model; matches the layer crack and dent were both checked at
# (plans/2026-09-15-stage1-discovery-controls.md).
DECISION_RULE_LAYER = 9

# A destructive control (blank/shuffled) counts as "clearly beaten" if the
# real condition's normalized sensitivity is at least 5% above it -- the
# smallest margin already accepted as a pass (dent's validation:16 check 1
# was 1.05x). Below this is noise, not a visible margin.
DESTRUCTIVE_CONTROL_MARGIN = 1.05

# The paraphrase condition counts as "not collapsed" if it retains at least
# 80% of the real condition's normalized sensitivity -- chosen to sit cleanly
# between the two outcomes already on record: dent's validation:34 paraphrase
# rose 24.3% (ratio 1.243, clearly a pass) and crack's paraphrase on both
# images dropped ~41% (ratio ~0.59, clearly a fail). 0.80 separates both
# without being tuned to either.
PARAPHRASE_COLLAPSE_THRESHOLD = 0.80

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
) -> dict[str, object]:
    """Build the four conditions for one CarDD image, run them, write results, and
    return the same result dict written to disk -- so a caller (e.g. main()'s
    per-class loop) can score it immediately via evaluate_decision_rule()
    without a Colab round-trip through the JSON file.
    """
    print(f"##### image={image.identity} labels={image.labels} #####")
    real_image = Image.open(cardd_root / image.relative_path).convert("RGB")
    blank_image = Image.new("RGB", real_image.size, color=(128, 128, 128))
    shuffled_image = shuffle_image_patches(real_image, grid=8, seed=0)

    conditions = (
        PilotCondition(CONDITION_REAL_ORIGINAL, real_image, LABEL_FREE_PROMPT),
        PilotCondition(CONDITION_REAL_PARAPHRASE, real_image, LABEL_FREE_PROMPT_PARAPHRASE),
        PilotCondition(CONDITION_BLANK, blank_image, LABEL_FREE_PROMPT),
        PilotCondition(CONDITION_SHUFFLED, shuffled_image, LABEL_FREE_PROMPT),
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

    result: dict[str, object] = {
        "image": image.identity,
        "labels": list(image.labels),
        "conditions": records,
    }
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / f"discovery-controls-{image.identity.replace(':', '-')}.json"
    with output_path.open("w") as file:
        json.dump(result, file, indent=2, sort_keys=True)
    print(f"wrote results to {output_path}")
    return result


@dataclass(frozen=True)
class DecisionRuleResult:
    real_value: float
    blank_value: float
    shuffled_value: float
    paraphrase_value: float
    random_label_values: dict[str, float]
    check_1_beats_blank: bool
    check_2_beats_shuffled: bool
    check_3_survives_paraphrase: bool
    check_4_beats_random_labels: bool

    @property
    def losing_random_labels(self) -> tuple[str, ...]:
        return tuple(
            word for word, value in self.random_label_values.items() if value >= self.real_value
        )

    @property
    def passed_count(self) -> int:
        return sum(
            [
                self.check_1_beats_blank,
                self.check_2_beats_shuffled,
                self.check_3_survives_paraphrase,
                self.check_4_beats_random_labels,
            ]
        )


def evaluate_decision_rule(
    results: dict[str, object], target_word: str, *, layer: int
) -> DecisionRuleResult:
    """Mechanically compute the 4-point discovery-controls decision rule
    (plans/2026-09-15-stage1-discovery-controls.md's "Experimental design"
    section) for one run_image() result, replacing hand-computed ratios.
    """
    conditions = cast(list[dict[str, object]], results["conditions"])
    by_name = {cast(str, record["condition"]): record for record in conditions}

    def normalized(condition_name: str, word: str) -> float:
        condition = by_name[condition_name]
        step_b = cast(dict[str, dict[str, dict[str, float]]], condition["step_b"])
        return step_b[str(layer)][word]["normalized"]

    real_value = normalized(CONDITION_REAL_ORIGINAL, target_word)
    blank_value = normalized(CONDITION_BLANK, target_word)
    shuffled_value = normalized(CONDITION_SHUFFLED, target_word)
    paraphrase_value = normalized(CONDITION_REAL_PARAPHRASE, target_word)

    real_step_b = cast(
        dict[str, dict[str, dict[str, float]]], by_name[CONDITION_REAL_ORIGINAL]["step_b"]
    )
    real_layer_scores = real_step_b[str(layer)]
    random_label_values = {
        word: scores["normalized"]
        for word, scores in real_layer_scores.items()
        if word in RANDOM_LABEL_CANDIDATES
    }

    return DecisionRuleResult(
        real_value=real_value,
        blank_value=blank_value,
        shuffled_value=shuffled_value,
        paraphrase_value=paraphrase_value,
        random_label_values=random_label_values,
        check_1_beats_blank=real_value >= blank_value * DESTRUCTIVE_CONTROL_MARGIN,
        check_2_beats_shuffled=real_value >= shuffled_value * DESTRUCTIVE_CONTROL_MARGIN,
        check_3_survives_paraphrase=paraphrase_value >= real_value * PARAPHRASE_COLLAPSE_THRESHOLD,
        check_4_beats_random_labels=not any(
            value >= real_value for value in random_label_values.values()
        ),
    )


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the Stage 1 pilot")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")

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

    layers = sweep_layers(architecture.num_layers, fractions=(0.1, 0.25, 0.5, 0.75, 0.9))
    if DECISION_RULE_LAYER not in layers:
        raise SystemExit(
            f"DECISION_RULE_LAYER={DECISION_RULE_LAYER} not in swept layers {layers} -- "
            "architecture changed since this constant was fixed; update it deliberately"
        )

    used_identities = set(ALREADY_USED_IMAGES)
    summary: dict[str, list[dict[str, object]]] = {}

    for damage_class in REMAINING_CLASSES:
        images = pick_distinct_labeled_images(
            split, damage_class, count=2, exclude=frozenset(used_identities)
        )
        used_identities.update(image.identity for image in images)

        proxy_word = CLASS_PROXY_WORDS[damage_class]
        class_summary: list[dict[str, object]] = []
        print(
            f"##### class={damage_class!r} proxy={proxy_word!r} "
            f"images={[i.identity for i in images]} #####"
        )
        for image in images:
            record = run_image(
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
            outcome = evaluate_decision_rule(record, proxy_word, layer=DECISION_RULE_LAYER)
            print(
                f"  decision rule for {image.identity}: passed={outcome.passed_count}/4 {outcome}"
            )
            class_summary.append(
                {
                    "image": image.identity,
                    "real_value": outcome.real_value,
                    "blank_value": outcome.blank_value,
                    "shuffled_value": outcome.shuffled_value,
                    "paraphrase_value": outcome.paraphrase_value,
                    "random_label_values": outcome.random_label_values,
                    "check_1_beats_blank": outcome.check_1_beats_blank,
                    "check_2_beats_shuffled": outcome.check_2_beats_shuffled,
                    "check_3_survives_paraphrase": outcome.check_3_survives_paraphrase,
                    "check_4_beats_random_labels": outcome.check_4_beats_random_labels,
                    "losing_random_labels": list(outcome.losing_random_labels),
                    "passed_count": outcome.passed_count,
                }
            )
        summary[damage_class] = class_summary

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    summary_path = results_dir / "remaining-classes-decision-rule-summary.json"
    with summary_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote decision-rule summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
