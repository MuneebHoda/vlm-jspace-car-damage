"""Model backend abstraction. One implementation today, LocalQwenBackend,
wrapping vlm_jspace's and members/alex_wu's already-verified model-loading
and ablation code (nothing here reimplements the math). A future
RemoteBackend would implement the same interface against a hosted
inference service -- no tab would need to change to use it. See
docs/neuron-tool-architecture.md.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3a_neuron_attribution import top_k_neuron_indices
from members.alex_wu.experiments.stage3e_two_word_neuron_attribution import (
    joint_ablate_neurons_logprob,
    joint_neuron_gradients,
)
from members.alex_wu.private.scratch_neuron_heatmap_demo import TARGET_TOKEN_SEQUENCES
from vlm_jspace.config import load_config
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

DEFAULT_LAYER = 34  # matches scratch_neuron_heatmap_demo.DEMO_LAYER and every probe script
INTERMEDIATE_SIZE = 11008  # Qwen2.5-VL-3B's MLP width, same constant every probe script uses
CLASSES: list[str] = list(TARGET_TOKEN_SEQUENCES.keys())

N_RANDOM_DRAWS = 3  # fewer than the validated probe scripts' 5, to keep a batch run responsive in one request
BATCH_RANDOM_SEED = 0


def sample_random_neuron_ids(rng: random.Random, exclude: set[int], count: int) -> list[int]:
    """Same-size random-neuron-set draw used by every batch-style control in
    this tool. Shared here (not duplicated per tab) so both tabs' random
    controls stay identical by construction.
    """
    return rng.sample([i for i in range(INTERMEDIATE_SIZE) if i not in exclude], count)

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

_REPO_ROOT = Path(__file__).parent.parent
_DEV_CONFIG_PATH = _REPO_ROOT / "members" / "alex_wu" / "experiments" / "dev-alex.toml"


@dataclass(frozen=True)
class NeuronScore:
    neuron_id: int
    delta: float  # positive = supportive (closing it hurts the target class); negative = inhibitory


class ModelBackend(Protocol):
    def predict(
        self, image: Image.Image, *, closed_neurons: dict[int, list[int]] | None = None
    ) -> dict[str, float]: ...

    def rank_neurons(
        self, image: Image.Image, *, target_class: str, layer: int = DEFAULT_LAYER, top_k: int = 20
    ) -> list[NeuronScore]: ...


class MockRemoteBackend:
    """Demo-only stub proving the ModelBackend swap actually works -- it is
    NOT real inference and never calls any model, local or hosted. There is
    no real remote inference service for this project to point at yet (see
    docs/neuron-tool-architecture.md's non-goals), so a real RemoteBackend
    can't be built honestly today. This exists so the architecture claim
    ("point the same interface at a hosted service instead of local
    weights, no tab changes") is demonstrable, not just asserted: set
    MODEL_BACKEND=mock-remote (tool/app.py reads it at startup) and every
    tab keeps working, visibly fed by this instead of LocalQwenBackend.

    Returns deterministic, clearly-synthetic logprobs -- seeded from the
    image bytes and the closed-neuron set, so the same inputs always
    produce the same fake output (repeatable for a demo), but never
    mistakable for a real prediction once you look at where the numbers
    came from.
    """

    def __init__(self) -> None:
        self.prompt = "(mock-remote backend: no real prompt is sent anywhere)"

    def _seed_for(self, image: Image.Image, closed_neurons: dict[int, list[int]] | None) -> int:
        closed_key = tuple(sorted((closed_neurons or {}).get(DEFAULT_LAYER, [])))
        return hash((image.tobytes()[:256], closed_key)) & 0xFFFFFFFF

    def prepare(self, image: Image.Image) -> Image.Image:
        return image

    def predict_prepared(
        self, prepared: Image.Image, *, closed_neurons: dict[int, list[int]] | None = None
    ) -> dict[str, float]:
        rng = random.Random(self._seed_for(prepared, closed_neurons))
        return {cls: -rng.uniform(0.1, 12.0) for cls in CLASSES}

    def predict(
        self, image: Image.Image, *, closed_neurons: dict[int, list[int]] | None = None
    ) -> dict[str, float]:
        return self.predict_prepared(self.prepare(image), closed_neurons=closed_neurons)

    def rank_neurons(
        self, image: Image.Image, *, target_class: str, layer: int = DEFAULT_LAYER, top_k: int = 20
    ) -> list[NeuronScore]:
        rng = random.Random(self._seed_for(image, None) ^ hash(target_class) ^ layer)
        candidates = rng.sample(range(INTERMEDIATE_SIZE), top_k)
        scores = [NeuronScore(neuron_id=n, delta=rng.uniform(-2.0, 2.0)) for n in candidates]
        scores.sort(key=lambda s: -abs(s.delta))
        return scores


class LocalQwenBackend:
    """Loads the model ONCE at construction and keeps it resident -- reloading
    per request would be unusably slow (same reasoning as demo_server.py's
    DemoState). Only supports ablating one layer at a time (DEFAULT_LAYER),
    matching every existing probe script's scope.
    """

    def __init__(self) -> None:
        config = load_config(_DEV_CONFIG_PATH)
        if config.paths.cardd_root is None:
            raise RuntimeError("set CARDD_ROOT before starting the tool")
        self.device = resolve_device(config.model.device)
        dtype = _TORCH_DTYPES[config.model.dtype]
        self.processor = load_qwen_processor(PINNED_QWEN_3B)
        self.model = load_qwen_model(PINNED_QWEN_3B, device=self.device, dtype=dtype)
        self.architecture = inspect_qwen_architecture(self.model)
        labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
        self.prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    def prepare(self, image: Image.Image) -> PreparedQwenInput:
        """Runs the vision encoder once for this image. Reuse the result
        across several predict_prepared() calls on the same image (e.g. a
        baseline, a targeted ablation, and N random-control draws) instead
        of calling predict() repeatedly, which would redo this every time.
        """
        return prepare_qwen_input(self.processor, self.model.config, self.prompt, image=image)

    def predict_prepared(
        self, prepared: PreparedQwenInput, *, closed_neurons: dict[int, list[int]] | None = None
    ) -> dict[str, float]:
        neuron_indices = (closed_neurons or {}).get(DEFAULT_LAYER, [])
        logprobs: dict[str, float] = {}
        for cls, tok_ids in TARGET_TOKEN_SEQUENCES.items():
            logprobs[cls] = joint_ablate_neurons_logprob(
                self.model, prepared, self.architecture, layer=DEFAULT_LAYER,
                neuron_indices=neuron_indices, target_token_ids=tok_ids, device=self.device,
            )
        return logprobs

    def predict(
        self, image: Image.Image, *, closed_neurons: dict[int, list[int]] | None = None
    ) -> dict[str, float]:
        return self.predict_prepared(self.prepare(image), closed_neurons=closed_neurons)

    def rank_neurons(
        self, image: Image.Image, *, target_class: str, layer: int = DEFAULT_LAYER, top_k: int = 20
    ) -> list[NeuronScore]:
        prepared = self.prepare(image)
        target_tokens = TARGET_TOKEN_SEQUENCES[target_class]
        with torch.enable_grad():
            gradients = joint_neuron_gradients(
                self.model, prepared, self.architecture, layer=layer,
                target_token_ids=target_tokens, device=self.device,
            )
        candidates = top_k_neuron_indices(gradients, top_k)
        baseline = joint_ablate_neurons_logprob(
            self.model, prepared, self.architecture, layer=layer,
            neuron_indices=[], target_token_ids=target_tokens, device=self.device,
        )
        scores = []
        for n in candidates:
            solo = joint_ablate_neurons_logprob(
                self.model, prepared, self.architecture, layer=layer,
                neuron_indices=[n], target_token_ids=target_tokens, device=self.device,
            )
            scores.append(NeuronScore(neuron_id=n, delta=baseline - solo))
        scores.sort(key=lambda s: -abs(s.delta))
        return scores
