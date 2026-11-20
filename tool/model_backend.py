"""Model backend abstraction. One implementation today, LocalQwenBackend,
wrapping vlm_jspace's and members/alex_wu's already-verified model-loading
and ablation code (nothing here reimplements the math). A future
RemoteBackend would implement the same interface against a hosted
inference service -- no tab would need to change to use it. See
docs/neuron-tool-architecture.md.
"""

from __future__ import annotations

import random
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from typing import Any, Protocol, cast

import torch
from PIL import Image
from torch import Tensor, nn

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

# Same unprimed self-explanation prompt demo_server.py used -- deliberately
# doesn't reference any prior answer, so the model reports what it actually
# thinks instead of justifying a premise handed to it.
DEFAULT_DESCRIBE_PROMPT = (
    "Look at the damage on the car in this image. Choose ONE of these "
    "damage types -- crack, dent, scratch, glass shatter, lamp broken, "
    "tire flat -- and in one or two short sentences, explain what about "
    "the image makes you think that."
)


class ModelBusyError(Exception):
    """Raised when a second request tries to touch the model while another
    is still in flight."""


class JobCancelled(Exception):
    """Raised inside a multi-step backend call (rank_neurons' per-neuron
    loop) when the caller's should_cancel() reports a cancellation request.
    A single already-in-flight forward/generate call still can't be
    interrupted mid-call -- this only stops the loop from starting its
    NEXT step, same honesty limit tool/tabs/neuron_explorer/jobs.py
    documents for job cancellation generally."""


# PyTorch's MPS (Apple GPU) backend is not safe for two threads to submit
# work to the same model concurrently -- demo_server.py documented a real
# crash (a low-level Metal assertion failure) from exactly this. One
# process-wide lock, shared by every endpoint in every tab that touches a
# model (direct calls and the background job queue alike), and a second
# caller gets an immediate "busy" error instead of silently queuing --
# same choice demo_server.py made, so a stray double-click can't stack up
# GPU work either.
MODEL_BUSY_LOCK = threading.Lock()


@contextmanager
def model_busy_guard():
    if not MODEL_BUSY_LOCK.acquire(blocking=False):
        raise ModelBusyError("the model is busy with another request -- wait for it to finish")
    try:
        yield
    finally:
        MODEL_BUSY_LOCK.release()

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
        self,
        image: Image.Image,
        *,
        target_class: str,
        layer: int = DEFAULT_LAYER,
        top_k: int = 20,
        log: Callable[[str], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[NeuronScore]:
        """log, if given, is called once per candidate as its solo-ablation
        direction is checked (the real, per-neuron forward-pass loop, not
        just the cheap gradient ranking) -- lets a caller stream progress
        instead of waiting in silence through up to top_k forward passes.
        should_cancel, if given, is checked before each candidate; a True
        result raises JobCancelled instead of starting that candidate's
        forward pass (an already-started one still runs to completion)."""
        ...

    def generate_explanation(
        self,
        image: Image.Image,
        *,
        closed_neurons: dict[int, list[int]] | None = None,
        prompt_text: str = DEFAULT_DESCRIBE_PROMPT,
    ) -> str:
        """Unprimed free-text generation: pick a class and explain why, in
        the model's own words -- a third read-out channel alongside the
        forced-choice logprobs, not derived from them. closed_neurons
        applies for the whole generation (every decoding step), not just
        one forward pass."""
        ...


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
        self,
        image: Image.Image,
        *,
        target_class: str,
        layer: int = DEFAULT_LAYER,
        top_k: int = 20,
        log: Callable[[str], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[NeuronScore]:
        rng = random.Random(self._seed_for(image, None) ^ hash(target_class) ^ layer)
        candidates = rng.sample(range(INTERMEDIATE_SIZE), top_k)
        scores = []
        for i, n in enumerate(candidates, start=1):
            if should_cancel and should_cancel():
                raise JobCancelled()
            delta = rng.uniform(-2.0, 2.0)
            if log:
                direction = "promotes" if delta > 0 else "suppresses"
                log(f"  [{i}/{len(candidates)}] neuron {n}: solo ablation (mock) -> {direction} (delta={delta:+.4f})")
            scores.append(NeuronScore(neuron_id=n, delta=delta))
        scores.sort(key=lambda s: -abs(s.delta))
        return scores

    def generate_explanation(
        self,
        image: Image.Image,
        *,
        closed_neurons: dict[int, list[int]] | None = None,
        prompt_text: str = DEFAULT_DESCRIBE_PROMPT,
    ) -> str:
        closed_key = tuple(sorted((closed_neurons or {}).get(DEFAULT_LAYER, [])))
        seed = hash((image.tobytes()[:256], closed_key, prompt_text)) & 0xFFFFFFFF
        rng = random.Random(seed)
        fake_class = rng.choice(CLASSES)
        return (
            f"(mock-remote explanation, not a real model output) this looks like {fake_class} "
            f"to synthetic-reasoner-{seed % 1000}, based on simulated pattern cues."
        )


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
        self.tokenizer = self.processor.tokenizer  # type: ignore[attr-defined]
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
        self,
        image: Image.Image,
        *,
        target_class: str,
        layer: int = DEFAULT_LAYER,
        top_k: int = 20,
        log: Callable[[str], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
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
        for i, n in enumerate(candidates, start=1):
            if should_cancel and should_cancel():
                raise JobCancelled()
            solo = joint_ablate_neurons_logprob(
                self.model, prepared, self.architecture, layer=layer,
                neuron_indices=[n], target_token_ids=target_tokens, device=self.device,
            )
            delta = baseline - solo
            if log:
                direction = "promotes" if delta > 0 else "suppresses"
                log(f"  [{i}/{len(candidates)}] layer {layer}, neuron {n}: solo ablation -> {direction} (delta={delta:+.4f})")
            scores.append(NeuronScore(neuron_id=n, delta=delta))
        scores.sort(key=lambda s: -abs(s.delta))
        return scores

    def _ablated_generate(
        self, neuron_indices: list[int], inputs: dict, max_new_tokens: int, layer: int
    ) -> Tensor:
        """Runs model.generate() with neuron_indices zeroed at EVERY
        generation step, not just one forward pass -- same hook pattern as
        demo_server.py's ablated_generate, needed to see whether the
        model's own free-text output changes once those neurons are gone.
        An empty neuron_indices list still registers the (no-op) hook
        rather than branching around it, so the generate() call path is
        identical whether or not anything is actually closed.
        """
        mlp = cast(nn.Module, self.architecture.decoder_blocks[layer].mlp)
        down_proj = cast(nn.Module, mlp.down_proj)
        index_tensor = torch.tensor(neuron_indices, dtype=torch.long)

        def zero_neurons(_module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            if len(neuron_indices) == 0:
                return args
            ablated = args[0].clone()
            ablated[..., index_tensor] = 0.0
            return (ablated, *args[1:])

        handle = down_proj.register_forward_pre_hook(zero_neurons)
        try:
            with torch.no_grad():
                generate = cast(Any, self.model.generate)
                return cast(Tensor, generate(**inputs, max_new_tokens=max_new_tokens))
        finally:
            handle.remove()

    def generate_explanation(
        self,
        image: Image.Image,
        *,
        closed_neurons: dict[int, list[int]] | None = None,
        prompt_text: str = DEFAULT_DESCRIBE_PROMPT,
    ) -> str:
        # Uses its own prepared input, not self.prepare()'s cached one --
        # the describe prompt differs from the forced-choice prompt, so
        # this is a genuinely separate vision-encoder + text pass.
        prepared = prepare_qwen_input(self.processor, self.model.config, prompt_text, image=image)
        prepared_dev = prepared.on(self.device)
        input_length = prepared_dev["input_ids"].shape[1]
        neuron_indices = (closed_neurons or {}).get(DEFAULT_LAYER, [])
        generated = self._ablated_generate(neuron_indices, prepared_dev, max_new_tokens=80, layer=DEFAULT_LAYER)
        text = self.tokenizer.batch_decode(generated[:, input_length:], skip_special_tokens=True)[0]
        return text.strip()
