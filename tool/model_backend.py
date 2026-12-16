"""Model backend abstraction. One implementation today, LocalQwenBackend,
wrapping vlm_jspace's and members/alex_wu's already-verified model-loading
and ablation code (nothing here reimplements the math). A future
RemoteBackend would implement the same interface against a hosted
inference service -- no tab would need to change to use it. See
tool/docs/neuron-tool-architecture.md.
"""

from __future__ import annotations

import hashlib
import os
import random
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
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

# Word Swap's default layers (inclusive, 0-based). Same start as
# demo_app_swap_local.py's 10-35, but the last layer (35) is left alone.
DEFAULT_SWAP_RANGE = (10, 34)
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


N_RANDOM_DRAWS = (
    3  # fewer than the validated probe scripts' 5, to keep a batch run responsive in one request
)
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

# Opt-in (MODEL_4BIT=1): load the checkpoint in 4-bit NF4, the same setup as
# demo_app_swap_local.py, so it fits on an 8 GB GPU. Off by default because
# quantization shifts the numbers slightly: don't compare neuron scores or
# logprobs from a 4-bit run with results recorded in bfloat16.
QUANTIZE_4BIT = os.environ.get("MODEL_4BIT", "").strip().lower() in {"1", "true", "yes"}
_MAX_CACHED_ANSWERS = 12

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

    def ask_direct(
        self, image: Image.Image, prompt_text: str, max_new_tokens: int = 64
    ) -> dict[str, Any]:
        """Plain free-text generation with no ablation and no swap. Returns
        {"answer": str, "truncated": bool}."""
        ...

    def raw_prompt_text(self, prompt_text: str) -> str:
        """The exact chat-template text the model receives, for display."""
        ...

    def run_word_swap(
        self,
        image: Image.Image,
        *,
        prompt_text: str,
        source_word: str,
        target_word: str,
        lo: int,
        hi: int,
        max_new_tokens: int = 64,
    ) -> dict[str, Any]:
        """Swap source word for target word inside the hidden states across
        layers lo..hi, then answer again -- see tool/tabs/word_swap."""
        ...


class MockRemoteBackend:
    """Demo-only stub proving the ModelBackend swap actually works -- it is
    NOT real inference and never calls any model, local or hosted. There is
    no real remote inference service for this project to point at yet (see
    tool/docs/neuron-tool-architecture.md's non-goals), so a real RemoteBackend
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
        self.num_layers = (
            36  # matches Qwen2.5-VL-3B's real decoder depth, for UI slider bounds only
        )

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
                log(
                    f"  [{i}/{len(candidates)}] neuron {n}: solo ablation (mock) -> {direction} (delta={delta:+.4f})"  # noqa: E501
                )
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

    def default_swap_range(self) -> tuple[int, int]:
        return DEFAULT_SWAP_RANGE

    def ask_direct(
        self, image: Image.Image, prompt_text: str, max_new_tokens: int = 64
    ) -> dict[str, Any]:
        seed = hash((image.tobytes()[:256], prompt_text)) & 0xFFFFFFFF
        fake_class = random.Random(seed).choice(CLASSES)
        return {
            "answer": f"(mock-remote answer, not a real model output) this looks like {fake_class}.",  # noqa: E501
            "truncated": False,
        }

    def raw_prompt_text(self, prompt_text: str) -> str:
        return f"(mock-remote backend: no real chat template) {prompt_text}"

    def run_word_swap(
        self,
        image: Image.Image,
        *,
        prompt_text: str,
        source_word: str,
        target_word: str,
        lo: int,
        hi: int,
        max_new_tokens: int = 64,
    ) -> dict[str, Any]:
        seed = (
            hash((image.tobytes()[:256], prompt_text, source_word, target_word, lo, hi))
            & 0xFFFFFFFF
        )
        rng = random.Random(seed)
        lo, hi = sorted((int(lo), int(hi)))
        before_src, before_tgt = rng.uniform(0.2, 0.6), rng.uniform(0.05, 0.3)
        after_src, after_tgt = rng.uniform(0.0, 0.2), rng.uniform(0.4, 0.8)

        def fake_tracked(src_p: float, tgt_p: float) -> list[list[float]]:
            return [
                [
                    src_p
                    + (0 if i < lo else (i - lo) / max(hi - lo, 1) * (after_src - before_src)),
                    tgt_p
                    + (0 if i < lo else (i - lo) / max(hi - lo, 1) * (after_tgt - before_tgt)),
                ]
                for i in range(self.num_layers)
            ]

        fake_top = [[["(mock)", 1.0]]] * self.num_layers
        return {
            "before_text": f"(mock-remote answer, not real) this looks like {source_word or CLASSES[0]}.",  # noqa: E501
            "after_text": f"(mock-remote answer, not real) this looks like {target_word or CLASSES[1]}.",  # noqa: E501
            "before_truncated": False,
            "after_truncated": False,
            "source_word": source_word,
            "target_word": target_word,
            "source_token": source_word,
            "target_token": target_word,
            "found": True,
            "position": 0,
            "layers": [lo, hi],
            "num_layers": self.num_layers,
            "before_tracked": fake_tracked(before_src, before_tgt),
            "after_tracked": fake_tracked(after_src, after_tgt),
            "before_top": fake_top,
            "after_top": fake_top,
        }


def _load_qwen_4bit(device: torch.device, compute_dtype: torch.dtype) -> nn.Module:
    """PINNED_QWEN_3B in 4-bit NF4. Same checkpoint and revision as
    load_qwen_model(); only the weight storage differs."""
    if device.type != "cuda":
        raise RuntimeError("MODEL_4BIT=1 needs a CUDA GPU and a CUDA build of PyTorch")
    from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    load = cast(Any, Qwen2_5_VLForConditionalGeneration.from_pretrained)
    model = cast(
        nn.Module,
        load(
            PINNED_QWEN_3B.model_id,
            revision=PINNED_QWEN_3B.model_revision,
            dtype=compute_dtype,
            device_map=device,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_quant_type="nf4"
            ),
        ),
    )
    model.eval().requires_grad_(False)
    return model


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
        if QUANTIZE_4BIT:
            self.model = _load_qwen_4bit(self.device, dtype)
        else:
            self.model = load_qwen_model(PINNED_QWEN_3B, device=self.device, dtype=dtype)
        # (image, prompt, max tokens) -> the model's own answer, oldest dropped first
        self._answers: dict[tuple[str, str, int], tuple[PreparedQwenInput, list[int]]] = {}
        self.architecture = inspect_qwen_architecture(self.model)
        self.tokenizer = self.processor.tokenizer  # type: ignore[attr-defined]
        self.num_layers = len(self.architecture.decoder_blocks)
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
                self.model,
                prepared,
                self.architecture,
                layer=DEFAULT_LAYER,
                neuron_indices=neuron_indices,
                target_token_ids=tok_ids,
                device=self.device,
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
                self.model,
                prepared,
                self.architecture,
                layer=layer,
                target_token_ids=target_tokens,
                device=self.device,
            )
        candidates = top_k_neuron_indices(gradients, top_k)
        baseline = joint_ablate_neurons_logprob(
            self.model,
            prepared,
            self.architecture,
            layer=layer,
            neuron_indices=[],
            target_token_ids=target_tokens,
            device=self.device,
        )
        scores = []
        for i, n in enumerate(candidates, start=1):
            if should_cancel and should_cancel():
                raise JobCancelled()
            solo = joint_ablate_neurons_logprob(
                self.model,
                prepared,
                self.architecture,
                layer=layer,
                neuron_indices=[n],
                target_token_ids=target_tokens,
                device=self.device,
            )
            delta = baseline - solo
            if log:
                direction = "promotes" if delta > 0 else "suppresses"
                log(
                    f"  [{i}/{len(candidates)}] layer {layer}, neuron {n}: solo ablation -> {direction} (delta={delta:+.4f})"  # noqa: E501
                )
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
        generated = self._ablated_generate(
            neuron_indices, prepared_dev, max_new_tokens=80, layer=DEFAULT_LAYER
        )
        text = self.tokenizer.batch_decode(generated[:, input_length:], skip_special_tokens=True)[0]
        return text.strip()

    def default_swap_range(self) -> tuple[int, int]:
        """Inclusive layer range the Word Swap tab starts with."""
        return DEFAULT_SWAP_RANGE

    def ask_direct(
        self, image: Image.Image, prompt_text: str, max_new_tokens: int = 64
    ) -> dict[str, Any]:
        """Plain greedy free-text generation, no ablation -- the "before"
        half of a word swap, and also useful on its own to see what the
        model says before picking a word to replace."""
        _, ids = self._baseline(image, prompt_text, max_new_tokens)
        return {
            "answer": self.tokenizer.decode(ids, skip_special_tokens=True).strip(),
            "truncated": len(ids) >= max_new_tokens,
        }

    def _baseline(
        self, image: Image.Image, prompt_text: str, max_new_tokens: int
    ) -> tuple[PreparedQwenInput, list[int]]:
        """Model inputs plus the unswapped greedy answer, cached so a swap
        right after Ask doesn't generate the same answer again. Mirrors
        demo_app_swap_local.py's baseline(), but keeps the inputs on the CPU."""
        digest = hashlib.sha256(f"{image.mode}{image.size}".encode() + image.tobytes()).hexdigest()
        key = (digest, prompt_text, max_new_tokens)
        if key not in self._answers:
            prepared = prepare_qwen_input(
                self.processor, self.model.config, prompt_text, image=image
            )
            ids = self._greedy_generate_ids(prepared.on(self.device), max_new_tokens)
            while len(self._answers) >= _MAX_CACHED_ANSWERS:
                self._answers.pop(next(iter(self._answers)))
            self._answers[key] = (prepared, ids)
        return self._answers[key]

    def raw_prompt_text(self, prompt_text: str) -> str:
        """The exact chat-template text the model receives for a text-only
        preview (no real image tensor needed) -- same string
        demo_app_swap_local.py's chat_text() builds, for the "exactly what
        the model receives" accordion."""
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}
        ]
        return cast(
            str,
            self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ),
        )

    def _greedy_generate_ids(self, inputs: dict[str, Tensor], max_new_tokens: int) -> list[int]:
        with torch.no_grad():
            generate = cast(Any, self.model.generate)
            out = generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        ids = cast(list[int], out[0, inputs["input_ids"].shape[1] :].tolist())
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        for i, token_id in enumerate(ids):
            if token_id in eos_ids:
                return ids[:i]
        return ids

    def _word_direction(self, token_id: int) -> Tensor:
        """Normalized row of the output embedding (lm_head) for one token --
        the "direction" a word swap moves the hidden state towards or away
        from. Same definition as demo_app_swap_local.py's word_direction()."""
        weight = cast(Any, self.model.get_output_embeddings()).weight[token_id].detach().float()
        return weight / weight.norm()

    @contextmanager
    def _swap_hooks(self, src_id: int, tgt_id: int, layers: list[int]):
        """h <- h - (h.s)s + (h.s)t at every position, for every listed
        decoder block's output -- identical formula and hook point as
        demo_app_swap_local.py's apply_swap()/swap_hooks(), just registered
        on this backend's already-loaded model instead of a second one."""
        source, target = self._word_direction(src_id), self._word_direction(tgt_id)

        def hook(_module: nn.Module, _args: tuple[Tensor, ...], out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            s = source.to(h.device, h.dtype)
            t = target.to(h.device, h.dtype)
            coeff = (h * s).sum(-1, keepdim=True)
            edited = h - coeff * s + coeff * t
            return (edited, *out[1:]) if isinstance(out, tuple) else edited

        handles = [self.architecture.decoder_blocks[i].register_forward_hook(hook) for i in layers]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def _token_ids_for(self, text: str) -> list[int]:
        return cast(list[int], self.tokenizer(text, add_special_tokens=False).input_ids)

    def _token_str(self, token_id: int) -> str:
        return cast(str, self.tokenizer.decode([int(token_id)]))

    def _find_word(self, ids: list[int], word: str) -> tuple[int | None, str]:
        """Where `word` first occurs in the generated answer, and in which
        token form -- "crack", " crack" and "Crack" are different tokens,
        so the form the model actually wrote is the one to swap. Mirrors
        demo_app_swap_local.py's find_word()."""
        best: tuple[int | None, str] = (None, word)
        for candidate in dict.fromkeys([word, word.lower(), word[:1].upper() + word[1:]]):
            for form in (candidate, " " + candidate):
                token_ids = self._token_ids_for(form)
                if not token_ids:
                    continue
                match = next(
                    (
                        i
                        for i in range(len(ids) - len(token_ids) + 1)
                        if ids[i : i + len(token_ids)] == token_ids
                    ),
                    None,
                )
                if match is not None and (best[0] is None or match < best[0]):
                    best = (match, form)
        return best

    def _lens_readout(
        self, inputs: dict[str, Tensor], track_ids: list[int], top_k: int = 3
    ) -> dict[str, Any]:
        """Logit lens (final norm + lm_head) of every decoder layer's output
        at the last position, same readout demo_app_swap_local.py's
        lens_readout() plots -- run this once with no swap hooks active and
        once with _swap_hooks() active to get the before/after curves."""
        captured: dict[int, Tensor] = {}

        def capture(index: int) -> Callable[[nn.Module, tuple[Tensor, ...], Any], None]:
            def hook(_module: nn.Module, _args: tuple[Tensor, ...], out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                captured[index] = h[0, -1].detach()

            return hook

        handles = [
            block.register_forward_hook(capture(i))
            for i, block in enumerate(self.architecture.decoder_blocks)
        ]
        try:
            with torch.no_grad():
                self.model(**inputs)
        finally:
            for handle in handles:
                handle.remove()

        final_norm = self.architecture.final_norm
        lm_head = cast(Any, self.model.get_output_embeddings())
        with torch.no_grad():
            hidden = torch.stack([captured[i] for i in range(self.num_layers)])
            normed = final_norm(hidden.to(cast(Tensor, final_norm.weight).dtype))
            probs = lm_head(normed.to(cast(Tensor, lm_head.weight).dtype)).float().softmax(-1)
            top = probs.topk(top_k, dim=-1)
        return {
            "tracked": probs[:, track_ids].cpu().tolist(),
            "top": [
                [[self._token_str(token_id), float(p)] for p, token_id in zip(pv, tv, strict=True)]
                for pv, tv in zip(top.values.tolist(), top.indices.tolist(), strict=True)
            ],
        }

    def run_word_swap(
        self,
        image: Image.Image,
        *,
        prompt_text: str,
        source_word: str,
        target_word: str,
        lo: int,
        hi: int,
        max_new_tokens: int = 64,
    ) -> dict[str, Any]:
        """Swap source -> target at every position of layers lo..hi, then
        answer again -- the whole experiment demo_app_swap_local.py runs,
        reusing this backend's one resident model instead of loading a
        second, separately-quantized copy."""
        source_word, target_word = source_word.strip(), target_word.strip()
        prepared, before_ids = self._baseline(image, prompt_text, max_new_tokens)
        inputs = prepared.on(self.device)
        before_text = self.tokenizer.decode(before_ids, skip_special_tokens=True).strip()

        position, source_form = self._find_word(before_ids, source_word)
        target_form = target_word
        if source_form.lstrip()[:1].isupper() and source_word[:1].islower():
            target_form = target_form[:1].upper() + target_form[1:]
        if source_form.startswith(" "):
            target_form = " " + target_form

        source_ids, target_ids = self._token_ids_for(source_form), self._token_ids_for(target_form)
        if not source_ids or not target_ids:
            raise ValueError(f"could not tokenize {source_word!r} or {target_word!r}")
        src_id, tgt_id = source_ids[0], target_ids[0]
        if src_id == tgt_id:
            raise ValueError(
                f"{source_word!r} and {target_word!r} start with the same token -- pick a different word."  # noqa: E501
            )

        lo, hi = sorted((int(lo), int(hi)))
        layers = list(range(lo, hi + 1))

        with self._swap_hooks(src_id, tgt_id, layers):
            after_ids = self._greedy_generate_ids(inputs, max_new_tokens)
        after_text = self.tokenizer.decode(after_ids, skip_special_tokens=True).strip()

        readout_inputs = dict(inputs)
        prefix = before_ids[: position or 0]
        if prefix:
            extra = torch.tensor(
                [prefix], device=inputs["input_ids"].device, dtype=inputs["input_ids"].dtype
            )
            readout_inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
            readout_inputs["attention_mask"] = torch.cat(
                [inputs["attention_mask"], torch.ones_like(extra)], dim=1
            )
            # must stay as long as input_ids; 0 = text token
            readout_inputs["mm_token_type_ids"] = torch.cat(
                [inputs["mm_token_type_ids"], torch.zeros_like(extra)], dim=1
            )

        before_lens = self._lens_readout(readout_inputs, [src_id, tgt_id])
        with self._swap_hooks(src_id, tgt_id, layers):
            after_lens = self._lens_readout(readout_inputs, [src_id, tgt_id])

        return {
            "before_text": before_text,
            "after_text": after_text,
            "before_truncated": len(before_ids) >= max_new_tokens,
            "after_truncated": len(after_ids) >= max_new_tokens,
            "source_word": source_word,
            "target_word": target_word,
            "source_token": self._token_str(src_id),
            "target_token": self._token_str(tgt_id),
            "found": position is not None,
            "position": position or 0,
            "layers": [lo, hi],
            "num_layers": self.num_layers,
            "before_tracked": before_lens["tracked"],
            "after_tracked": after_lens["tracked"],
            "before_top": before_lens["top"],
            "after_top": after_lens["top"],
        }
