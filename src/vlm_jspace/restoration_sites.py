"""Experiment A v1: independent numerical, complete-answer and behavioral endpoints."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from typing import Any, cast

import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from .data.cardd import EXPECTED_DAMAGE_CLASSES, DamageClass
from .experiments import (
    DECODING,
    PROMPTS,
    ExperimentRuntime,
    parse_prediction,
    prepared_input_hash,
    slice_generated,
)
from .followup import CANONICAL, batch_scoring_inputs
from .models import PreparedQwenInput, ResidualHookSpec, scoped_decoder_residual_hooks
from .models.qwen_vl import prepare_qwen_input
from .models.restoration import (
    RestorationSite,
    RestorationTrace,
    restoration_hooks,
    verify_alignment,
)

FOCAL: DamageClass = "lamp broken"


def canonical_answer(labels: Sequence[str]) -> str:
    """Serialize exact class names in the frozen CarDD taxonomy order, without spaces."""
    import json

    if set(labels) - set(EXPECTED_DAMAGE_CLASSES) or len(set(labels)) != len(labels):
        raise ValueError("canonical answer requires unique CarDD labels")
    return json.dumps(
        {"labels": [label for label in EXPECTED_DAMAGE_CLASSES if label in labels]},
        separators=(",", ":"),
        ensure_ascii=False,
    )


def answer_candidates(true_labels: Sequence[str], clean_labels: Sequence[str]) -> dict[str, str]:
    if FOCAL not in true_labels or FOCAL not in clean_labels:
        raise ValueError("paired candidates require an annotated and clean-reported lamp")
    return {
        **{f"single:{label}": text for label, text in CANONICAL.items()},
        "annotated": canonical_answer(true_labels),
        "annotated_without_lamp": canonical_answer(
            [label for label in true_labels if label != FOCAL]
        ),
        "clean_report": canonical_answer(clean_labels),
        "clean_report_without_lamp": canonical_answer(
            [label for label in clean_labels if label != FOCAL]
        ),
    }


def logit_comparison(clean: Tensor, changed: Tensor) -> dict[str, Any]:
    clean, changed = clean.detach().float(), changed.detach().float()
    left, right = F.log_softmax(clean, dim=-1), F.log_softmax(changed, dim=-1)
    return {
        "max_abs_logit_error": float((clean - changed).abs().max()),
        "rms_logit_error": float((clean - changed).square().mean().sqrt()),
        "kl_clean_to_changed": max(0.0, float((left.exp() * (left - right)).sum())),
        "argmax_equal": int(clean.argmax()) == int(changed.argmax()),
        "top_token_ids": torch.unique(
            torch.cat(
                (
                    clean.topk(min(10, clean.numel())).indices,
                    changed.topk(min(10, changed.numel())).indices,
                )
            )
        ).tolist(),
    }


@contextmanager
def _intervention(
    runtime: ExperimentRuntime,
    site: RestorationSite | None,
    states: Mapping[int, Tensor] | None = None,
    *,
    zero: bool = False,
) -> Iterator[RestorationTrace]:
    if site is None:
        yield RestorationTrace()
    else:
        with restoration_hooks(
            runtime.architecture.decoder_blocks, [site], clean_states=states, zero=zero
        ) as trace:
            yield trace


def _trace_summary(trace: RestorationTrace) -> dict[str, Any]:
    return {
        "calls": trace.calls,
        "verified_calls": trace.verified_calls,
        "max_state_error": trace.max_state_error,
        "max_unselected_error": trace.max_unselected_error,
    }


@torch.inference_mode()
def prefill(
    runtime: ExperimentRuntime,
    prepared: PreparedQwenInput,
    *,
    layers: Sequence[int] = (),
    site: RestorationSite | None = None,
    states: Mapping[int, Tensor] | None = None,
    zero: bool = False,
) -> tuple[Tensor, dict[int, Tensor], dict[str, Any]]:
    specs = [ResidualHookSpec(f"capture_{layer}", layer) for layer in layers]
    capture = (
        scoped_decoder_residual_hooks(runtime.architecture.decoder_blocks, specs)
        if specs
        else nullcontext(None)
    )
    with _intervention(runtime, site, states, zero=zero) as trace, capture as captured:
        index = prepared.positions.pre_generation.to(runtime.device)
        output = cast(Any, runtime.model)(
            **prepared.on(runtime.device), use_cache=False, logits_to_keep=index
        )
    logits = output.logits[0, 0].float().cpu()
    result = (
        {}
        if captured is None
        else {layer: captured.activations[f"capture_{layer}"][0].clone() for layer in layers}
    )
    return logits, result, _trace_summary(trace)


@torch.inference_mode()
def generate(
    runtime: ExperimentRuntime,
    prepared: PreparedQwenInput,
    *,
    site: RestorationSite | None = None,
    states: Mapping[int, Tensor] | None = None,
    zero: bool = False,
) -> dict[str, Any]:
    inputs = prepared.on(runtime.device)
    with _intervention(runtime, site, states, zero=zero) as trace:
        generated = cast(Any, runtime.model).generate(**inputs, **DECODING, use_cache=False)
    ids = slice_generated(generated, inputs["input_ids"]).tolist()
    text = cast(Any, runtime.processor).tokenizer.decode(ids, skip_special_tokens=True)
    labels, parsed, error = parse_prediction(text)
    return {
        "generated_text": text,
        "generated_token_ids": ids,
        "predicted_labels": labels,
        "parse_success": parsed,
        "parse_error": error,
        "trace": _trace_summary(trace),
        "prepared_input_sha256": prepared_input_hash(prepared),
    }


@torch.inference_mode()
def score_answers(
    runtime: ExperimentRuntime,
    image: Image.Image,
    prompt_id: str,
    candidates: Mapping[str, str],
    prepared_prefix: PreparedQwenInput,
    *,
    site: RestorationSite | None = None,
    states: Mapping[int, Tensor] | None = None,
    zero: bool = False,
) -> dict[str, Any]:
    """Score each distinct complete JSON once at fixed batch size one; omit EOS/template suffix."""
    cache: dict[str, dict[str, Any]] = {}
    result: dict[str, Any] = {}
    for name, text in candidates.items():
        if text not in cache:
            prepared = prepare_qwen_input(
                runtime.processor,
                runtime.model.config,
                PROMPTS[prompt_id],
                image=image,
                teacher_response=text,
            )
            inputs, response_positions, index = batch_scoring_inputs(
                [prepared], cast(Any, runtime.processor).tokenizer.pad_token_id
            )
            prefix_length = prepared_prefix.model_inputs["input_ids"].shape[1]
            if index + 1 != prefix_length:
                raise ValueError("teacher forcing changed original prefix length")
            for field, value in prepared_prefix.model_inputs.items():
                actual = inputs[field]
                if field in ("input_ids", "attention_mask", "mm_token_type_ids"):
                    actual = actual[:, :prefix_length]
                if actual.dtype != value.dtype or not torch.equal(actual.cpu(), value.cpu()):
                    raise ValueError(f"teacher forcing changed original processor tensor: {field}")
            positions = response_positions[0].to(runtime.device)
            predictors = positions - 1
            with _intervention(runtime, site, states, zero=zero) as trace:
                output = cast(Any, runtime.model)(
                    **{key: value.to(runtime.device) for key, value in inputs.items()},
                    use_cache=False,
                    logits_to_keep=predictors,
                )
            ids = inputs["input_ids"][0, response_positions[0]].to(runtime.device)
            values = F.log_softmax(output.logits[0].float(), dim=-1).gather(1, ids[:, None])[:, 0]
            cache[text] = {
                "text": text,
                "token_ids": ids.tolist(),
                "token_log_likelihoods": values.tolist(),
                "log_likelihood": float(values.sum()),
                "token_count": ids.numel(),
                "mean_token_log_likelihood": float(values.mean()),
                "trace": _trace_summary(trace),
            }
        result[name] = cache[text]
    return result


def score_margin(scores: Mapping[str, Any], family: str = "annotated") -> float:
    return float(
        scores[family]["log_likelihood"] - scores[f"{family}_without_lamp"]["log_likelihood"]
    )


def aligned_rope(
    runtime: ExperimentRuntime, clean: PreparedQwenInput, corrupt: PreparedQwenInput
) -> dict[str, Any]:
    result = verify_alignment(
        clean, corrupt, spatial_merge_size=runtime.architecture.spatial_merge_size
    )
    left, left_delta = cast(Any, runtime.model).model.get_rope_index(**clean.on(runtime.device))
    right, right_delta = cast(Any, runtime.model).model.get_rope_index(**corrupt.on(runtime.device))
    if not torch.equal(left, right) or not torch.equal(left_delta, right_delta):
        raise ValueError("derived multimodal RoPE positions differ")
    result["rope_position_ids_equal"] = True
    result["rope_shape"] = list(left.shape)
    return result


def parity_check(
    baseline: Mapping[str, Any], changed: Mapping[str, Any], atol: float
) -> dict[str, Any]:
    errors = [
        abs(baseline["scores"][name]["log_likelihood"] - changed["scores"][name]["log_likelihood"])
        for name in baseline["scores"]
    ]
    tokens_equal = (
        baseline["generation"]["generated_token_ids"]
        == changed["generation"]["generated_token_ids"]
    )
    maximum = max(errors, default=0.0)
    result = {"tokens_equal": tokens_equal, "max_answer_ll_error": maximum, "atol": atol}
    if not tokens_equal or maximum > atol:
        raise ValueError(f"no-op/zero parity failed: {result}")
    return result


def evaluate(
    runtime: ExperimentRuntime,
    image: Image.Image,
    prompt_id: str,
    prepared: PreparedQwenInput,
    candidates: Mapping[str, str],
    clean_logits: Tensor,
    *,
    site: RestorationSite | None = None,
    states: Mapping[int, Tensor] | None = None,
    zero: bool = False,
) -> dict[str, Any]:
    import time

    started = time.perf_counter()
    if runtime.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runtime.device)
    logits, _, trace = prefill(runtime, prepared, site=site, states=states, zero=zero)
    generation = generate(runtime, prepared, site=site, states=states, zero=zero)
    scores = score_answers(
        runtime, image, prompt_id, candidates, prepared, site=site, states=states, zero=zero
    )
    return {
        "generation": generation,
        "scores": scores,
        "next_token": logit_comparison(clean_logits, logits),
        "prefill_trace": trace,
        "site": asdict(site) if site else None,
        "lamp_reported": generation["parse_success"] and FOCAL in generation["predicted_labels"],
        "paired_annotation_margin": score_margin(scores),
        "paired_clean_report_margin": score_margin(scores, "clean_report"),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(runtime.device)
        if runtime.device.type == "cuda"
        else None,
    }
