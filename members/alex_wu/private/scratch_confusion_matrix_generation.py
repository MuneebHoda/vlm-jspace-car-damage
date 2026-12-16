"""Recon spike (not a project stage, no TDD needed): cross-checks
scratch_confusion_matrix.py's teacher-forced 6-way log-probability argmax
against the model's actual free-text generation, on the EXACT SAME 390
images (read back from confusion_matrix_results.json's "records" field,
not re-sampled), using the same forced-choice prompt.

Why this matters: stage3f already found that comparing proxy-word
log-probability to real generation is NOT a safe assumption in general --
two separate bugs (a leading-space mismatch, and several classes being
multi-token) were only caught by generating for real and looking at the
actual text. TARGET_TOKEN_SEQUENCES was fixed against real generation at
the time, but that was verified per-class on a handful of images, not on
every image this confusion matrix touches. This script is the real check:
does the model's own free-text answer, on every one of the 390 images,
land on the same class the teacher-forced method picked?

Method: real generation (same `_generate` helper as stage2_lens_swap and
scratch_neuron_heatmap_demo.py's predict_class), max_new_tokens=16,
greedy/whatever the model's default generation config does (unchanged
from how the rest of the project already calls it -- no sampling
parameters are overridden here either). The decoded answer is matched,
case-insensitively and after stripping trailing punctuation, against the
six real class names (CLASS_PROXY_WORDS' keys -- these are what the
prompt actually lists as choices, not the dict's single-word values).
An answer that doesn't exactly match any of the six is recorded as
unparsed, never guessed into the nearest-looking class.

Usage:
    uv run python -m members.alex_wu.private.scratch_confusion_matrix_generation
"""

from __future__ import annotations

import json
import string
import time
from pathlib import Path

import torch
from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE, _generate
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

TEACHER_FORCED_RESULTS_PATH = (
    Path(__file__).parent.parent / "experiments" / "results" / "confusion_matrix_results.json"
)
RESULTS_PATH = (
    Path(__file__).parent.parent
    / "experiments"
    / "results"
    / "confusion_matrix_generation_results.json"
)
MAX_NEW_TOKENS = 16
UNPARSED = "unparsed"

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def parse_answer(raw_answer: str, classes: list[str]) -> str | None:
    """Match the model's real generated text against the six real class
    names (not the single-word proxies), case-insensitively, tolerating
    trailing punctuation/whitespace the model sometimes adds despite the
    prompt's "no punctuation" instruction, and tolerating a simple plural
    ("dents", "cracks", "scratches", "glass shatters") -- the model
    answering in plural still clearly means that class, not a different
    one, so treating it as unparsed would be wrong. Deliberately NOT a
    fuzzy matcher beyond this: anything else unmatched (extra words, a
    hedge, a different word entirely) stays unparsed rather than guessed.
    """
    cleaned = raw_answer.strip().strip(string.punctuation + " ").lower()
    for cls in classes:
        cls_lower = cls.lower()
        if cleaned in (cls_lower, cls_lower + "s", cls_lower + "es"):
            return cls
    return None


def main() -> int:
    t_start = time.time()
    config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running this probe")
    cardd_root = Path(config.paths.cardd_root)
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    classes = list(CLASS_PROXY_WORDS.keys())
    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    if not TEACHER_FORCED_RESULTS_PATH.exists():
        raise SystemExit(
            f"missing {TEACHER_FORCED_RESULTS_PATH} -- run scratch_confusion_matrix first"
        )
    with TEACHER_FORCED_RESULTS_PATH.open() as f:
        teacher_forced = json.load(f)
    tf_records = {r["identity"]: r for r in teacher_forced["records"]}

    by_identity: dict[str, object] = {}
    for split_name in ("train", "validation", "test"):
        split = load_cardd_split(config.paths.cardd_root, split_name)
        for img in split.images:
            by_identity[img.identity] = img

    confusion: dict[str, dict[str, int]] = {
        t: {p: 0 for p in classes + [UNPARSED]} for t in classes
    }
    agree_count = 0
    agree_by_class: dict[str, dict[str, int]] = {c: {"agree": 0, "total": 0} for c in classes}
    records: list[dict] = []

    identities = list(tf_records.keys())
    total_images = len(identities)
    n_done = 0
    for identity in identities:
        tf_record = tf_records[identity]
        true_cls = tf_record["true_class"]
        tf_predicted = tf_record["predicted_class"]

        image_info = by_identity[identity]
        pil_image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)

        with torch.no_grad():
            generated = _generate(model, **prepared.on(device), max_new_tokens=MAX_NEW_TOKENS)
        input_length = prepared.on(device)["input_ids"].shape[1]
        new_tokens = generated[:, input_length:]
        raw_answer = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
        generated_predicted = parse_answer(raw_answer, classes)

        confusion_col = generated_predicted if generated_predicted is not None else UNPARSED
        confusion[true_cls][confusion_col] += 1

        agrees = generated_predicted == tf_predicted
        if agrees:
            agree_count += 1
        agree_by_class[true_cls]["total"] += 1
        if agrees:
            agree_by_class[true_cls]["agree"] += 1

        records.append(
            {
                "identity": identity,
                "true_class": true_cls,
                "raw_generated_text": raw_answer,
                "generated_predicted_class": generated_predicted,
                "teacher_forced_predicted_class": tf_predicted,
                "agrees": agrees,
            }
        )

        n_done += 1
        if n_done % 20 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / n_done * (total_images - n_done)
            print(
                f"  {n_done}/{total_images} images done, {elapsed:.0f}s elapsed, ~{eta:.0f}s remaining"
            )
            RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            with RESULTS_PATH.open("w") as f:
                json.dump(
                    {"_partial": True, "confusion_matrix": confusion, "records": records},
                    f,
                    indent=2,
                    sort_keys=True,
                )

    per_class_accuracy = {
        cls: confusion[cls][cls] / sum(confusion[cls].values())
        if sum(confusion[cls].values())
        else None
        for cls in classes
    }
    n_unparsed = sum(confusion[cls][UNPARSED] for cls in classes)
    overall_correct = sum(confusion[cls][cls] for cls in classes)
    overall_accuracy = overall_correct / total_images if total_images else None
    overall_agreement = agree_count / total_images if total_images else None
    agreement_per_class = {
        cls: (v["agree"] / v["total"] if v["total"] else None) for cls, v in agree_by_class.items()
    }

    print("\nconfusion matrix from REAL GENERATION (rows = true class, cols = generated answer):")
    header = "true\\pred".ljust(16) + "".join(c[:8].rjust(10) for c in classes + [UNPARSED])
    print(header)
    for t in classes:
        row = t.ljust(16) + "".join(str(confusion[t][p]).rjust(10) for p in classes + [UNPARSED])
        print(row)

    print(f"\nper-class accuracy (generation): {per_class_accuracy}")
    print(f"overall accuracy (generation): {overall_accuracy}")
    print(f"unparsed answers: {n_unparsed}/{total_images}")
    print(f"\nagreement with teacher-forced method: overall={overall_agreement}")
    print(f"agreement per class: {agreement_per_class}")

    summary = {
        "confusion_matrix": confusion,
        "records": records,
        "per_class_accuracy": per_class_accuracy,
        "overall_accuracy": overall_accuracy,
        "n_unparsed": n_unparsed,
        "agreement_with_teacher_forced": {
            "overall": overall_agreement,
            "per_class": agreement_per_class,
        },
        "_meta": {
            "method": f"real generation (max_new_tokens={MAX_NEW_TOKENS}), matched against the six real class names",
            "teacher_forced_source": str(TEACHER_FORCED_RESULTS_PATH),
            "total_images": total_images,
            "total_wall_clock_seconds": time.time() - t_start,
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"\nwrote {RESULTS_PATH}")
    print(f"total wall clock: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
