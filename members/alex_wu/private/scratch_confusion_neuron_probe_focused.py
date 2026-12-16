"""Recon spike (not a project stage, no TDD needed): focused rerun of
scratch_confusion_neuron_probe.py limited to the 6 crack images that
already crossed over to dent (or, in one case, scratch) in the full
35-image run on 2026-11-13. That run's result file
(confusion_neuron_probe_results.json) was lost before it could be
downloaded -- the Colab runtime was recycled between the run cell
finishing and the download cell running, which wiped /content, and the
file was never synced anywhere else (not git, not Drive). The printed
stdout from that run survived (pasted into chat) and already gives the
headline numbers (6/13 testable crossed over, 5/6 confirmed dent as the
true 6-class argmax, random control 0/30), so this rerun is NOT about
re-establishing those counts. It exists to recover the per-neuron detail
that only lives in the JSON: which exact neuron indices made up each
image's crossover set, and each one's individual delta_crack/delta_dent --
needed to check whether the same neurons recur across images (a real,
reusable "confusion circuit") and to pick a clean demo image.

The 6 identities (all baseline-correct crack, all with a confirmed
crossover in the lost run):
    validation:146   (k=2, crossed to dent)
    validation:239   (k=5, crossed to dent)
    validation:1109  (k=3, crossed to dent)
    train:2669       (k=8, crossed to dent)
    validation:2553  (k=2, crossed to dent)
    train:2565       (k=1, crossed to scratch, not dent)

Everything downstream of image loading is identical to
scratch_confusion_neuron_probe.py -- same model, same live per-image
gradient ranking (not a reuse of any previously-selected neuron list),
same sweep/confirm/random-control logic. Only the image list changed:
hardcoded instead of pool-sampled, since we already know which 6 we want
and don't need the other 29 images from the full run again. The
per-image results (crossover_k, true_argmax, per_neuron_deltas) should
come out bit-for-bit identical to the lost run, since none of that is
randomized. The random-control draws may differ in which specific
neurons get drawn (the shared rng no longer gets advanced by a
pool-sampling step first), though they are still expected to land on the
same 0-flips-per-image outcome.

Usage:
    uv run python -m members.alex_wu.private.scratch_confusion_neuron_probe_focused
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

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
from members.alex_wu.private.scratch_neuron_heatmap_demo import (
    TARGET_TOKEN_SEQUENCES,
    predict_class,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import Split, load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

LAYER = 34
INTERMEDIATE_SIZE = 11008
MAX_CANDIDATE_NEURONS = 20  # matches the demo's live top-20 pool
N_RANDOM_DRAWS = 5
RANDOM_SEED = 0
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
FOCUSED_IDENTITIES: tuple[str, ...] = (
    "validation:146",
    "validation:239",
    "validation:1109",
    "train:2669",
    "validation:2553",
    "train:2565",
)
RESULTS_PATH = (
    Path(__file__).parent.parent
    / "experiments"
    / "results"
    / "confusion_neuron_probe_focused_results.json"
)

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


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
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer

    by_identity: dict[str, object] = {}
    for split_name in SPLITS:
        split = load_cardd_split(config.paths.cardd_root, split_name)
        for img in split.images:
            by_identity[img.identity] = img

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
    crack_tokens = TARGET_TOKEN_SEQUENCES["crack"]
    dent_tokens = TARGET_TOKEN_SEQUENCES["dent"]

    rng = random.Random(RANDOM_SEED)
    crack_identities = list(FOCUSED_IDENTITIES)
    print(f"probing {len(crack_identities)} crack images (focused rerun of known crossovers)")

    per_image: list[dict] = []

    for idx, identity in enumerate(crack_identities, start=1):
        image_info = by_identity[identity]
        pil_image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)

        baseline_answer = predict_class(model, processor, tokenizer, prepared, device)
        if baseline_answer != "crack":
            print(
                f"[{idx}/{len(crack_identities)}] {identity}: baseline answer was {baseline_answer!r}, not 'crack' -- skipping"
            )
            per_image.append(
                {"identity": identity, "skipped_reason": f"baseline answer was {baseline_answer!r}"}
            )
            continue

        with torch.enable_grad():
            gradients = joint_neuron_gradients(
                model,
                prepared,
                architecture,
                layer=LAYER,
                target_token_ids=crack_tokens,
                device=device,
            )
        candidates = top_k_neuron_indices(gradients, MAX_CANDIDATE_NEURONS)

        baseline_crack = joint_ablate_neurons_logprob(
            model,
            prepared,
            architecture,
            layer=LAYER,
            neuron_indices=[],
            target_token_ids=crack_tokens,
            device=device,
        )
        baseline_dent = joint_ablate_neurons_logprob(
            model,
            prepared,
            architecture,
            layer=LAYER,
            neuron_indices=[],
            target_token_ids=dent_tokens,
            device=device,
        )

        delta_crack: dict[int, float] = {}
        delta_dent: dict[int, float] = {}
        for n in candidates:
            solo_crack = joint_ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=LAYER,
                neuron_indices=[n],
                target_token_ids=crack_tokens,
                device=device,
            )
            solo_dent = joint_ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=LAYER,
                neuron_indices=[n],
                target_token_ids=dent_tokens,
                device=device,
            )
            delta_crack[n] = baseline_crack - solo_crack
            delta_dent[n] = baseline_dent - solo_dent

        promoting = sorted(
            (n for n in candidates if delta_crack[n] > 0), key=lambda n: -delta_crack[n]
        )
        print(
            f"[{idx}/{len(crack_identities)}] {identity}: {len(promoting)}/{len(candidates)} candidates promote crack"
        )

        crossover_k: int | None = None
        crack_at_crossover: float | None = None
        dent_at_crossover: float | None = None
        for k in range(1, len(promoting) + 1):
            selected = promoting[:k]
            cur_crack = joint_ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=LAYER,
                neuron_indices=selected,
                target_token_ids=crack_tokens,
                device=device,
            )
            cur_dent = joint_ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=LAYER,
                neuron_indices=selected,
                target_token_ids=dent_tokens,
                device=device,
            )
            if cur_dent > cur_crack:
                crossover_k = k
                crack_at_crossover = cur_crack
                dent_at_crossover = cur_dent
                break

        record: dict = {
            "identity": identity,
            "n_candidates": len(candidates),
            "n_promoting": len(promoting),
            "baseline_crack_logprob": baseline_crack,
            "baseline_dent_logprob": baseline_dent,
            "per_neuron_deltas": {
                str(n): {"delta_crack": delta_crack[n], "delta_dent": delta_dent[n]}
                for n in candidates
            },
            "crossover_k": crossover_k,
        }

        if crossover_k is None:
            print(f"    never crossed over, even closing all {len(promoting)} promoting neuron(s)")
            per_image.append(record)
            continue

        selected = promoting[:crossover_k]
        all_logprobs = {}
        for cls, tok_ids in TARGET_TOKEN_SEQUENCES.items():
            all_logprobs[cls] = joint_ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=LAYER,
                neuron_indices=selected,
                target_token_ids=tok_ids,
                device=device,
            )
        true_argmax = max(all_logprobs, key=lambda c: all_logprobs[c])
        record["crack_at_crossover"] = crack_at_crossover
        record["dent_at_crossover"] = dent_at_crossover
        record["asymmetry_crack_minus_dent_delta"] = (baseline_crack - crack_at_crossover) - (
            baseline_dent - dent_at_crossover
        )
        record["true_argmax_at_crossover"] = true_argmax
        record["all_logprobs_at_crossover"] = all_logprobs
        record["promoting_neuron_indices"] = promoting
        record["crossover_neuron_indices"] = selected
        print(
            f"    crossover at k={crossover_k}: crack {baseline_crack:.3f}->{crack_at_crossover:.3f}, "
            f"dent {baseline_dent:.3f}->{dent_at_crossover:.3f}, true argmax = {true_argmax!r}"
        )

        random_flips = 0
        random_runs = []
        pool = [i for i in range(INTERMEDIATE_SIZE) if i not in set(selected)]
        for _draw in range(N_RANDOM_DRAWS):
            random_set = rng.sample(pool, crossover_k)
            rand_crack = joint_ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=LAYER,
                neuron_indices=random_set,
                target_token_ids=crack_tokens,
                device=device,
            )
            rand_dent = joint_ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=LAYER,
                neuron_indices=random_set,
                target_token_ids=dent_tokens,
                device=device,
            )
            flipped = rand_dent > rand_crack
            random_flips += int(flipped)
            random_runs.append(
                {
                    "neuron_indices": random_set,
                    "crack": rand_crack,
                    "dent": rand_dent,
                    "flipped": flipped,
                }
            )
        record["random_control"] = {
            "k": crossover_k,
            "n_draws": N_RANDOM_DRAWS,
            "n_flipped": random_flips,
            "runs": random_runs,
        }
        print(
            f"    random control: {random_flips}/{N_RANDOM_DRAWS} random {crossover_k}-neuron closures also crossed over"
        )

        per_image.append(record)

        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w") as f:
            json.dump(
                {
                    "_partial": True,
                    "per_image": per_image,
                    "note": "focused rerun, crack->dent direction only, in progress",
                },
                f,
                indent=2,
                sort_keys=True,
            )

    n_total = len(crack_identities)
    n_skipped = sum(1 for r in per_image if "skipped_reason" in r)
    n_crossed = sum(1 for r in per_image if r.get("crossover_k") is not None)
    n_crossed_to_dent_argmax = sum(
        1 for r in per_image if r.get("true_argmax_at_crossover") == "dent"
    )
    total_random_flips = sum(
        r["random_control"]["n_flipped"] for r in per_image if "random_control" in r
    )
    total_random_draws = sum(
        r["random_control"]["n_draws"] for r in per_image if "random_control" in r
    )

    summary = {
        "per_image": per_image,
        "note": (
            "focused rerun of scratch_confusion_neuron_probe.py limited to the 6 images "
            "that crossed over in the full 35-image run on 2026-11-13 (that run's JSON was "
            "lost to a Colab runtime recycle before download); crack->dent direction only"
        ),
        "_meta": {
            "n_crack_images": n_total,
            "n_skipped_baseline_not_crack": n_skipped,
            "n_crossed_over": n_crossed,
            "n_confirmed_true_argmax_dent": n_crossed_to_dent_argmax,
            "random_control_total_flips": total_random_flips,
            "random_control_total_draws": total_random_draws,
            "total_wall_clock_seconds": time.time() - t_start,
        },
    }

    print(
        f"\n{n_crossed}/{n_total - n_skipped} testable crack images crossed over to dent-ahead-of-crack"
    )
    print(
        f"{n_crossed_to_dent_argmax}/{n_crossed} of those were confirmed dent as the true 6-class argmax"
    )
    if total_random_draws:
        print(
            f"random control: {total_random_flips}/{total_random_draws} random closures also crossed over"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"\nwrote {RESULTS_PATH}")
    print(f"total wall clock: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
