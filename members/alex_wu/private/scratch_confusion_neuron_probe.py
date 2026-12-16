"""Recon spike (not a project stage, no TDD needed): checks whether the
crack->dent flip seen once, by hand, in the 2026-10-16 live demo
(members/alex_wu/private/demo_server.py's auto-flip sweep -- see
members/alex_wu/notes.md's "Future directions" section) is a real,
reproducible phenomenon or a one-photo coincidence.

For each of the 15 held-out crack images (scratch_pruning_held_out_images.json):
1. Confirm the model's own baseline forced-choice answer is "crack" (skip
   otherwise -- can't study a crack->dent flip on a photo that was never
   classified as crack to begin with).
2. Compute a LIVE top-20 gradient ranking for "crack" on this photo (same
   mechanism as the demo's step 1 -- not a lookup of the pre-verified
   stage3f neurons).
3. For each of those 20 neurons, measure its individual effect on BOTH
   crack's and dent's log-probability (joint_ablate_neurons_logprob with
   a single neuron closed). The demo's own compute_sign_deltas only ever
   checked the effect on the PREDICTED class; this is the missing half
   needed to tell "a neuron that just weakens crack" apart from "a neuron
   that actively trades crack for dent" (see the chat discussion this
   spike answers: closing a neuron that supports both classes EQUALLY
   cannot cause a flip -- both drop together, their order doesn't change
   -- so a real flip needs an ASYMMETRIC neuron: one that helps crack more
   than dent, or helps crack while hurting dent).
4. Sweep: close the crack-promoting neurons one at a time, biggest
   |delta| first (same order as the demo's run_auto_flip), tracking
   crack's and dent's logprob at every step. Stop at the first k where
   dent's logprob overtakes crack's (the crossover point) -- cheaper than
   re-checking all 6 classes every round -- then confirm at that k whether
   dent is ALSO the true argmax across all 6 classes (a 3rd class could in
   principle sneak ahead of both).
5. Random control: at that same k, draw 5 random same-size neuron sets
   (fixed seed) from the full pool and check how often closing random
   neurons alone produces the same crack->dent crossover. If random
   neurons flip about as often, the "confusion neuron" idea doesn't hold
   up -- any similarly-sized closure would do it.

Only tests the crack->dent direction (not the reverse, dent->crack) --
scope was deliberately kept to one direction for this first pass; worth
revisiting if this direction's results are promising.

Pool size: the original 15-image held-out set alone is too thin for this
-- confusion_matrix_results.json shows only 6 of those 15 crack images
actually start out baseline-correct (step 1 skips the rest), so the
crossover-vs-random-control comparison this spike exists to make would
rest on n=6. Widened to the held-out 15 plus 20 extra crack images
(same no-leakage reasoning as scratch_confusion_matrix.py's expansion --
step 2's gradient ranking is a live per-image computation, not a reuse
of the previously-selected/verified neuron list, so pulling more images
from train/validation/test carries no leakage risk here either), for an
expected ~16 baseline-correct images at crack's real 44.6% baseline
accuracy -- a compromise between the thin 15-image pool (~45 min) and
the full 65-image confusion-matrix pool (~3.4 hours).

Usage:
    uv run python -m members.alex_wu.private.scratch_confusion_neuron_probe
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
EXTRA_CRACK_IMAGES = 20  # on top of the 15 held-out, for ~16 baseline-correct at a 44.6% base rate
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
HELD_OUT_PATH = Path(__file__).parent / "scratch_pruning_held_out_images.json"
RESULTS_PATH = (
    Path(__file__).parent.parent / "experiments" / "results" / "confusion_neuron_probe_results.json"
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
    crack_pool: list[str] = []
    for split_name in SPLITS:
        split = load_cardd_split(config.paths.cardd_root, split_name)
        for img in split.images:
            by_identity[img.identity] = img
            if img.eligible and len(img.labels) == 1 and img.labels[0] == "crack":
                crack_pool.append(img.identity)

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
    crack_tokens = TARGET_TOKEN_SEQUENCES["crack"]
    dent_tokens = TARGET_TOKEN_SEQUENCES["dent"]

    with HELD_OUT_PATH.open() as f:
        held_out = json.load(f)
    held_out_crack = held_out["crack"]

    rng = random.Random(RANDOM_SEED)
    extra_pool = sorted(set(crack_pool) - set(held_out_crack))
    n_extra = min(EXTRA_CRACK_IMAGES, len(extra_pool))
    extra = rng.sample(extra_pool, n_extra)
    crack_identities = held_out_crack + extra
    print(
        f"probing {len(crack_identities)} crack images ({len(held_out_crack)} held-out + "
        f"{n_extra}/{len(extra_pool)} extra) for a crack->dent confusion circuit"
    )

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

        # Confirm dent is the TRUE argmax across all 6 classes at the
        # crossover k, not just ahead of crack specifically -- a 3rd class
        # could in principle be ahead of both.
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
        print(
            f"    crossover at k={crossover_k}: crack {baseline_crack:.3f}->{crack_at_crossover:.3f}, "
            f"dent {baseline_dent:.3f}->{dent_at_crossover:.3f}, true argmax = {true_argmax!r}"
        )

        # Random control: same k, 5 fresh random draws, how often does
        # closing random neurons alone cause the same crack->dent crossover?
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
            random_runs.append({"crack": rand_crack, "dent": rand_dent, "flipped": flipped})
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
                    "note": "crack->dent direction only, in progress",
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
        "note": "crack->dent direction only -- reverse (dent->crack) not tested this pass",
        "_meta": {
            "n_crack_images": n_total,
            "n_held_out": len(held_out_crack),
            "n_extra_sampled": n_extra,
            "n_extra_available": len(extra_pool),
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
