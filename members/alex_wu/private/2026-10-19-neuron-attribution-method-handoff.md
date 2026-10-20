# Reproducing the neuron-attribution method

For anyone (human or AI) picking this up to run, extend, or sanity-check
the "which MLP neurons causally drive a damage classification" work.

## Use stage3f, not 3a/3c/3e alone

`members/alex_wu/experiments/stage3f_corrected_neuron_attribution.py` is
the only stage that is both (a) methodologically correct and (b) covers
all 6 damage classes. The earlier stages exist in git history but each
has a known flaw:

- **`stage3a_neuron_attribution.py`** — the original method. Correct for
  the 3 single-token classes (crack, dent, scratch), but ranks the 3
  two-word classes (glass shatter, lamp broken, tire flat) by a single
  proxy word's probability (e.g. just " shattered"), which is only half
  of the actual concept.
- **`stage3c_expanded_attribution.py`** — reruns 3a's exact method with a
  4x larger sample (12 images/class vs 3) to address a small-sample
  concern. Still imports 3a's single-token-only functions
  (`neuron_gradients`, `ablate_neurons_logprob`), so it inherits the
  same two-word-class flaw. Its large-sample data is only trustworthy
  for crack/dent/scratch.
- **`stage3e_two_word_neuron_attribution.py`** — introduces the correct
  *method* (joint teacher-forced log-probability across a multi-token
  target sequence, one backward pass regardless of sequence length:
  `joint_neuron_gradients`, `joint_ablate_neurons_logprob`). But its own
  target token sequences were guessed from a proxy-word dictionary
  (`SECONDARY_PROXY_WORDS` + `single_token_candidates`), never confirmed
  against what the model actually generates. That guess turned out to be
  wrong for several classes, including crack.
- **`stage3f_corrected_neuron_attribution.py`** — reuses 3e's joint
  method, but replaces the guessed token sequences with
  `TARGET_TOKEN_SEQUENCES`, a hardcoded dict confirmed by actually
  running real generation on real CarDD images and decoding the output
  token-by-token. Every class (1-3 tokens) runs through the exact same
  code path — no single-token shortcut, no special two-word case. This
  is the dataset the live demo tool (`demo_server.py`) checks its live
  results against.

**Bottom line: point anyone at stage3f. 3a/3c/3e are superseded and
should only be read for history, not trusted for numbers.**

## What stage3f actually does (two phases)

1. **Phase 1 — cheap gradient ranking.** For each of the 6 classes, each
   of 6 layers (`NEURON_ATTRIBUTION_LAYERS = [4, 10, 16, 22, 28, 34]`),
   each of up to 3 real CarDD images of that class
   (`IMAGES_PER_CLASS = 3`): one backward pass gives
   `importance = gradient × activation` for every one of the 11,008 MLP
   neurons at that layer (`joint_neuron_gradients`). Keep the top 20 by
   |importance| per image (`top_k_neuron_indices`, `TOP_K = 20`). A
   neuron only survives as "stable" if it's in that top-20 for at least
   2 of the 3 images (`stable_neurons_across_images`,
   `STABILITY_MIN_IMAGES = 2`).
2. **Phase 2 — real ablation verification.** For each (class, layer)'s
   stable neurons, and an equal-sized random control set from the same
   layer: zero that neuron's activation (a forward hook before
   `down_proj`), forward pass only, read the real probability drop
   (`joint_ablate_neurons_logprob`). Compare the stable set's mean drop
   against the control set's (`summarize_ablation_comparison`) — this is
   the actual causal check, not just a gradient-based guess.

## Files and tools involved

**Core method (all tracked in git, already in the `alex-wu` branch):**
- `stage3f_corrected_neuron_attribution.py` — orchestrates everything,
  has `TARGET_TOKEN_SEQUENCES`
- `stage3e_two_word_neuron_attribution.py` — `joint_neuron_gradients`,
  `joint_ablate_neurons_logprob` (the actual math)
- `stage3a_neuron_attribution.py` — `top_k_neuron_indices`,
  `stable_neurons_across_images`, `select_random_control_neurons`,
  `summarize_ablation_comparison`, and the shared constants

**Shared infrastructure it pulls in:**
- `stage0_cardd_baseline.py` — `resolve_device`
- `stage1_jlens_pilot.py` — `CLASS_PROXY_WORDS`
- `stage2_lens_swap.py` — `FORCED_CHOICE_PROMPT_TEMPLATE`
- `src/vlm_jspace/config.py`, `src/vlm_jspace/data/cardd.py`,
  `src/vlm_jspace/models/qwen_vl.py` — the team's shared model/data
  adapter layer

**Config:** `members/alex_wu/experiments/dev-alex.toml` (tracked, no
personal data — paths come from the `CARDD_ROOT` environment variable).

**Data you cannot get from this repo:** the CarDD dataset itself. Set
your own `CARDD_ROOT` after getting your own authorized access — it is
not redistributed here.

**To run it:**
```
uv run python -m members.alex_wu.experiments.stage3f_corrected_neuron_attribution
```
Writes partial progress after each class (so a Colab disconnect doesn't
lose everything) to
`members/alex_wu/experiments/results/stage3f-corrected-neuron-attribution-summary.json`
(already pushed, so you can compare your own run's numbers against it).

## Known limitations of this "correct" version

- **Only the top-20 per image survive — the other ~10,988 neurons'
  importance scores are computed but thrown away, every time.** The
  full 11,008-dim `gradients` tensor exists transiently inside
  `joint_neuron_gradients`'s return value; `top_k_neuron_indices`
  immediately reduces it to 20 indices and nothing else is saved. There
  is no file anywhere with a complete per-neuron importance value for
  every neuron. Getting that means editing the loop to save the raw
  `gradients` tensor before it's reduced.
- **Small sample: only 3 images per class.** Stage3c tried fixing this
  with 12 images/class, but used the flawed single-token method — so
  there is currently no run that is BOTH large-sample AND
  methodologically correct across all 6 classes. That combination
  hasn't been done yet.
- **Coarse stability threshold**: "in the top-20 for ≥2 of 3 images" is
  a low bar with only 3 images total: it makes any shared/generic
  (not class-specific) high-gradient neuron easy to mistake as a
  genuine class-specific signal. (Stage3b separately investigated
  whether some "stable" neurons are actually shared across classes.)
- **Fixed to 6 layers**, not all 36 of the model's decoder layers —
  layers were picked to span the depth, not exhaustively swept.
- **One random control draw per (class, layer)**, not averaged over
  multiple draws — Phase 2's control comparison could be noisy for any
  single (class, layer) cell.
- **Token sequences are hardcoded integers** tied to the pinned
  `Qwen2.5-VL-3B-Instruct` revision in `vlm_jspace/models/qwen_vl.py`.
  They silently stop being correct if anyone changes that pinned model
  revision without re-verifying the sequences via real generation.
