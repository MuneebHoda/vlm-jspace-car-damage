# Experiment A v1: restoration sites in Qwen2.5-VL-7B

Status: implementation and CPU validation; H100 measurements pending. This protocol
does not change the October 2 follow-up or its frozen results. It starts from
`772a050`, after merged PR #36. Open demo PR #37 is outside this change.

## Code assessment

Reuse the pinned `ExperimentRuntime`, official `prepare_qwen_input`, semantic
position maps, scoped post-block hooks, strict JSON parser, polygon rasterization,
teacher-forcing tensor checks and provenance helpers. The existing `position_hook`
is deliberately retained unchanged: its layer-22, single-position contract belongs
to the predecessor. Its seven singleton/empty candidates are diagnostics, not the
multilabel task. Existing aggregate results establish readability, region
sensitivity and a negative result at one restoration coordinate.

The extension in `models/restoration.py` selects zero-based decoder block outputs
and immutable original-prefix indices. It supports multiple layers, exact last
prompt and last user-text positions, selected/all image tokens, and full-prefix
replacement. Each replacement is inspected by a second hook on the actual block
output. Native BF16 values are copied directly, never reconstructed by adding a
rounded clean-minus-corrupted delta. Existing hook callers remain compatible.

`restoration_sites.py` separates logits, complete-answer likelihood and generation.
`restoration_sites_run.py` supplies bounded execution and private immutable cells.
`restoration_sites_report.py` exports aggregate tables and a layer-by-scope heatmap.

## Scientific question and units

Where is restoring clean internal information sufficient to recover an annotated
lamp report lost after masking? A full-state patch is a privileged causal
diagnostic, not a deployable detector or a J-Space concept intervention. There is
no lens decomposition, semantic steering, fine-tuning or test-set evaluation.

Layers 19, 22, 26 and final block 27 refer to
`model.model.language_model.layers[index]`, after attention/MLP residual additions
and before the next block's RMSNorm. The final output is before the final RMSNorm
and LM head. Model, tokenizer and processor use revision
`cc594898137f460bfe9f0759e9844b3ce807cfb5` (28 blocks, width 3584).

## Alignment and preprocessing audit

Read only the training annotation file and training photographs. Verify its frozen
SHA256, each selected photograph's bytes/dimensions and each input tensor. Clean
and masked pairs must have identical processor keys, shapes, dtypes, input token
IDs, attention/modality masks, image grids and semantic position masks. Only pixel
values may differ. Compare model-derived three-axis RoPE IDs and deltas too.
Record every tensor's shape/dtype, exact selected indices and input hash.

Transformers 5.17.0's Qwen2-VL processor (also used by Qwen2.5-VL) resizes to a
patch/merge-compatible geometry, groups spatial patches with `reshape`/`permute`,
and repeats still-image patches over the temporal patch size. The image token
count must be `prod(image_grid_thw) / spatial_merge_size**2`. Image sequence order
is not a direct map from original pixels. V1 selects aligned sequence indices;
it does **not** select tokens by an assumed lamp-pixel projection. A future
region-token study must separately validate resize, patch grouping, merger order
and spatial coverage. Source files and installed versions belong in provenance.

Clean native post-block prefix tensors are captured at the same sites as the
corrupted prefixes and saved privately. Their hashes and source input hashes are
retained. During generation and teacher forcing the same clean prefill states
replace those absolute prefix coordinates on every full recomputation. Generated
tokens are never mistaken for prefix positions. Cache-only forwards are rejected.
BF16 kernel differences across sequence lengths are not assumed to vanish.

## Selection, masking and eligibility

Use the established Pillow-inclusive union of **all annotated lamp polygons**,
without padding, filled with RGB 128. Keep the photograph otherwise fixed in all
corrupted and patched runs. Record mask geometry/hash and all true labels.

Order annotated, eligible training images by SHA256 of the existing stable JSON
hash of `[17, image_identity]`; evaluate `closed_v1`, then `closed_v2`. Screen at
most 200 image-prompt pairs. Record both deterministic generated responses and
all exclusions. Eligibility requires valid alignment/geometry, a parsed clean
response containing `lamp broken`, and a parsed masked response omitting it.

The first 16 eligible pairs form the pilot (12–15 remain an explicitly smaller
pilot if screening exhausts). Reserve the next eight eligible pairs from original
images absent from the pilot for independent confirmation. Selection uses no
patch outcomes. Record eligible pairs skipped by the image-disjoint confirmation
rule. Prompts from one image are dependent observations, not independent images.
Invalid geometry/alignment is an exclusion; numerical machinery failures stop
interpretation and remain durable failure records.

## Engineering gate and measured admission

Use one H100 and one global GPU lock. Before loading, inspect CUDA/BF16, running
GPU processes, checkpoint storage, memory and durable free disk. Never reuse a
collaborator's occupied GPU. The driver requires one visible H100 and a real,
future, timezone-aware lease deadline. Preserve at least 2 GiB free disk, including
before saving raw tensors. Cumulative active execution is at most four hours and
also stops at the lease deadline. It never provisions resources or opens ports.

On the numerically first lamp-annotated training image with `closed_v1`, perform
23 full cells: clean/masked baselines and no-op, zero, and full clean replacement
at seven sites (four pre-generation layers; final-user, image and prefix at 19).
This engineering example does not need behavioral eligibility and is not included
in the scientific denominator.

No-op/zero must preserve generated token IDs and complete-answer log likelihoods
within absolute 1e-5, with zero relative tolerance. Compare next-token logits
directly too. Verify replacement equals the intended **native BF16 tensor exactly**
at every call, across growing generation and longer teacher-forced prefixes.
At final block/pre-generation, full replacement must reproduce clean next-token
logits within absolute 1e-5. A failure stops the study for implementation/numerical
investigation; changing tolerance needs a documented, versioned protocol change.
Passing this gate does not establish any behavioral effect.

Measure wall time for the 23 cells including preparation/check overhead. Use that
cost, a 25% buffer and actual remaining time to admit screening and each stage.
Retain forecasts, timings, peak VRAM and free-disk checks. A rejected forecast
leaves the study partial; do not silently reduce a sweep after seeing outcomes.

## Staged search

1. **A:** full clean vectors at pre-generation, blocks 19/22/26/27; 64 pilot patch
   cells at the target sample size, plus paired full assessments.
2. **B:** if A lacks a meaningful behavioral effect, test final-user, all image
   tokens and full input prefix at 19/22/26: at most 144 additional patch cells.
   Admit this stage only after A and its measured resource check.
3. **C:** if a site restores reports in at least three distinct pilot images, or
   has an image-averaged paired lamp-margin improvement of at least 0.5 nats,
   evaluate the best site and its immediately preceding block on the reserved
   images. Choose by recovered image count, then image-averaged margin gain, then
   condition name. If the winning scope is image tokens, also test every other
   aligned image index at the winning block; this subset is not a spatial concept.

These are descriptive pilot expansion rules, not significance thresholds. A
score-only improvement remains score-only when deciding what has been restored.
Do not run a Cartesian layer-position-component sweep. Untested sites provide no
evidence of absence. A broad patch's information budget differs from one vector.

## Endpoints and canonical answer scoring

- **Next token:** clean-to-patched KL, maximum/RMS raw-logit error and top token
  diagnostics at the exact last input token; compare with clean-to-masked values.
- **Complete answer:** sum FP32 log-softmax values over every canonical JSON
  response token, excluding template suffix/EOS. Also retain token IDs, individual
  token scores and mean token score for audit.
- **Behavior:** exact generated JSON, parse status, token IDs and lamp presence.
  Recovery is lamp presence among the eligible clean-reported/masked-omitted pairs.

Serialize labels in frozen taxonomy order: dent, scratch, crack, glass shatter,
lamp broken, tire flat. Use compact `{"labels":[...]}` without spaces, duplicates
or unknown labels. Preserve the seven old singleton/empty candidates as diagnostics.
Add the full annotated label set and the clean-generated set, each paired with an
otherwise identical alternative removing only the lamp label. Duplicate texts
are scored once and referenced under all candidate names.

Fix candidate batch size at **one** for every condition. The predecessor used
seven and measured BF16 kernel differences; do not compare raw scores across those
batching protocols. A lamp margin is LL(full set) minus LL(same set without lamp).
Report both LL gain and margin gain relative to the same masked baseline. Sequence
scores and margins are **not calibrated classification probabilities**. They mix
content and serialization preferences; report raw token counts/IDs transparently.

## Artifacts, interruption and analysis

Keep protocol/config/source/lock hashes, dataset and photograph hashes, pinned
checkpoint provenance, resources, masks, screen records, selected pairs, raw native
prefix tensors and every attempted cell outside Git. A cell is an atomic JSON
file keyed by pair/condition; existing records are never overwritten. Resume
requires identical source/config/material provenance. Failed cells stay failed.
Unclosed execution sessions are conservatively charged as elapsed wall time.

Aggregate scores by averaging prompts within original image, then images. Report
pair recovery counts and independent image counts separately. V1 makes no
confirmatory p-value claim. Retain condition-specific failed/excluded counts,
numerical tolerances and the final-logit engineering result separately from
behavior. The heatmap marks untested cells explicitly. Report pilot and independent
confirmation separately. Publish safe aggregates and a private-inventory digest;
never publish photographs, individual responses, raw activations or cloud secrets.

If only final logits match, conclude numerical readout sufficiency at that
coordinate. If a broad patch restores reporting, conclude that that larger scope
contains sufficient clean information under this corruption. If no tested site
restores generation, report the tested limits; region-token mappings, generated
positions, earlier blocks and other corruption/prompt families remain unresolved.
Any resulting research claim still needs second-contributor review.

## Execution

On the private H100 host, after preparing the locked CUDA environment and verified
authorized dataset, run from the clean producer commit:

```bash
PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_sites_run \
  --config configs/experiment-a-v1.json \
  --dataset-root "$CARDD_ROOT" --output "$PRIVATE_RUN" \
  --reservation-ends-at "$ACTUAL_LEASE_END_ISO"

PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_sites_report \
  --run "$PRIVATE_RUN" --output "$NEW_AGGREGATE_DIRECTORY"
```

Repeat the identical run command to resume; use a new aggregate directory when
rebuilding a report. A code fix requires a new private run, preserving the failed
one. Provisioning, network access restrictions and teardown remain explicit
operator actions. No public demo or public SSH ingress is part of this study.

KVM@TACC offers `g1.h100.pci.1` for one full H100. Its reservation workflow uses
Blazar resource type `flavor:instance`; launch with the reservation's generated
flavor once active. The 12 GiB vGPU flavor does not provide enough memory for this
unchanged BF16 runtime. The October 15 retry found the full flavor but both direct
launch and immediate four-/two-/one-hour reservation attempts were rejected by
the scheduler. Availability, authentication and successful numerical validation
are separate gates; none can substitute for another.
