# Experiment A2 v1: earlier clean-prefix restoration

This prospective training-only protocol starts from merged PR #38 (`b1bb762`).
Its config is `configs/experiment-a2-v1-a100.json`; its study ID is
`experiment-a2-earlier-prefix-v1-a100`. Earlier results, slides and demo work remain
unchanged. No automatic merge, test-set evaluation or J-Space decomposition is
authorized. The 374-image test set stays frozen.

## Question and frozen intervention

Can copying clean original-input-prefix states at earlier decoder blocks recover
a lamp report lost after masking? The hypothesis that late-prefix copying leaves
generated-token computation too influenced by masked inputs remains unproven.

Test **zero-based post-decoder blocks 0, 7, 11 and 19**, one block at a time, with
full original-prefix copying. Block 19 is the contemporaneous patched reference;
every pair also has untreated clean and masked baselines. Keep the image masked,
copy native clean BF16 states at all original prefix coordinates on every
cache-free forward, and leave generated coordinates unchanged. No cache-only
decoding, quantization, offload, fine-tuning, semantic swaps or lens fitting.

Qwen2.5-VL-7B and its tokenizer/processor remain pinned to
`cc594898137f460bfe9f0759e9844b3ce807cfb5`. Preserve both frozen prompts, greedy
96-token decoding, canonical taxonomy order, candidate batch size one and the
RGB-128 union of lamp polygons. Numerical tolerances remain absolute `1e-5`,
zero relative tolerance; native copies and unselected positions must be exact.

## Code assessment and reuse

Reuse `restoration.py` native replacement and separate output observer;
`restoration_sites.py` alignment/RoPE, cache-free generation and complete JSON
scoring; and `restoration_sites_run.py` immutable cells, budgets, checkpoint/GPU
checks, native state capture and baseline/patch assessments. No old site selection
or expansion threshold is reused for A2.

The output observer now independently compares every unselected coordinate with
the original block output, including newly generated positions, and records zero
error. `restoration_early_run.py` adds A2 recruitment, historical baseline recheck,
prospective cohort freeze, four-site development, frozen early-site selection and
two-site replication. `restoration_early_report.py` reuses aggregate scoring while
adding image recovery fractions, medians, collateral label changes and a separate
score panel. Shared hook callers keep their original API.

## Historical development and fresh recruitment

The development cohort is the **original 16 PR #38 pilot pairs from 13 images**.
It is already exposed and cannot be called independent confirmation. Before A2,
reverify the private archive SHA256, all 40 native-state SHA256 files, producer,
selection, engineering and 140 screening records. The config freezes the resulting
private predecessor source digest. Keep that source outside Git.

Re-run clean/masked generation for all 16 pairs on the current setup. Record token
changes, eligibility loss and every exclusion. Only pairs still qualifying enter
development recovery denominators; do not replace lost development pairs.

Before development patch outcomes, freeze a separate replication cohort using
baseline behavior alone. Exclude all **71 known previous screening/engineering
images**, development images, and a new A2 engineering image. Select the new
engineering photograph by the lowest numeric eligible lamp-training ID outside
the old exclusion list, then exclude it from recruitment.

Sort the remaining eligible lamp-annotated training photographs by
`stable_hash([17, image_identity])`. Screen at most **200 additional photographs**,
always recording `closed_v1` then `closed_v2` for each image. Stop after completing
both prompts for the 24th qualifying photograph. An image qualifies if at least
one prompt has parsed clean lamp reporting and parsed masked lamp omission.
Only qualifying pairs enter intervention denominators; a second ineligible prompt
is retained as an exclusion, never silently counted as eligible.

Geometry/input/RoPE problems, clean or masked JSON failures, clean lamp omissions
and failure of masking to remove lamps remain explicit exclusions. Infrastructure
failures stop execution and remain immutable failed records. If fewer than 24
images qualify after 200 images, retain the smaller cohort. **Below 12 distinct
replication images, stop and request a revised plan before scientific patches.**
The selected file is immutable and records its freeze time before new scientific
patches. Replication outcomes cannot alter selection or add layers.

## Engineering gate and bounded execution

Prefer the same **one full 80 GB A100 in native BF16** as PR #38. Inspect current
Chameleon access, processes and capacity. A complete multi-GPU host reservation
requires explicit user approval even though only device 0 and one queue are used.
Different hardware requires a documented amendment and confirmation.

On the separate new engineering image, run a **21-cell gate**: clean/masked
baselines; no-op, zero, masked-to-masked identity and clean-state replacement at
each of 0/7/11/19 full-prefix sites; and no-op, zero and clean replacement at the
final block's pre-generation position. Preserve native engineering states too.

No-op, zero and masked-state controls require identical generated tokens and
answer likelihood/next-logit errors at most `1e-5`. The final clean replacement
must reproduce clean next logits at the same tolerance. All hooked forwards must
verify exact intended native values, configured actual block, fixed prefix
indices, unchanged unselected/generated coordinates and proper cleanup. A failed
gate stops interpretation; tolerances must not be loosened. CPU tests also verify
that changing the configured layer changes the actual modified block, and reject
incompatible code/config/cohort resumes.

Benchmark the full early-block gate, forecast stages using its measured per-cell
cost with **25% buffer**, cap cumulative active execution at **four hours**, and
respect the actual lease deadline with time for artifact preservation. Require
at least **2 GiB durable free disk**, also before native-state saves. A single
GPU lock serializes execution. Preserve failed/partial immutable records. Use
private outbound artifact exchange; no floating IP or public services. Verify
local/private cloud backups before releasing only resources created for A2.

## Site selection and replication

Run all four prefix sites on all still-eligible development pairs. Select one
early site among 0/7/11 by this exact descending priority:

1. Distinct original images with any recovered eligible lamp report.
2. Mean within-image recovery fraction, averaging eligible prompts first.
3. Image-averaged annotated-answer lamp-margin gain.
4. Lowest block index.

This is exploratory selection, not a significance test. Evaluate the chosen early
site and block 19 on every eligible reserved replication pair, including when
development recovered no lamps. No additional layers may be searched based on
replication. Negative results are retained.

## Measurements and interpretation

Primary: actual parsed generated lamp recovery, always with recovered/eligible
pair counts, distinct photographs, and mean/median within-image recovery fraction.
Invalid patched JSON is unsuccessful recovery and a format failure. Incomplete
infrastructure measurements remain unmeasured, with explicit missing counts.

Separate secondary measurements: full canonical answer log likelihood and lamp
margin (full set minus the identical set without lamp), for both annotation and
clean-generated-label families; initial clean-next-logit agreement; other damage
labels added/removed relative to masked output; parse failures; runtime/VRAM;
actual edit norms and exact scope. Means and medians average prompts within an
original image first. Scores are nats, not calibrated probabilities. No p-values
or uncertainty estimates are required for this bounded pilot; any later bootstrap
must resample original images rather than prompts/sites.

Where tokenizer prefix decoding exactly reconstructs each canonical JSON and
monotone character boundaries are auditable, describe score gains from tokens
fully inside damage-label value spans, formatting-only tokens, and mixed-boundary
tokens. Preserve mixed tokens separately and verify the components sum to the
complete-answer gain. Failed boundary audits make this diagnostic unavailable;
they do not change primary endpoints or candidate strings. Keep both families
and full/without-lamp answers separately.

Report recovery as a small layer table and simple graph, with a separate score
panel. Zero recovery is not evidence of zero possible population recovery.
Privileged clean copying does not identify a localized damage concept. If early
copying still only changes scores, propose a later generated-position experiment
using clean states conditioned on the **same token history**, with explicit
alignment after divergence. Do not automatically run it.

## Commands

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_early_run \
  --config configs/experiment-a2-v1-a100.json --predecessor "$PRIVATE_VERIFIED_SOURCE" \
  --dataset-root "$CARDD_ROOT" --output "$PRIVATE_A2_RUN" \
  --reservation-ends-at "$ACTUAL_A100_EXECUTION_DEADLINE"
PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_early_report \
  --run "$PRIVATE_A2_RUN" --output "$NEW_SAFE_REPORT_DIRECTORY"
```
