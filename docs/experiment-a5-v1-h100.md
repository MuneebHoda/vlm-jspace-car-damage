# Experiment A5 v1 — spatially localized visual-token restoration

Status: protocol frozen before the separately authorized H100 run. A5 completed
October 23, 2026; the saved-state audit passed and compute was released. See the
[measured results and post-run reporting fix](../results/experiment-a5-v1-h100/README.md).
Human scientific cross-review remains pending.

## Basis and dependency

PRs [38](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/38),
[39](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/39) and
[40](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/40) are merged.
[A4 / PR 41](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/41) remains draft
and unmerged. Its actual H100 run completed October 22, 2026 at 10:50 PM Central;
independent scientific audit and final CPU CI passed; private backups preceded
release of its VM, lease, boot disk and security group. A new read-only cloud check
again confirmed no active A4 compute or lease. A5 does not alter its source tree,
private records, approval or resources.

A5 branch `research/experiment-a5-spatial-restoration` starts at audited A4 result
commit `b2aff262985acbf6a2b4ca5da68faac4b2a5a750`; its stacked PR targets A4's branch.
This dependency is intentional: immutable cell storage, input/hook invariants,
score and collateral machinery are reused. Neither branch may be merged automatically.

## Frozen question and model

Can clean post-decoder-block-0 states at image-token positions whose spatial origins
overlap the lamp polygon restore actual generated lamp reporting in the gray-masked
photograph? This is a privileged clean-reference diagnostic, not a detector.

[Config](../configs/experiment-a5-v1-h100.json) fixes zero-indexed post-block 0,
Qwen2.5-VL-7B revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, native BF16,
the existing two closed-label prompts, canonical labels, seed 17, greedy cache-free
decoding and the unchanged original-polygon gray fill 128. No test photographs,
slides, demo, A6 or A7 execution are in scope.

## Original-pixel correspondence

The pinned [preprocessor settings](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/preprocessor_config.json)
use patch size 14, temporal replication 2 and spatial merge size 2. The actual
Transformers 5.17.0 image processor dynamically resizes the photograph to dimensions
that are multiples of 28, within its pinned pixel limits; those merged tiles are
28 processed pixels across, **not 28 original-image pixels**.

For each pair, reconstruct processing from the original RGB photograph and require
bit-identical `pixel_values` and `image_grid_thw` to the real clean prepared input.
Require one unpadded still-image prefix, matching modality masks and merged-token
count. Derive original coordinates by the exact width/height scale of that actual
grid. No crop, pad, rotation, alternate processor, video or response-token mapping
is supported; an unsupported correspondence stops the experiment.

The [official patchifier](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py)
groups subpatches before flattening. Unique merged-cell markers are run through the
actual processor to verify its grouping and order for each grid. The
[vision forward](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
permutes these groups for window attention, then inversely permutes merged output.
A tiny marker-only instance executes this official forward on three grids, including
nontrivial window permutations; it loads no pretrained weights. The decoder's
masked scatter then consumes image features in image-modality sequence order.
The four relevant installed source-file hashes are frozen in the configuration.

Rasterize the lamp polygon union with the existing inclusive Pillow routine.
Treat each original raster pixel as a unit square. Compute exact integer cumulative
areas at rational inverse-resize tile boundaries; do not resize a binary mask or
substitute a bounding box. A merged tile qualifies if **at least 1%** of its nominal
original-coordinate area intersects the lamp raster. This threshold is frozen
before outcomes. Save all overlap fractions, original/processed dimensions,
sequence positions and mask checksum. Empty region selections are explicit
unavailable conditions, never a changed threshold.

Bicubic antialiasing can spread a pixel perturbation across tile boundaries. Record
the actual processor-pixel-change positions separately from nominal patch origins.
The vision encoder and decoder can mix information across regions. A verified
spatial origin does not imply an exclusively local receptive field or concept.

## Fixed paired conditions and controls

A = masked, no patch. B = full original prefix. C = all image tokens. D = lamp-region
image tokens. E = all image tokens except D. F = exactly `len(D)` random image tokens
outside D, sampled without replacement using a SHA256-derived seed from 17 and the
original photo identity. G = an integer translation of D's exact merged-token
footprint, preserving its count and shape, within the image grid and disjoint from D.

Enumerate all valid G translations. Choose minimum summed overlap with **all**
annotated damage; break ties by a seeded stable hash. Prefer zero annotation overlap
whenever it exists. If none is zero, retain the least-overlapping candidate and flag
it as annotation-positive; never call it undamaged. If no shape translation exists,
G is unavailable. F is unavailable if insufficient outside tokens exist. E is
unavailable if empty. No arbitrary subset searches or outcome-driven control choice.

Three separately labeled magnitude diagnostics use C, F and G, interpolating
`masked + scale*(clean-masked)` at those positions to the same-pair **native D edit
L2**, then round the actual source to BF16. Audit the actually rounded source/norm.
Qualification requires a nonzero target/source norm and at most 0.1% relative norm
error. Zero/unmatched diagnostics remain explicitly labeled. These are not exact
native copying and do not equate direction, local magnitudes, information or geometry.
No generated response position or text position can enter an image-region patch.

## Cohort, failures and frozen selection

The private source reverified the complete A4 archive, immutable producer, 48 module
hashes, 100 screening records and 36 native-state files, chained to the already
verified A1–A3 exclusions. **291 distinct training photographs** are excluded.
CPU photographic development opens only four already-exposed images, eight prompt
pairs, all already within that exclusion set. Those are development mapping checks,
not A5 inference or independent recovery evidence.

Reuse A4's exposed engineering image for the new hardware/mapping gate. Fresh
scientific screening orders remaining eligible, annotated-lamp training photographs
by `stable_hash([17, identity])`, maximum **200 photographs**, with both prompts fully
recorded for each. Stop at the first **24 photographs** having at least one eligible
pair, or at cap/data exhaustion. Eligibility remains annotated lamp, valid clean
lamp report and valid gray-masked omission. Geometry availability and patch outcomes
do **not** affect recruitment or replacement. Freeze the entire cohort/maps before
patches; evaluate every eligible pair under every fixed condition.

All unavailable controls, geometry/alignment failures, invalid generations, negative
recoveries and failed cells remain recorded. Unavailable conditions retain the full
eligible denominator and have null full-cohort summary endpoints; no silent subset
estimate or favorable replacement. A correspondence-verification failure is fatal
and cannot be interpreted as a valid localized intervention. New source after a
failure requires a new immutable run, not overwriting cells.

## Numerical gate and resource admission

A4 authorization cannot authorize A5. Require a fresh A5 approval record, one reserved
and visible full H100, one queue, at most four hours / 16 SUs and explicit A4 resource
release verification. Reject a MIG partition. No reservation is created before
CPU validation and explicit authorization.

The new **64-cell gate / 40 identity comparisons** covers both prompts: existing
prefix/image no-op, zero-add, masked-to-masked and native-copy checks; corresponding
checks at D/E/F/G; three magnitude controls; and final-block-27 next-logit sanity.
All copied native values and unselected/generated coordinates require exactly zero
error. LL and logit parity remain 1e-5; no tolerance is loosened. Freeze source,
config, dependency lock, checkpoint, processor proof, masks, native states and cells.
Use the existing single-queue file lock, immutable checksums/resume and cumulative
execution accounting. Inputs, grid, sequence and actual model RoPE must align.

The planning estimate reuses the **measured A4 H100 gate rate of 2.8745 seconds/cell**
and a more conservative 5 seconds/cell planning rate. It is **not** a newly measured
A5 GPU benchmark. CPU processing is measured separately. The first authorized A5
GPU action is its full representative gate; use the larger of its new measured rate
and the frozen 5-second/cell planning floor to admit the
bounded workload with at least a 25% buffer before science starts.

Maximum actual scientific assessments: 48 eligible prompt pairs × (2 baselines +
6 native patches + 3 diagnostics) = **528**, plus **64 engineering assessments**.
Screening can require 800 generated answers; including conservative capture/pass
allowances gives **1,616 post-gate cell equivalents**. At 5 seconds each plus 25%,
that is 168.3 minutes, plus roughly 5.3 minutes gate and up to 20 minutes setup.
Reserve up to four hours, stop execution at lease end minus 15 minutes, and leave
that final interval for verified preservation/teardown. Actual admission can refuse
the study rather than overrun or reduce its fixed conditions opportunistically.

Proposed KVM@TACC `g1.h100.pci.1`: one full GPU (at least 80 GB), API-advertised
48 vCPUs / 250000 MB RAM, an owned 100 GiB boot disk with delete-on-termination,
one visible GPU and one queue. Require 60 GiB initially free, 2 GiB durable reserve
and 6 GiB archive/checkpoint headroom. Remaining training **metadata only** bounds
visual tokens at 1,296, giving under 1 GiB for 48 pairs of clean/masked BF16 native
states with a conservative 100 text-token allowance. A4 peak VRAM was 15.72 GiB;
budget at least 24 GiB for model/activation use and verify actual peak. No weights,
licensed photographs or private inference records enter Git.

[Published KVM pricing](https://www.chameleoncloud.org/learn/frequently-asked-questions/)
is 4 SUs/hour for one full H100 VM, maximum **16 SUs** for this reservation; KVM
storage is not charged against SUs. Capacity estimates are read-only and must be
rechecked immediately before any authorized booking. No floating IP/public SSH.
Private cloud snapshots plus local archives must be hash-verified before deleting
only owned VM/lease/boot disk/security group and revoking new run-scoped credentials.

## Reporting and A6 handoff

Primary endpoint: actual generated lamp recovery, pair counts and photographs with
any recovery. Average eligible prompts within original photographs before mean and
median. Keep clean-answer and annotation-set agreement distinct, and report valid,
invalid, unavailable and missing denominators. Retain correct non-lamp labels,
omissions, newly introduced unannotated labels, copied visual fraction, actual
changed counts and BF16 edit norm. LL/margins and next-token scores are separate
numeric readouts, not calibrated probabilities or substitutes for generation.

The post-run CPU audit reconstructs original photographs, actual processor inputs,
spatial maps, eligibility/order, frozen positions, source/state hashes, native/scaled
prefill edits, raw answer labels/collateral metrics and paired answer-score gains.
It loads no pretrained model weights. Float64 metadata portability uses 1e-12
relative/absolute comparison; original scientific 1e-5/zero-error thresholds remain.

Figures 1–2 show the first two photographs in frozen cohort order, never selected
for recovery: original photo, annotated raster and exact mapped origins, then exact
replaced prefix positions. Licensed photograph panels remain private. Figure 2 has
no image pixels and can be exported safely. Figures 3–5 show recorded recovery,
recovery versus copied visual count and collateral labels. No A5 measurement graph
is presented as real evidence before a GPU run.

Each private cell exposes layer, exact image indices, native clean/masked state key,
copy/interpolation direction, actual norm/changed count, generated label set,
scores/collateral outcomes and source/mapping provenance for A6/A7 reuse. If D restores
reliably with less collateral than C and controls, A6 should prospectively compare
compact J-Space directions against that fixed native reference and matched random
controls on separate training images. If D fails while C succeeds, report that
negative localization result and let A6 test distributed visual directions using C
as the positive reference. If C itself fails, resolve the reference failure first.
No A6/A7 experiment runs automatically; human review remains pending.
