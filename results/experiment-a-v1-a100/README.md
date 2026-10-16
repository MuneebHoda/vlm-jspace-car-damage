# Experiment A: A100 restoration-site pilot

**Completed October 16, 2026. Clean-prefix replacement restored next-token logits
and improved complete-answer scores, but did not restore generated lamp reports
at any tested site.** This is an exploratory training-only result for the pinned
Qwen2.5-VL-7B model and this intervention protocol. Human research review is pending.

## Main result

All 13 pilot conditions recovered **0/16** eligible image-prompt pairs, representing
13 original training images. These included pre-generation positions at blocks
19/22/26/27, and final-user, all-image-token and full-prefix replacement at
19/22/26. Block 27's other scopes were not tested.

Full-prefix replacement at block 19 increased the image-averaged paired lamp-answer
margin by **2.3715 nats** and the full annotated-answer likelihood by **1.6847 nats**.
Its median image margin gain was 0.7193 nats; all 13 pilot images had positive
image-averaged margin gains. Block 22's full-prefix mean gain was 1.1893 nats, but
its median was only 0.0036 and 7/13 images improved, indicating substantial variation.

The prespecified score threshold triggered confirmation on **eight reserved pairs
from six image-disjoint training images**. The primary block-19 full-prefix site
again recovered **0/8**, while its mean lamp-margin gain was **2.7349 nats**.
The prespecified neighboring block 18 recovered **0/8** with a **4.1005-nat** mean
gain. All six confirmation images improved on the annotation-based margin at both
sites. These are score-only findings, not behavioral restoration.

Full-prefix patches at 19/22/26 reproduced clean next-token logits in every pilot
pair. The block-27 pre-generation patch did too. Both confirmation sites matched
clean next logits in all eight pairs. This readout equality is distinct from
recovering the complete generated damage report.

![Separate generated-recovery and answer-score endpoints](restoration-endpoints.png)

![Independent-image confirmation](confirmation-scores.png)

## Layer-by-scope results

Blocks are zero-based post-decoder outputs. All gains below compare the same
masked photograph with its patched counterpart. Scores average prompts within an
original image before averaging images. The lamp margin is LL(full canonical
annotated set) minus LL(the same set with only lamp removed). Gains are **nats,
not calibrated classification probabilities**. Repeated conditions/prompts are
not independent images; do not treat the 224 patch assessments as 224 examples.

| Stage | Block | Scope | Recovered / completed pairs | Original images | Full-answer LL gain | Lamp-margin gain | Clean next logits matched |
|---|---:|---|---:|---:|---:|---:|---:|
| A | 19 | pre_generation | 0/16 | 13 | +0.0579 | +0.1040 | 0/16 |
| A | 22 | pre_generation | 0/16 | 13 | -0.0425 | +0.0306 | 0/16 |
| A | 26 | pre_generation | 0/16 | 13 | -0.0143 | +0.0186 | 0/16 |
| A | 27 | pre_generation | 0/16 | 13 | -0.0417 | +0.0000 | 16/16 |
| B | 19 | final_user | 0/16 | 13 | +0.0176 | +0.0331 | 0/16 |
| B | 19 | image | 0/16 | 13 | +0.4575 | +0.4334 | 0/16 |
| B | 19 | prefix | 0/16 | 13 | +1.6847 | +2.3715 | 16/16 |
| B | 22 | final_user | 0/16 | 13 | +0.0201 | +0.0077 | 0/16 |
| B | 22 | image | 0/16 | 13 | +0.1275 | +0.1737 | 0/16 |
| B | 22 | prefix | 0/16 | 13 | +1.0095 | +1.1893 | 16/16 |
| B | 26 | final_user | 0/16 | 13 | +0.0103 | +0.0047 | 0/16 |
| B | 26 | image | 0/16 | 13 | +0.0159 | +0.0159 | 0/16 |
| B | 26 | prefix | 0/16 | 13 | +0.4470 | +0.4605 | 16/16 |
| C | 18 | prefix | 0/8 | 6 | +2.5526 | +4.1005 | 8/8 |
| C | 19 | prefix | 0/8 | 6 | +1.9482 | +2.7349 | 8/8 |

The numerical classification and continuous scores are retained in
[aggregate.json](aggregate.json), the full table in
[restoration-sites.csv](restoration-sites.csv), and per-condition medians/ranges,
parse checks and actual edit-norm ranges in [audit.json](audit.json).
The frozen 0.5-nat expansion rule is a descriptive threshold, not a significance
test or evidence that smaller gains are exactly zero. Untested sites are not null
results. No confirmatory p-value claim is made.

Using the paired **clean-generated label set** instead of annotations gives mean
lamp-margin gains of +2.2007 nats for the block-19 pilot, +1.3674 in block-19
confirmation and +2.4598 at neighboring block 18. The primary confirmation's
clean-report median is +0.4789, with 5/6 images improving. Both answer families,
including this variation, are exported in
[clean-report-scoring.csv](clean-report-scoring.csv). All candidate token IDs and
token-level log likelihoods remain in the private archive.

## Selection and complete audit

The fixed seed-17 ordering screened **140 pairs from 70 lamp-annotated training
images** using the two frozen prompts. Exactly **24 pairs qualified**: clean
outputs reported lamp damage and masking removed it. The other **116 pairs** were
excluded because the clean run did not report lamp damage. There were no geometry,
processor/RoPE alignment, parse or mask-removal exclusions and no eligible pairs
silently dropped. The first 16 qualified pairs form the pilot (13 images); the
remaining eight form confirmation (six other images). Image overlap is zero.

There were **272 scientific baseline-and-patch assessments**: 48 baseline cells
and 224 patch cells. Every condition completed; every generated response parsed.
Independent checks found **zero duplicate keys**, **zero native state-copy error**
and fixed original-prefix positions in all **5,337 saved hooked-forward records**
(counting distinct scored texts once). All **40 native clean/corrupted state files**,
1,862,940,424 bytes in total, match their recorded SHA256 values and selected-input
hashes. The 19 selected photographs match the authorized local training dataset.
Source hashes for all 42 package modules, config and dependency lock match the
clean producer commit. Local and remote aggregate reports are identical.

**No test images were read or evaluated.** The frozen 374-image test set and all
October 2 predecessor results remain unchanged. Private photographs, individual
outputs, masks, raw activations, credentials and cloud resource IDs are outside Git.
The 1,494,514,250-byte private archive is preserved locally and in private Chameleon
storage; its SHA256 is recorded in [run-provenance.json](run-provenance.json).

## Numerical controls and resources

The real 7B **23-cell engineering gate passed** before screening. All 14 no-op/zero
comparisons had identical generated tokens and zero answer-LL/next-logit error.
All native BF16 replacements were exact; the final-block clean-next-logit maximum
error was zero. Model-derived RoPE and processor alignment passed. The benchmark
averaged 3.45945 seconds per cell at 15.63 GiB peak VRAM. See
[engineering-2026-10-16.json](engineering-2026-10-16.json).

The user authorized the [A100 hardware amendment](../../docs/experiment-a-v1-a100.md)
after H100 capacity failures. The run used **one visible full 80 GB A100**, native
BF16, the original model revision, and unchanged scientific settings/tolerances.
The charged runner time was **1,988.68 seconds (33.14 minutes)**; peak scientific
VRAM was **15.71 GiB**. All stages passed their recorded 25%-buffered resource
admission checks. Free disk remained far above 2 GiB. The four-A100 bare-metal
host was reserved for four hours and used one GPU; the server was released after
about 69 minutes and its lease canceled early. No experiment instance or lease
remains. No floating IP, public SSH service or public demo was exposed. See
[teardown.json](teardown.json).

The first startup stopped before model inference because a filtered Hub download
omitted README/.gitattributes cache metadata. Its failed log/archive are preserved.
Completing the same pinned snapshot allowed the identical source/config run to
resume. No weights, scientific parameters or tolerances changed.

Producer: `8b6b4914ba0f96be481bacc4080da7da8927d7f3`.
Model/processor: `cc594898137f460bfe9f0759e9844b3ce807cfb5`.
CPU validation: **264 tests passed**, Ruff lint/format, strict mypy and tracked-file
policy passed; producer CI passed. The raw resource, checkpoint and code/config
hashes are in [run-provenance.json](run-provenance.json).

## Interpretation and next experiment

The previous layer-22/pre-generation null now has a wider tested boundary:
several later layers and broader original-prefix scopes also failed to restore
free generation in this pilot. Full-prefix copying changed answer likelihoods and
restored the initial next-token distribution. Correct numerical intervention is
therefore insufficient evidence of behavioral restoration.

This does **not** establish that damage information is unused or that all internal
restoration fails. Only the original input-prefix coordinates are patched on each
cache-free forward; newly generated token positions remain unpatched. Earlier
blocks, matched generated-token interventions, other corruption schemes and other
prompt families remain unresolved. The observed zeros do not imply a zero
population recovery probability. The small training cohort and A100 execution
limit generalization; no H100 replication was run.

The next justified study should preregister an earlier-block search (for example
0/7/11) with the same controls and fresh image-disjoint confirmation. A subsequent
comparison can patch generated positions using clean states conditioned on the
**same token history**, with explicit alignment after any answer divergence.
Establish behavioral sufficiency before beginning J-Space decomposition. Full-state
copying remains a privileged diagnostic and does not identify a localized damage
concept or a deployable detection method.
