# Experiment A3 v1 / A100: exact token-group restoration

Prospective protocol, October 16, 2026. New research branch from merged PR #39
(`9ebd91956402095fea122455fd636c18fec94b92`). Implementation and CPU checks precede
any new reservation. **A3 requires a fresh explicit resource approval.** A1/A2
host authorization does not authorize another lease. The GPU study has not run.

## Question and inherited evidence

At zero-indexed post-decoder block 0, which groups of original input-token states
are sufficient to recover a lamp report that gray masking removed, and how much
of the rest of the damage-label set do they preserve?

[A2](../results/experiment-a2-v1-a100/README.md) recovered 35/36 eligible fresh
training pairs at block 0, versus 0/36 at block 19, while changing other labels.
Those records inform planning, code validation and numerical provenance only;
none of their photographs enters the A3 scientific cohort. The proposed late-layer
failure mechanism remains untested. A3 identifies sufficiency among tested token
groups, not a globally minimal token subset, a localized lamp representation or
a causal J-Space concept.

Reviewed/reused: `models/restoration.py`, `models/positions.py`,
`restoration_sites.py`, `restoration_sites_run.py`, `restoration_early_run.py`,
`restoration_early_report.py`, their tests, A1/A2 protocols, complete A2 aggregates,
numerical audits, native captures and private exposure records.

## Frozen settings and exact scopes

[Config](../configs/experiment-a3-v1-a100.json) pins the existing
`Qwen/Qwen2.5-VL-7B-Instruct` model and processor revision
`cc594898137f460bfe9f0759e9844b3ce807cfb5`, unchanged checkpoint-file hashes,
native BF16, `closed_v1` / `closed_v2`, existing greedy 96-token generation,
canonical multilabel ordering, candidate batch size one and gray-128 filling of
the annotated lamp-polygon union. No training, quantization, new lens or model.

Every patched run retains the masked photograph. Clean states come from the
original image's input prefill only. At one block (0), the fixed original-prefix
positions are copied on every cache-free forward. Newly generated and
teacher-forced response coordinates are never directly copied.

The official processor's modality IDs and verified Qwen position maps define:

| Primary condition | Copied original-prefix coordinates |
|---|---|
| Masked baseline | None |
| Image only | All `positions.image` modality tokens |
| Non-image only | Exact complement of image tokens within the original prefix |
| Full prefix | Every original-prefix token; privileged positive reference |

Non-image includes three disjoint base groups: the exact user-question token
span (`user_text`), the assistant-generation template extension
(`assistant_prefix`, including role/control tokens and its terminating newline),
and `template_remainder`. The remainder includes all other structural/template
and any default system-text positions, image boundary markers and user-role/end
markers. It is not defined by subtracting `special`, whose mask can overlap
other roles. Image modality tokens exclude the surrounding image boundary
markers. No group implies a pixel region or a lamp-specific subset.

`prefix_token_groups` requires one unpadded prefill, no response positions,
nonempty disjoint image/question/assistant spans, and an exact image/non-image
partition. Both prepared inputs must have identical group masks. Exact group
indices for every eligible pair are frozen before any scientific patch.

## Fresh cohort and exposure boundary

Verified A1/A2 records exclude **166 distinct training photographs**: the 72-image
A1/A2 engineering/development exposure union plus all 94 A2 fresh screened
photographs, including nonqualifiers. This includes all development and replication
photos. The complete A2 archive and 53 native-state hashes were reverified; the
private union/source digest is frozen in the config. Private identities and raw
answers never enter Git.

Select one new engineering photograph by lowest eligible unexposed training image
ID, and exclude it too. Recruit from the remaining eligible lamp-annotated training
photos in ascending `stable_hash([17, identity])` order. There are 489 eligible
lamp-annotated training photos, 323 before new engineering exclusion and 322 after.

Record both frozen prompts for every screened photograph, including both prompts
on the 24th qualifier. Eligibility requires valid clean JSON containing lamp,
valid masked JSON omitting lamp, lamp annotation and valid polygon/alignment.
Only eligible pairs enter intervention denominators; a photograph need not have
both prompts eligible. Stop at **24 distinct qualifying photographs** or at
**200 additional screened photographs**, whichever comes first. Keep every
screening record and exclusion reason. Do not extend recruitment based on patch
success. If recruitment is short, retain and label the smaller cohort without extending
screening. With zero eligible photographs, preserve all exclusions and stop
without scientific patches. Freeze cohort identities,
eligibility, original-photo hashes, generated tokens and exact token-group maps
before any A3 scientific patch outcomes. The 374-image test split is never loaded.

## Fixed order and conditional exploratory stage

Run clean and masked baselines plus image-only, non-image-only and full-prefix
patches for every eligible pair. Repeated baseline tokens must match frozen
recruitment tokens. All primary cells must complete before any secondary decision.
Infrastructure failure preserves a failed cell and stops; it cannot be silently
retried or omitted. Changed code/config requires a new run directory.

Before execution, fix the secondary choices to exactly:

1. User-question positions only.
2. Assistant-prefix positions only.
3. Image plus assistant-prefix positions.

Run all three, on the same frozen cohort, **only if** at least one primary
non-image patch recovers lamp **or** at least one matched pair recovers with full
prefix and fails with image-only copying. Otherwise record that the trigger was
not met and skip all secondary comparisons. This rule tests non-image
contributions when primary outcomes justify it. It never selects a favorable
subset of secondary conditions or adds further combinations. Choices are frozen
in the initial config; the trigger decision is persisted after all primary cells
and before secondary outcomes. The secondary stage remains conditional
exploration, not independent confirmation.

## Outcomes and denominators

Primary: recovered / eligible image–prompt pairs, photos with any recovery /
qualifying photos, and mean/median within-photo recovery fractions. Average
eligible prompts within each original photograph before summarizing photos. No
pooling with A1/A2 or treating repeated prompts/scopes as independent photographs.
No significance or uncertainty claim is planned.

Report separately for every condition:

- Parsed damage-label-set exact agreement with the original clean generated set
  and with the CarDD annotated set; JSON formatting bytes are not the target.
- Non-lamp annotated labels reported/missing; true labels present in the clean
  answer retained/lost; true labels added relative to masked generation.
- Non-lamp unannotated labels reported, and the subset newly introduced relative
  to masked generation. An unchanged masked false claim is not newly introduced.
- Annotation disagreements: non-lamp annotated omissions plus unannotated reports.
  These are reference-specific discrepancies, not proof of visual absence.
- Parse validity. Invalid JSON counts as unrecovered and unsuccessful exact-set
  agreement. Its collateral labels remain unknown rather than invented losses;
  collateral summaries expose valid-pair and valid-photo denominators.
- Full-answer LL and paired lamp-answer margin (full candidate minus the same
  candidate without lamp), each for annotation and clean-generated-answer families,
  as mean/median gains in nats relative to masked baseline. Never percentages or
  calibrated probabilities. Retain audited token-region diagnostics separately.
- Initial clean-next-token logit agreement; actual BF16 replacement errors;
  copied-position counts, counts actually changed (any hidden coordinate differs),
  per-forward L2 norms and image-averaged prefill norm/count summaries.

Invalid outputs remain completed unfavorable measurements. Infrastructure failures
remain incomplete; all eligible denominators are shown, observed counts retained,
and image-level summary endpoints are null until the whole condition completes.
Group sizes/norms differ. No norm-matched or controlled-magnitude claim is made.

## Engineering gate and preservation

Before recruitment, use both prompts on the new excluded engineering photo.
Across all six admitted block-0 scopes, run no-op, zero-edit, masked-to-masked
identity copying and clean copying. Also run no-op, zero-edit and clean-state
copying at block 27's pre-generation position, plus clean/masked baselines.
This is **58 saved engineering cells**, **40 identity comparisons**, and two
final-block clean-next-logit sanity checks.

Reuse exact token/grid and model-derived RoPE alignment, native-dtype captures,
independent post-hook output verification, teacher-forced batch-one scoring and
cache-free generation. Verify every unselected coordinate, including generated
positions, remains unchanged. The independent observer also checks actual
changed-token counts. No-op/zero/masked-copy generated tokens, LL and next logits
must match masked baselines within the unchanged `1e-5` tolerances; native copies
and unselected coordinates must have exactly zero error. Any gate failure stops
scientific interpretation. Do not relax tolerances.

Freeze source/config/dependency hashes and exact checkpoint bytes. Save native
clean/masked prefill tensors, immutable attempted cells, all screening/exclusion
records, resource admissions and execution sessions. Resume checks protocol/code,
cohort masks, pixels, prepared inputs and baseline tokens; failed cells remain
immutable. The reporter rechecks saved scope traces, masked-input lineage and
native-file hashes. After GPU execution, independently reconstruct cohorts,
all measurements, source/photo/state hashes and ordering from retrieved raw
records before interpreting or publishing scientific aggregates.

## Resource proposal — approval pending

Intended resource: one full 80GB A100 visible to one execution queue on CHI@UC,
matching A2 BF16. Available node type has four physical A100s, so **a new four-GPU
host reservation requires fresh explicit approval**, with only one GPU exposed.
Propose a single lease of **at most four hours**, releasing early after verified
private backups. This permits at most four active single-GPU hours; reserving the
whole four-device host for four hours allocates at most 16 device-hours, including
its three unused GPUs. No new lease or instance is created by local validation.

Expected active execution is approximately **one to two hours**, based on A2's
4.154-second engineering-cell benchmark and 39-minute complete run. The A3
worst-case planning workload is 1,280 conservative cell-equivalent units after
engineering: 800 screen units (two per screened pair), at most 384 scientific
cells (96 clean/masked baselines plus 288 group patches), plus 96 capture units.
At the inherited benchmark with a 25% buffer this is about **111 minutes**, plus
the engineering gate, provisioning/model download and verified retrieval. This
is a planning estimate, not a new measured A3 GPU benchmark.

After approval, measure the two-prompt 58-cell gate and recalculate admission for
the full bounded workload, then separately for primary and any secondary stage,
with at least 25% time buffer, a four-hour cumulative wall cap, the actual lease
deadline and a 2 GiB durable-disk reserve. A forecast that does not fit stops
rather than loosening scientific settings. One visible GPU, one lock/queue,
private credentials/data, no floating IP, no public ingress or SSH service/socket.
Use private disk and private cloud artifact backups. Verify archive hashes,
extract and audit raw records before deleting only this study's owned instance
and lease. Retain teardown proof and all unsuccessful/partial records.

## Execution after fresh authorization

```bash
PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_scope_run \
  --config configs/experiment-a3-v1-a100.json \
  --exposure-source /private/experiment-a3-exposure-source.json \
  --resource-approval /private/experiment-a3-resource-approval.json \
  --dataset-root /authorized/CarDD --output /private/a3-run-01 \
  --reservation-ends-at '<actual approved lease deadline>'

PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_scope_report \
  --run /private/a3-run-01 --output /private/a3-report-01
```

Deliver safe aggregate JSON/CSV, scope diagram, behavior/collateral graph, separate
score panels, numerical audit, plain-English interpretation and next-step choice
based on actual scope evidence. Keep source scripts/individual records private
as appropriate. Open a reviewable PR without automatic merge. Preserve all prior
artifacts, slides, demo and collaborators' local changes. No further experiment
or final-test evaluation is authorized automatically.
