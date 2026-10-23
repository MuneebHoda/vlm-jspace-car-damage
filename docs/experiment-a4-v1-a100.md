# Experiment A4 v1: fixed token-group additions and omissions

Prospective protocol, October 22, 2026. Branch
`research/experiment-a4-token-groups`, based on latest main `e4e278d`, after merged
PRs [#38](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/38),
[#39](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/39) and
[#40](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/40).
**GPU evaluation has not run. A new lease requires explicit approval after CPU
validation and this resource proposal.** No automatic merge.

## Question and inherited evidence

A2 block-0 full-prefix copying recovered 35/36 eligible fresh training reports.
A3 image-only, non-image-only and full-prefix copying recovered 29/34, 0/34 and
33/34. Image-plus-assistant recovered 32/34, but missed two full-prefix successes
and recovered one different pair. Broad copying also changed non-lamp labels.

A4 asks which additional original-prefix token groups support restoration beyond
image-only copying, and whether the remaining report is preserved. Additions
examine sufficiency relative to image copying; omissions examine dependence on a
group within the full patch. Neither establishes universal necessity, a minimal
subset, isolated semantic information or selective J-Space manipulation. Text-role
states may contain image-conditioned information. Interactions and redundancy
remain possible.

Reviewed: merged PR protocols, result tables, numerical/provenance audits, private
A1/A2 exposure source, verified A1/A2/A3 archive digests and A3 raw records. A fresh
CPU rerun of A3's independent audit passed all 272 scientific cells, 204 patches,
36 native-state hashes, 24 photo hashes and 46 frozen source modules, including
5,181 hook records and 45,476 generated/teacher-forced coordinate comparisons.
No previous results or private source records were rewritten.

## Frozen input and token definitions

[Config](../configs/experiment-a4-v1-a100.json) pins Qwen2.5-VL-7B model,
processor and tokenizer revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, the
exact A3 checkpoint-file hashes, native BF16, both `closed_v1` / `closed_v2`
prompts, greedy 96-token generation, candidate batch size one, canonical taxonomy
ordering and gray-128 union of all annotated lamp polygons. No new model/lens,
quantization, fine-tuning or offload.

Use zero-based **post-decoder block 0**. Four pair-specific disjoint base groups
must exactly cover the unpadded original prefix:

| Group | Exact coordinate source |
|---|---|
| I: image | Official processor modality image mask |
| Q: user question | Verified user-text template span |
| A: assistant prefix | Verified generation-template extension, including control tokens/newline |
| T: template remainder | Prefix complement of I ∪ Q ∪ A, including remaining system/structural and image-boundary tokens |

Both prepared inputs must have identical input IDs, masks, image grid and
model-derived RoPE IDs/deltas. Image modality tokens are not an asserted lamp
pixel region. Freeze the exact group indices for every eligible pair before
scientific patches. Keep masked pixels fixed; copy original prefill states at
fixed coordinates on every cache-free generation and teacher-forced forward.
Never directly copy generated or teacher-forced response positions.

| Condition | Copied coordinates | Fixed paired reference |
|---|---|---|
| Masked baseline | none | untreated |
| Image only | I | full prefix |
| Non-image only | Q ∪ A ∪ T | full prefix |
| Full prefix | I ∪ Q ∪ A ∪ T | privileged positive reference |
| Image + question | I ∪ Q | image only |
| Image + assistant | I ∪ A | image only |
| Image + template | I ∪ T | image only |
| Full without question | I ∪ A ∪ T | full prefix |
| Full without assistant | I ∪ Q ∪ T | full prefix |
| Full without template | I ∪ Q ∪ A | full prefix |

All nine patches are mandatory on the same frozen cohort. There is no conditional
trigger, subset/layer search or favorable-outcome stopping rule. Complete these
comparisons before the fixed magnitude diagnostics.

## Magnitude diagnostics fixed before execution

Two additional diagnostic sources: full prefix and image-plus-assistant, each
scaled toward the same pair's native image-only L2 edit magnitude. Compute
`alpha = ||clean_I − masked_I||₂ / ||clean_S − masked_S||₂` and prepare
`BF16(masked_S + alpha * (clean_S − masked_S))`. Compute the scale using CPU
float64 reductions of saved native BF16 states, then audit the actual rounded
source and GPU edit norm/count at unchanged `1e-5` diagnostic tolerance. No alpha
or scope is selected using outcomes. These sources are interpolated diagnostics,
not original clean-state copies; exact native copying remains the primary study.

Declare a diagnostic magnitude matched only for a nonzero target with actual L2
relative error ≤0.001 (0.1%). This new descriptive matching criterion does not
relax any established parity or copy-error tolerance. Zero targets and rounding
misses remain reported as unmatched diagnostics with actual recovery, never
silently excluded or relabeled as matched. Report how often rounding leaves the
selected source identical to native clean. Do not iterate scales or add controls
after observing behavior. Close total norms alone do not match position count,
direction, per-position magnitude or semantic information, and do not establish
selectivity.

## Fresh recruitment and leakage protection

The verified exposure source excludes **240 distinct training photographs**:
166 in the A1/A2 union plus A3's new engineering photograph and all 73 A3 screened
photographs, including nonqualifiers. `scripts/prepare_a4_exposure.py` rechecks
all three full-archive digests, the frozen prior source, original A3 source-module
hashes, 146 screen hashes and 36 native-state hashes. The resulting private source
SHA256 is frozen in the A4 config. Individual identities remain outside Git.

Select the lowest numeric eligible lamp-training image ID outside that union as
new engineering material and exclude it. Sort the remaining eligible lamp-training
photos by `stable_hash([17, identity])`. Screen **at most 200 photographs**, always
recording both prompts, including both on the 24th qualifier. Retain every attempt
and exclusion. Eligibility requires an annotated lamp, parsed clean generation
reporting lamp, parsed masked generation omitting lamp, and valid polygon/input
alignment. Only qualifying image–prompt pairs enter the intervention denominator.

Stop at **24 qualifying photographs** or the screening cap. If fewer qualify,
freeze and report the smaller cohort; never extend recruitment based on patch
results. Zero qualifiers stop before scientific patches. Freeze identities,
annotation/photo hashes, clean/masked tokens and token groups first. Exclude prior
and new engineering material again on resume. The 374-image test set is never
loaded or inspected; screening and engineering use training only.

## Measurement, incomplete records and inference limits

Primary: actual generated lamp recovery / eligible pairs, distinct recovered /
eligible photos, and mean/median within-photo recovery fractions. Average eligible
prompts within each original photograph before reporting photo means/medians.
Do not pool with A1–A3 or count repeated prompts/scopes as independent images.
No confidence intervals, p-values or population equivalence claim are planned.

Every condition reports clean-generated and annotation label-set exact agreement;
true non-lamp labels reported/missing and clean true labels retained/lost;
unannotated labels reported and newly introduced relative to masked generation;
JSON validity, attempted/completed/missing counts, valid collateral denominators;
copied and actually changed token counts, actual per-forward edit norms; complete
annotation/clean-report answer LL and paired lamp-answer margins in nats; and
initial next-token KL, RMS/max-logit difference and argmax agreement. Nats are
not percentages or calibrated class probabilities. Unannotated is not proof of
visual absence.

Invalid JSON counts as unrecovered and non-exact; its collateral labels remain
unknown. Infrastructure failures are immutable failed cells and stop the queue;
no silent retries or omissions. Incomplete conditions retain observed counts but
have null image-level endpoints. Preserve all unfavorable outcomes.

Paired outcome tables retain both-recovered, scope-only, reference-only and neither
counts, within-photo recovery differences and valid-pair collateral differences.
Separately analyze every fresh matched pair where image-only fails and full prefix
succeeds, including all fixed scopes' outcomes and distinct-photo denominators.
A3's four such pairs are context only, not reused observations. If no fresh rescue
pairs occur, report that rather than manufacturing a subgroup.

## Engineering, immutable execution and audits

Run an **86-cell gate** on both prompts of the excluded engineering photograph:
82 native cells (clean/masked baselines, four modes at nine block-0 scopes and
three modes at block-27 pre-generation) plus four fixed scaled-source cells.
The native gate contains **58 identity comparisons** and two final-block sanity
checks. No-op, zero and masked-to-masked copies require identical generated tokens
and LL/next-logit errors ≤1e-5. Native replacement and every unselected/generated
coordinate must have exactly zero error. Any failure stops interpretation.

Reuse the pinned adapter, position maps, scoped hooks and independent output
observer, complete-answer scoring, immutable `CellStore`, private native captures
and cumulative `ExecutionBudget`. Shared A3 engineering/report functions accept
explicit A4 scopes/plans; their A3 defaults and all prior artifacts stay unchanged.
CPU regression checks include the existing A3 workflow.

Freeze clean producer commit/config/source/lock hashes, approval digest and actual
lease deadline. Reject dirty GPU producers, incompatible resumes, changed native
captures, cohort inputs or baseline tokens. Preserve all screening and failure
records. The A4 reporter rechecks frozen scope/masked-input lineage, source-file
hashes and labels, and independently reconstructs native prefill changed-position
counts and edit norms with float64 CPU accumulation. Before publication, verify
archive inventories, original training-photo hashes, deterministic recruitment,
engineering cells, producer hashes and the complete private source record chain.

## Chameleon proposal — approval pending

Intended reservation: one full **CHI@UC A100 80GB PCIe host**, matching A3. Its node
type has four physical A100s; expose **one GPU** to **one queue**. Maximum lease:
**four hours**, including setup and verified preservation; release early. This
can reserve at most **16 physical GPU capacity-hours**, with at most four active
single-GPU hours. No additional lease, hardware substitution or paid service is
automatically authorized.

Worst-case workload: 86 gate assessments; up to 800 screening generation units;
at most 48 eligible pairs × (2 complete baselines + 9 native patches + 2 scaled
patches) = **624 scientific assessments**, plus private captures and preparation.
Conservative post-gate admission uses **1,712 cell equivalents**, including
recomputed captures/baseline overhead for both stages. At A3's measured
4.77924 seconds/cell and 25% buffer, this is approximately **170.5 minutes** after
the gate. The 86-cell gate adds roughly seven minutes at the inherited rate.
Provisioning, checkpoint staging and backup retrieval are additional. This is a
planning estimate, not a measured A4 benchmark; typical active time may be lower
because screening can stop at 24 qualifiers.

After authorization, remeasure the complete A4 gate and admit the bounded study
and each stage against the smaller of remaining four-hour cumulative cap and
actual execution deadline, retaining at least a 25% time buffer. Set the execution
deadline before the lease end to allow at least 15 minutes for preservation.
If the forecast does not fit, preserve the gate/partial records and stop; do not
relax settings or create another lease.

Plan **60 GiB free working disk** for approximately 15.5 GiB pinned weights,
existing CPU/CUDA dependencies, private training inputs, source staging and
retrieval headroom. Expected new raw output is under **2 GiB**, with **6 GiB**
headroom for raw records, archive and a verified local copy; these are estimates
based on A3's 451 MB archive and larger A4 cohort/condition bounds. Keep the
existing **2 GiB durable reserve** throughout. Actual prefix lengths determine
native-state storage. Verify both private cloud and local backup hashes/inventory
before deleting only this study's owned instance/lease. Preserve existing data,
volumes, archives and unrelated resources. No floating IP or public SSH/demo.

The old study-scoped credential currently returns 404. Browser project-dashboard
sign-in is still present; current CHI@UC inventory and quota must be rechecked
before booking, with same-scope credential refresh if needed. No A4 resource has
been created. The [current official allocation FAQ](https://www.chameleoncloud.org/learn/frequently-asked-questions/)
charges a four-A100 bare-metal host at 16 service units per reserved hour: the
four-hour proposal can consume **64 project SUs**, even with one visible GPU.
Remaining project quota and actual capacity still need rechecking. No paid
commercial service is proposed. Request approval before any new lease.

## Commands after authorization and immutable producer commit

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_groups_run \
  --config configs/experiment-a4-v1-a100.json \
  --exposure-source /private/a4-exposure-source.json \
  --resource-approval /private/a4-resource-approval.json \
  --dataset-root /authorized/CarDD --output /private/a4-run-01 \
  --reservation-ends-at '<actual lease end minus preservation time>'

PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_groups_report \
  --run /private/a4-run-01 --output /private/a4-report-01
```

Deliver comparison table, generated-recovery figure, other-label figure, separate
numerical-score figure, exact engineering token schematic, paired/rescue tables,
actual token/norm summaries, complete attempts/exclusions and audits. Interpret
sufficiency/dependence in this intervention only. Recommend image-region token
isolation when group-level information remains broad/collateral; recommend a
controlled J-Space component study only if replicated generated recovery and
preservation evidence support narrowing the internal intervention. Choose from
the actual complete evidence, not from numerical score gains alone. Human
scientific cross-review remains required. Slides and demo are outside A4.
