# Experiment A3: reserved window missed; no GPU results

The approved October 17, 2026, **2:02–6:02 a.m. Central** window passed while
the local controller was suspended. The Mac power log records low-power sleep
at **8:35:53 p.m. October 16** and wake on AC at **12:34:55 p.m. October 17**.
The controller then stopped with `approved lease window expired before launch`.
**No A3 GPU instance was launched, and no engineering gate, scientific recruitment
or patched evaluation ran. There are no A3 behavioral findings.**

The expired automatic queue is disabled. Chameleon login must be renewed to
verify the old lease and current capacity. Fresh approval has been requested for
a replacement four-hour host reservation, with one visible A100 and one queue;
**no replacement has been booked**. The user’s A3 instructions require fresh
approval for each new reservation. See the [current failure/status record](execution-status-2026-10-17.json).
The [October 16 record](execution-status-2026-10-16.json) preserves the original
booking and queue setup; it is historical, not the live execution status.

The source/config/exposure plan remains frozen at
`0e2edbcad70120d906fb82db1173fb816dbfe033`, with 319 CPU tests and CI passed.
Private staged inputs and exact scripts are retained. CPU machinery validation
and synthetic reports are not GPU numerical or behavioral results.

The [prospective protocol](../../docs/experiment-a3-v1-a100.md) and
[frozen config](../../configs/experiment-a3-v1-a100.json) compare masked baseline,
image-only, non-image-only and privileged full-prefix copying at block 0. They
retain the pinned 7B model/processor revision, native BF16, two prompts, decoding,
gray polygon masks, canonical scoring and batch size one.

Image positions and their non-image complement come from verified Qwen sequence
maps, with disjoint question, assistant-prefix and remaining-template base groups.
Generated and teacher-forced response positions remain unmodified. Native copy
traces now distinguish selected positions from positions actually copied and
positions whose values actually change. Independent observers verify all three.

The only conditional exploratory comparisons are question-only, assistant-only
and image-plus-assistant. The initial config fixes all three before execution.
They run only if a primary non-image patch recovers lamp or a matched pair
recovers with full prefix but fails with image-only copying. No additional
combinations or layer search are authorized by this protocol.

The complete A2 archive and 53 native-state file hashes were reverified. The
private exposure union excludes **166 distinct photographs**, including all
94 A2 screened photos, their nonqualifiers, historical development and both
studies' engineering photos. A3 excludes a new engineering photograph too.
Recruitment is bounded to 200 further training photos, targets 24 qualifying
photos, records both prompts per screened photo, retains smaller cohorts and all
exclusions, and freezes exact eligible pairs/group maps before any scientific
patch. The test set stays untouched.

The reporter separates lamp recovery and clean/annotation exact-set agreement
from non-lamp clean-reference retention, annotation omissions/unannotated reports,
new labels relative to masked generation, parse validity, both answer-score
families, initial logits, actual edit norms and copied/changed-token counts.
Invalid JSON is unsuccessful recovery but unknown collateral labels; incomplete
conditions retain denominators and null summary endpoints. Prompts are averaged
within original photos before means/medians. The scope diagram uses exact
representative engineering positions and never claims a pixel/lamp-region map.

Local CPU validation is recorded in [the validation record](cpu-validation-2026-10-16.json).
Synthetic tests validate machinery and reporting, not trained-model behavior or
CUDA parity. The real two-prompt engineering gate will require **58 cells and
40 identity comparisons**, with unchanged tolerances and two final-block sanity
checks, before scientific execution.

The [capacity audit](capacity-audit-2026-10-16.json) is read-only and is not a
booking. The [pre-approval resource proposal](resource-proposal.json) requested one matching
four-A100 host for at most four hours, with only one 80GB A100 visible and one
queue. Expected active execution is roughly one to two hours; the conservative
bounded workload forecasts about 111 minutes at A2's measured rate with a 25%
buffer, plus engineering/provisioning/retrieval. New measured A3 admission must
pass, with a 2 GiB disk reserve and the actual lease deadline.

Fresh approval was received for the expired October 17 lease. It does not
authorize a replacement lease. Historical capacity/proposal records retain their
original timestamps/status. No public services, raw photos, generated
answers, activations or secrets are committed. Prior scientific artifacts,
slides, demo and local collaborator changes are preserved. The PR will remain
unmerged. After execution, replace this status with complete audited
results, figures, provenance and teardown records; choose the subsequent research
question from actual scope outcomes.
