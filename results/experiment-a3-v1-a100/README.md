# Experiment A3: implementation ready, execution awaiting fresh approval

The exact token-group comparison is implemented on a separate research branch
from merged PR #39. **No A3 GPU reservation, engineering gate, recruitment or
scientific evaluation has run. There are no A3 behavioral findings yet.**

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
booking. The [resource proposal](resource-proposal.json) requests one matching
four-A100 host for at most four hours, with only one 80GB A100 visible and one
queue. Expected active execution is roughly one to two hours; the conservative
bounded workload forecasts about 111 minutes at A2's measured rate with a 25%
buffer, plus engineering/provisioning/retrieval. New measured A3 admission must
pass, with a 2 GiB disk reserve and the actual lease deadline.

The A3 request explicitly requires fresh approval before creating another lease;
A2 authorization has not been reused. No public services, raw photos, generated
answers, activations or secrets are committed. Prior scientific artifacts,
slides, demo and local collaborator changes are preserved. The PR will remain
unmerged. After approved execution, replace this status with complete audited
results, figures, provenance and teardown records; choose the subsequent research
question from actual scope outcomes.
