# Fall 2026 capacity checkpoints

Current plan: October 1, 2026. Follow the
[research milestones](../docs/milestones.md) and
[J-Space-first roadmap (#7)](https://github.com/MuneebHoda/vlm-jspace-car-damage/issues/7).
The [scope decision](../docs/decisions/2026-10-01-research-scope.md) preserves the
historical calendar and explains the current preliminary-study settings.
Old scheduled dates are planning history, not proof that work was completed then.

## Recorded operating cadence

- Wednesday, 5 PM Central: freeze reportable results.
- Thursday morning: cross-review every result with a second contributor.
- Thursday, noon: submit the weekly report, ahead of the recorded 1 PM cutoff.
- Friday, 1–2 PM: advisor meeting; decisions and action items stay in the
  original capstone email thread.

This revision preserves that cadence and known course/sponsor obligations. The
user separately requested an October 2, 9:00 AM Central GPU freeze and noon
preliminary package. Those dates do not establish a final semester submission
deadline. Confirm external submission audience, template, format, deadline and
destination before final delivery; do not infer them from the supplied deck's name.

## Team and available capacity

Contributors remain Muneeb, Chenxin and ShangMing. Owners and reviewers are
unassigned until the team agrees; no hours or new commitments are assumed.
Human second-contributor review remains pending for the preliminary results.

Proposed parallel lanes are data/evaluation, model/lens implementation, and
J-Space/intervention analysis. CPU scaffolding, synthetic math and protocol
drafting can run while data/compute access or real-model work proceeds. Admit
GPU jobs sequentially using measured runtime/storage and a 25% saving/copying/
packaging buffer. Never run two heavy GPU workloads concurrently. Record the
available allocation and team capacity before attaching dates to the next gate.

## Next checkpoints

| Checkpoint | Work and issues | Required weekly evidence | Exit condition / current status |
| --- | --- | --- | --- |
| Preserve and review the preliminary study | #1/#3/#11–#13/#15/#21/#22 | Immutable run IDs, cohort/concept/fit hashes, complete metrics/controls, source checks, claim limitations and reviewer discrepancies | October 2 preliminary workload/package completed; second-contributor review and remaining issue criteria pending. All 374 test images stay frozen. |
| Complete foundational method contracts | #4/#12/#13 | Reference estimator audit, complete token/prompt/continuation contracts, independent fit diagnostics and modality-transfer decision | Close only the evidenced issue slices; CPU/toy work can proceed in parallel with the next checkpoint. |
| Build real sparse J-Space | #14, then #15/#16 | Full eligible-vocabulary dictionary; toy/oracle/chunking checks; real k/support/reconstruction/residual/runtime/memory results | Sparse decomposition is core. Readout ranking and the existing fixed-coordinate sensitivity study do not pass this gate. |
| Validate semantic intervention, grounding and task use | #16/#17/#18 | Geometry-correct semantic controls, multiple random/wrong-class/residual controls, matched-region perturbations/restoration and counterbalanced operation results | Freeze development-selected candidates and retain failed/null outcomes. No semantic steering or cross-task success is currently claimed. |
| Complete bounded supplied extensions | #19/#20 | Reviewed MLP/component definition and controlled attribution pilot; pure-vision output-space decision and bounded prototype or explicit agreed feasibility limitation | Preserve neuron attribution and pure-vision obligations without a whole-model atlas or model zoo. Dates depend on agreed capacity. |
| Freeze and evaluate once | #21 | Dated exposure log, second-reviewed primary contrast/sample budget/multiplicity/failure policy, signed protocol/config hashes | Only after methodology lock, perform the one final held-out evaluation. Current validation selection remains exploratory. |
| Reproduce and deliver the semester report | #5/#22 | Claim-to-evidence report, clean-checkout reproduction/discrepancy log, agreed scope/template, reviewed slides/recording | Preliminary presentation materials exist; semester acceptance, final submission arrangements and human sign-off remain pending. |

The next weekly report should state which artifacts changed, their actual dates,
remaining acceptance gaps and measured capacity. It should not mark an entire
issue complete because a supporting slice or demo is ready. Mixed and null
findings are reportable when their methods and limitations are reviewed.

The completed preliminary study is documented in
[the committed results](../web_application/experiment_results/h100-2026-10-02/README.md) and
[completed versus incomplete work](https://github.com/MuneebHoda/vlm-jspace-car-damage/blob/3c7778e/results/h100-2026-10-02/completed-vs-incomplete.md).
The supplied CCC deck is available locally; its role as a required submission
template is still unconfirmed.

## Decision and exposure record

Record substantive decisions in the repository and carry their links into the
weekly report and original capstone email thread:

```text
Date:
Decision and authority:
Evidence and immutable artifact IDs:
Affected issues / gate:
Available capacity and schedule impact:
Split / label / model-outcome exposure:
Owner / reviewer agreement, if established:
```

Separate infrastructure corrections from outcome-dependent exploratory changes.
Preserve earlier settings and failures; record changed hypotheses, token aliases,
layers, strengths or endpoints as new analyses. Freeze confirmatory choices
before test outcomes, and do not claim human review from automated checks.
