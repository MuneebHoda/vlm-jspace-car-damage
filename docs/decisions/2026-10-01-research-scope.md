# October 1, 2026 — research scope and preliminary execution decision

## Authority and preserved history

The September 11 [issue roadmap #7](https://github.com/MuneebHoda/vlm-jspace-car-damage/issues/7)
records Muneeb's report that advisors wanted more J-Space emphasis and gave the
team implementation freedom. The detailed vehicle experiment designs are project
proposals; that report does not establish advisor approval of every design.
[Issue #5](https://github.com/MuneebHoda/vlm-jspace-car-damage/issues/5) requires
the repository plan to match that roadmap.

The user's October 1 instruction then specifies the real CarDD + pinned 7B
large-scale preliminary study, its split discipline, safeguards and October 2
delivery. It narrows what must run before that presentation without cancelling
the broader sparse-decomposition, task-use or supplied extension obligations.
This decision is based on those instructions and recorded artifacts, not a
claim of retrospective preregistration or newly agreed team commitments.

The September 1 plan remains traceable at immutable commit
`82043a12764553e5cd706161184759af45151b6c`:

- [Historical README](https://github.com/MuneebHoda/vlm-jspace-car-damage/blob/82043a12764553e5cd706161184759af45151b6c/README.md)
- [Historical milestones](https://github.com/MuneebHoda/vlm-jspace-car-damage/blob/82043a12764553e5cd706161184759af45151b6c/docs/milestones.md)
- [Historical weekly plan](https://github.com/MuneebHoda/vlm-jspace-car-damage/blob/82043a12764553e5cd706161184759af45151b6c/planning/weekly-plan.md)

The current execution documents are [milestones](../milestones.md) and
[capacity checkpoints](../../planning/weekly-plan.md). Historical scheduled
weeks are not completion records.

## What changed

Full eligible-vocabulary dictionary construction and sparse nonnegative
decomposition (#14) are core research, followed by controlled maps (#15),
selective semantic intervention (#16), region-matched visual grounding and
restoration (#17), and cross-task operations (#18). Reference reproduction (#4),
data access and the supporting baseline can proceed in parallel. CPU
infrastructure and toy math do not wait for a universal GPU gate.

The supplied deck's categories remain visible: VLM/pure-vision J-Space, image
perturbation, neuron attribution and steering. Neuron attribution (#19) and the
pure-vision output-space definition/prototype (#20) are bounded extensions, not
removed deliverables. Demo polish supports artifact inspection; it is separate
from scientific acceptance.

The latest request explicitly re-adopts pinned Qwen2.5-VL-7B revision
`cc594898137f460bfe9f0759e9844b3ce807cfb5`, eight architecture-derived source
blocks and the final pre-RMSNorm reference, and the OOM/72-GPU-hour fitting
fallback. The H100 smoke and fit benchmarks establish feasibility for this
study; 7B fitting completed at `dim_batch=8`. Another checkpoint requires its own
compatible baseline/lens/control evidence. The older 80 GB assumption is replaced
by the measured [resource record](../../results/h100-2026-10-02/resources.json).

The inherited four-of-six success rule and adjacent-layer requirement are
historical, not current confirmatory thresholds. The historical 60-second demo
target is not a guarantee. Future primary endpoints, sample-size precision,
random-seed aggregation, uncertainty/multiplicity, missingness and exposure
handling must be reviewed and frozen under #21 before final-test evaluation.

## Preliminary execution and evidence boundary

The October 2 request makes all 810 validation images the preliminary evaluation,
train the exploratory split and all 374 test images frozen. Six/30-image runs
remain engineering checks. A measured approximately 50-cell benchmark admits
larger workloads with a 25% saving/copying/packaging buffer. GPU freeze is
October 2, 2026, 9:00 AM Central; the preliminary package target is noon Central.
Those are user-requested presentation milestones, not a semester submission date.

The [committed preliminary results](../../results/h100-2026-10-02/README.md)
record the completed 810-image/two-prompt validation, 2,780-image eligible train
cohort, 4,860 grounding cells, nested 1/5/10/25/50/100-prompt text fits, full
ordinary/Jacobian comparisons and 200-image numerical perturbation study. The
private/offline viewers, figures, six-slide briefing, script and recordings are
complete. Second-contributor human review remains pending.

These measurements are preliminary. Label-free records are prefill captures;
they are not generated category-name-free descriptions. Text-fitted vocabulary
readouts are not validated sparse J-Space decompositions or phrase likelihoods.
Whole-image blank/shuffled controls are not region occlusion/restoration.
Fixed-coordinate sensitivity is not validated semantic steering. Correct/omitted
readout patterns do not establish a causal failure mechanism. The
[completed/incomplete list](../../results/h100-2026-10-02/completed-vs-incomplete.md)
preserves those boundaries and the recorded failed/infrastructure runs.

Legacy [PR #33](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/33)
contains separate code prototypes for optional 3B engineering, dictionary/sparse
pursuit, restoration/replay and gradient steering utilities. Their implementation
does not provide measured full-vocabulary 7B decomposition or semantic steering
evidence and does not complete the held-out research gates. Any such evidence
must come from compatible executed artifacts, not from merging code.

## Responsibilities and outstanding decisions

Owners/reviewers and available hours require team agreement. Proposed lanes are
data/evaluation, model/lens and J-Space/intervention analysis. Preserve the
recorded weekly report/advisor cadence and original email thread. No messages,
submissions, new spending or publication are authorized by this document.

The supplied `CCC-jspace-capstone-final.pptx` is available locally. Its role as
the required final template and the submission audience/format/deadline/destination
remain unconfirmed. A human must review the results and competing-plan consistency;
an independent clean-checkout reproduction and the #21 exposure/protocol sign-off
remain pending. Accordingly, this documentation correction does not by itself
fully close #5, #7 or the semester research issues.
