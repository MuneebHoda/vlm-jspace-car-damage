# Fall 2026 Weekly Plan

## Operating cadence

- Wednesday, 5 PM Central: freeze reportable results.
- Thursday morning: cross-review every result with a second contributor.
- Thursday, noon: submit the weekly report, ahead of the 1 PM cutoff.
- Friday, 1–2 PM: advisor meeting; decisions and action items stay in the
  original capstone email thread.

## Default ownership

- **Muneebul:** integration, reproducibility, project management, reporting.
- **Chenxin:** dataset, behavioral evaluation, statistics, validation.
- **ShangMing:** J-lens, activation analysis, causal interventions.

The named owner drives the week's exit artifact; all contributors participate
and one non-owner reviews it.

## Weekly execution plan

| Week | Dates | Lead | Work and exit deliverable | Advisor question | Weekly-report evidence | Gate for next week |
|---|---|---|---|---|---|---|
| 1 | Sep 1–4 | Muneebul | Create the private repository and documentation; submit the CarDD license form; summarize the J-space paper and reference implementation. | Does the preregistered scope match CCC's intended research claim and data-use expectations? | Repository link, ownership table, data-request status, initial risks. | Repo verifies from a clean clone; protocol is ready for review; data and GPU access have owners. |
| 2 | Sep 7–11 | Muneebul | Validate Python 3.11, `uv`, CUDA, Qwen2.5-VL-7B, and the target GPU; define the dataset/run manifests; complete a two-image smoke test when licensed data is available. | Is the available GPU-hour budget compatible with the proposed J-lens fit? | Environment versions, model revision, smoke-test output, peak GPU memory. | Compatibility succeeds and exact versions can be locked; otherwise record the smallest necessary fallback. |
| 3 | Sep 14–18 | Chenxin | Audit CarDD labels and splits; freeze label-free and closed-set prompts; validate concept tokenization; run the validation baseline. | Are image-level multilabel classification and the selected metrics sufficient for the business-facing story? | Split counts, class balance, prompt examples, macro/micro F1, parse rate, failure cases. | Split hashes, prompts, metrics, and exclusions are frozen without test-set use. |
| 4 | Sep 21–25 | ShangMing | Reproduce Anthropic's J-lens workflow on a small text-only Qwen model and validate activation, Jacobian, and readout shapes. | Is the reproduction evidence strong enough to begin the expensive primary-model fit? | Exact command, model revision, runtime, readout example, reproduction limitations. | Small-model lens saves, reloads, and produces meaningful intermediate readouts. |
| 5 | Sep 28–Oct 2 | ShangMing | Benchmark one Qwen2.5-VL-7B fitting prompt; apply the 72-GPU-hour fallback rule; produce 25/50/100-prompt lens checkpoints where feasible. | Should the team retain 7B or activate the measured 3B interpretability fallback? | Runtime projection, memory profile, fit configuration, checkpoint hashes, convergence preview. | Primary interpretability model is frozen and at least one usable lens checkpoint loads successfully. |
| 6 | Oct 5–9 | Muneebul | Implement the thin multimodal adapter; capture image-token, final-user, and teacher-forced response activations; apply the fitted lens. | Which token positions best represent pre-verbal reasoning without label leakage? | Shape checks, token-position map, one controlled heatmap, deterministic replay check. | Two authorized images complete multimodal capture and readout end to end. |
| 7 | Oct 12–16 | ShangMing | Run class-balanced train-split discovery and produce the first layer-by-position readouts for all six concepts. | Do the observed layers and compound-concept mappings match the advisors' interpretation of a workspace? | Per-class readout ranks, Recall@10, emergence plots, representative successes and failures. | Every class has discovery results under identical label-free settings. |
| 8 | Oct 19–23 | Chenxin | Evaluate blank, shuffled, paraphrase, and random-label controls; measure direction convergence and within/between-class stability; select the validation layer band. | Are the controls sufficient to separate visual evidence from prompt and language priors? | AUROC, stability statistics, confidence intervals, control comparisons, frozen layer band. | Concept mapping, layer band, and causal eligibility rules are frozen before test evaluation. |
| 9 | Oct 26–30 | ShangMing | Implement steering, suppression, compatible swaps, and norm-matched random controls; verify synthetic-tensor invariants. | Which interventions are scientifically interpretable enough to include in the final protocol? | Unit-check output, intervention equations, qualitative validation examples, known failure modes. | All intervention modes preserve shapes, obey norm rules, and produce deterministic outputs. |
| 10 | Nov 2–6 | ShangMing | Sweep intervention strength on validation only; choose strengths and sample caps; freeze the final causal configuration. | Does the selected strength balance target effect and non-target disruption? | Validation curves, target and non-target effects, parse rate, signed frozen protocol. | No layer, strength, prompt, or eligibility choice remains open before the test run. |
| 11 | Nov 9–13 | Chenxin | Execute the held-out test intervention matrix once and lock raw outputs and manifests. | Are any reruns justified by infrastructure failure rather than unfavorable outcomes? | Run IDs, completeness checks, target flip rate, probability shifts, initial confidence intervals. | Test results are complete, immutable, and classified under the preregistered thresholds. |
| 12 | Nov 16–20 | Chenxin | Complete paired-bootstrap statistics, robustness checks, and failure-case review; freeze experiments. | Which limitations most constrain the strength or generality of the causal claim? | Final tables, effect sizes, confidence intervals, robustness summary, null findings. | All figures and claims trace to frozen manifests; no additional core experiments are needed. |
| 13 | Nov 23–27 | Muneebul | Write the paper-style report, build final figures, document limitations, and storyboard the presentation; use the holiday week as buffer unless CCC confirms the meeting. | Is the presentation narrative accurate for both technical and executive audiences? | Report draft, figure index, claim-to-evidence table, presentation outline. | Second contributor verifies every result and advisors receive a reviewable draft. |
| 14 | Nov 30–Dec 4 | Muneebul | Reproduce results from a clean checkout; finalize the CSO slides and lightweight visualization; rehearse; tag the reviewed release. | What final caveats and next steps should accompany the public-facing conclusion? | Reproduction log, final report, slide deck, rehearsal feedback, release tag. | All acceptance criteria pass; repository stays private until publication approvals are recorded. |

## Decision log template

Record decisions in the weekly report and original email thread using:

```text
Date:
Decision:
Evidence:
Owner:
Impact on preregistration or schedule:
```

Changing a frozen research choice requires an explicit entry explaining why the
change is an infrastructure correction rather than a response to test results.
