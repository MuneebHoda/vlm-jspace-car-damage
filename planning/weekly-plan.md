# Fall 2026 Weekly Plan

## Operating cadence

- Wednesday, 5 PM Central: freeze reportable results.
- Thursday morning: cross-review every result with a second contributor.
- Thursday, noon: submit the weekly report, ahead of the 1 PM cutoff.
- Friday, 1–2 PM: advisor meeting; decisions and action items stay in the
  original capstone email thread.

## Team

Contributors are Muneeb, Chenxin, and ShangMing. This plan tracks work and exit
criteria only; it does not assign tasks to individuals. Every reported result
must still receive a second review.

## Weekly execution plan

| Week | Dates | Work and exit deliverable | Advisor question | Weekly-report evidence | Gate for next week |
|---|---|---|---|---|---|
| 1 | Sep 1–4 | Create the private repository and documentation; submit the CarDD license form; summarize the J-space reference; freeze separate research and product-demo criteria. | Do the research claims, demo scope, and data-use rules match CCC's expectations? | Repository link, data-request status, research gates, demo journey, initial risks. | Clean clone passes; protocols are reviewable; data and GPU statuses are recorded. |
| 2 | Sep 7–11 | Validate Python 3.11, `uv`, CUDA, Qwen2.5-VL-7B, and the target GPU; define dataset/run manifests and the shared inference interface; complete a two-image smoke test when authorized data is available. | Is the GPU budget compatible with both lens fitting and a responsive live demo? | Environment versions, model revision, smoke output, peak memory, warm inference time. | Compatibility succeeds and versions can be locked; otherwise apply the measured fallback. |
| 3 | Sep 14–18 | Audit CarDD labels/splits; freeze both prompt protocols; validate concept tokenization; run the validation baseline; prove the baseline function can serve both CLI and demo. | Are the metrics and baseline output understandable to both technical and executive users? | Split counts, prompts, F1, parse rate, response schema, failure cases. | Data and output contracts are frozen without test use; no duplicate demo inference path exists. |
| 4 | Sep 21–25 | Reproduce Anthropic's J-lens workflow on a small text-only Qwen model and validate activation, Jacobian, and readout shapes. | Is the reproduction evidence strong enough to begin the expensive primary-model fit? | Exact command, model revision, runtime, readout example, limitations. | Small-model lens saves, reloads, and produces meaningful intermediate readouts. |
| 5 | Sep 28–Oct 2 | Benchmark one Qwen2.5-VL-7B fitting prompt; apply the 72-GPU-hour fallback rule; produce 25/50/100-prompt lens checkpoints where feasible. | Should the team retain 7B or activate the measured 3B interpretability fallback? | Runtime projection, memory profile, fit configuration, hashes, convergence preview. | Primary interpretability model is frozen and at least one usable lens loads successfully. |
| 6 | Oct 5–9 | Implement the thin multimodal adapter; capture image-token, final-user, and teacher-forced response activations; expose one inspection result schema. | Which positions best represent pre-verbal reasoning without label leakage? | Shape checks, token-position map, controlled heatmap, deterministic replay check. | Two authorized images complete multimodal capture and readout end to end. |
| 7 | Oct 12–16 | Run class-balanced discovery for all six concepts and build the first demo vertical slice: upload an image and display the shared baseline result. | Do the observed concepts and initial user journey explain the project clearly? | Readout ranks, Recall@10, emergence plots, baseline-demo recording, failures. | Every class has discovery results and the demo uses the research inference function. |
| 8 | Oct 19–23 | Evaluate controls and stability, freeze the validation layer band, and add the J-space layer visualization to the demo. | Are the controls scientifically sufficient and the visualization understandable without oversimplifying? | AUROC, confidence intervals, control comparisons, frozen layer band, usability notes. | Concept mapping and layer band are frozen; demo renders the same stored scores used in analysis. |
| 9 | Oct 26–30 | Implement and verify steering, suppression, swaps, and random controls; add validated intervention controls and side-by-side output to the demo. | Which interventions are both scientifically defensible and useful to demonstrate live? | Invariant checks, equations, validation examples, demo comparison recording. | Interventions are deterministic and the interface cannot select unsupported settings. |
| 10 | Nov 2–6 | Tune strengths on validation only, freeze the causal configuration, and complete the demo's error/loading/reset/export flows. | Does the chosen operating range balance target effect, non-target disruption, and live-demo clarity? | Validation curves, frozen protocol, error-state checklist, export example, latency. | No scientific choice remains open; complete demo journey succeeds on the target GPU. |
| 11 | Nov 9–13 | Execute and lock the held-out test matrix; connect only frozen research results and controls to the demo. | Are any reruns justified by infrastructure failure rather than unfavorable outcomes? | Run IDs, completeness, flip rates, probability shifts, demo provenance panel. | Results are immutable and the demo displays their exact model/lens/run provenance. |
| 12 | Nov 16–20 | Complete statistics and robustness analysis; freeze experiments; stabilize the product demo and run its scripted smoke test. | Which limitations must be prominent in both the report and demo disclaimer? | Final effects and intervals, null findings, demo smoke log, latency and failure-state results. | Claims trace to manifests; research and demo acceptance tests pass. |
| 13 | Nov 23–27 | Write the report, build figures, perform demo usability testing, document limitations, and storyboard the combined presentation; use the holiday as buffer unless CCC confirms the meeting. | Does the combined research-and-product story work for technical and executive audiences? | Report draft, claim-evidence table, usability findings, presentation outline and demo script. | A second review verifies every result and the full presentation path is rehearsable. |
| 14 | Nov 30–Dec 4 | Reproduce results from a clean checkout; finalize the CSO slides, demo fallback recording, and live rehearsal; tag the reviewed release. | What caveats and next steps should accompany the final conclusion and live product demonstration? | Reproduction log, final report, live-demo checklist, recording, slides, release tag. | Research, product-demo, and delivery criteria pass; repository remains private pending approvals. |

## Decision log template

Record decisions in the weekly report and original email thread using:

```text
Date:
Decision:
Evidence:
Affected task or milestone:
Impact on preregistration or schedule:
```

Changing a frozen research choice requires an explicit entry explaining why the
change is an infrastructure correction rather than a response to test results.
