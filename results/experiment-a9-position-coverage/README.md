# A9 — Position-aware J-Space coverage

**A9 did not meet its coverage goal.** Changing the positions used to fit J-Space left most of the clean-to-masked activation change unreconstructed. The strongest new variant retained 7.73% of that energy, compared with 49.53% for the frozen SVD25 reference.

The fixed scientific workload completed on Chameleon on November 7, 2026: 24 pilot photos, all 200 geometry photos and all 60 behavioral photos, with both frozen prompts. The 60-photo behavioral cohort is a subset of the 200 geometry photos; the pilot is separate. Independent artifact replay passed. A9 ran using remote model and dataset copies. Its raw results, tensors, coefficients and generations remain on Chameleon; no A9 archive, model weight or dataset was downloaded to the Mac. Only the six approved small reports/figures were retrieved. Human scientific cross-review remains pending.

## Primary result

Pooled→pooled minus image→prediction photo-mean relative error: **-0.009156**, with 95% paired photo-bootstrap interval **[-0.009768, -0.008586]**. Positive values favor image→prediction. Prompts are averaged within photographs; the frozen bootstrap uses 2,000 resamples and seed 17.

**Predeclared substantial coverage progress: False.** The criterion requires every geometry photo, a primary interval entirely above zero and image→prediction mean retained activation-change energy of at least 20%. Retained energy is a numerical activation-change measure, not recognition accuracy.

| Method | Mean relative error ↓ | Mean retained energy |
|---|---:|---:|
| svd | 0.708687 | 49.53% |
| ordinary | 0.982971 | 3.37% |
| original_jspace | 0.961385 | 7.57% |
| pooled_pooled | 0.960845 | 7.67% |
| image_pooled | 0.960545 | 7.73% |
| pooled_prediction | 0.980199 | 3.92% |
| image_prediction | 0.970001 | 5.91% |

The predeclared coverage goal was not met. Interpret the primary paired interval together with the 20% energy requirement. No fresh position variant reached 20% mean retained energy in this run; the largest was image→pooled at approximately 7.73%, while the frozen SVD reference retained approximately 49.53%. Image→prediction had higher reconstruction error than balanced pooled→pooled. These are exploratory results under the fixed three-photo fit and K25, not a universal rejection of J-Space.

All four position variants were freshly fitted using the same three original fitting photographs and both prompts (six equally weighted contexts). The original J-Space dictionary is a separate frozen control. The primary comparison isolates position rules between the balanced fresh fits; it is not a direct replication of the older four-context dictionary. SVD25 is the original lamp-fitted transfer reference. No fitting photo, SVD basis or K sweep was added.

The descriptive source contrasts favor restricting the source to image positions: relative error decreases by 0.000300 with a pooled target and 0.010198 with a prediction target. Restricting the target to the prediction position increases error for either source rule. These effects did not close the gap to SVD25; their paired intervals and class distributions are in [aggregate.json](aggregate.json).

## Generated behavior

| Condition | Restored / eligible prompt pairs | Eligible-photo mean | 95% photo-bootstrap interval |
|---|---:|---:|---|
| clean | 9 / 9 | 100.00% | [100.00%, 100.00%] |
| masked | 0 / 9 | 0.00% | [0.00%, 0.00%] |
| sham | 0 / 9 | 0.00% | [0.00%, 0.00%] |
| native | 7 / 9 | 75.00% | [37.50%, 100.00%] |
| svd_k25 | 6 / 9 | 68.75% | [37.50%, 93.75%] |
| ordinary_k25 | 0 / 9 | 0.00% | [0.00%, 0.00%] |
| random_k25 | 0 / 9 | 0.00% | [0.00%, 0.00%] |
| original_jspace_k25 | 6 / 9 | 68.75% | [37.50%, 93.75%] |
| pooled_pooled_k25 | 5 / 9 | 50.00% | [12.50%, 87.50%] |
| image_pooled_k25 | 2 / 9 | 25.00% | [0.00%, 62.50%] |
| pooled_prediction_k25 | 0 / 9 | 0.00% | [0.00%, 0.00%] |
| image_prediction_k25 | 5 / 9 | 50.00% | [12.50%, 87.50%] |

Eligible photographs by class: **{'dent': 0, 'lamp broken': 2, 'scratch': 6}**. Eligibility requires clean recognition and masked omission. Prompt-pair counts are repeated measurements; photo means and intervals use photographs. Zero eligible cases mean restoration is not estimable. Read aggregate.json for class-specific reporting, invalid/unavailable outputs, other-label loss and unannotated-label reports.

Behavior inventory: **1320 physical assessments**, **1440 logical records**, with explicit sham aliases. Compact behavioral edits match the actual SVD25 BF16 edit norm; geometry is measured before this scaling.

The clean and masked conditions define eligibility; their conditional counts are reference values. The behavioral comparison has only nine eligible prompt pairs from eight photos. Matching counts on this small cohort do not establish equivalence between methods, and low activation-change energy does not by itself determine whether an answer changes.

All intervals are descriptive bootstraps of reused development photos. Degenerate intervals such as [0%, 0%] do not imply certainty about a wider population.

Across all 60 behavioral photos, both prompts, every condition completed with zero invalid or missing outputs. The following values are already-computed photo means over that full cohort. Lost labels are annotated non-target labels reported by the clean condition and omitted after intervention. Unannotated reports are non-target labels absent from annotations; they are not automatically false detections.

| Condition | Correct non-target labels lost | Unannotated non-target labels reported |
|---|---:|---:|
| clean | 0.0000 | 0.2500 |
| masked / sham | 0.1917 | 0.1917 |
| native | 0.0250 | 0.2500 |
| svd_k25 | 0.0417 | 0.3000 |
| ordinary_k25 | 0.1583 | 0.2167 |
| random_k25 | 0.2083 | 0.2167 |
| original_jspace_k25 | 0.0917 | 0.2750 |
| pooled_pooled_k25 | 0.1250 | 0.2417 |
| image_pooled_k25 | 0.1083 | 0.2500 |
| pooled_prediction_k25 | 0.1750 | 0.1833 |
| image_prediction_k25 | 0.0750 | 0.3250 |

These are label counts per answer, averaged within photos, rather than recovery percentages. Read the aggregate report for photo-bootstrap intervals.

## Independent remote audit

The audit checked 568 prompt pairs, 3,976 component payloads, 1,560 actual edits, 25,693 protected hook calls and 30 predefined exhaustive greedy sequences. It also verified all eligible vocabulary atoms, four complete dictionaries, 24 context matrices and 1,344 row chunks. This replays saved inputs, activations, coefficients, edits and answer accounting; it does not claim a fresh CPU model forward or Jacobian computation.

## Preservation, recovery and cleanup

The original GPU published a private raw archive. The Chameleon CPU worker downloaded and verified it, ran the independent audit, and published a second complete private archive with audit outputs. The operator independently checked private archive metadata, file hashes and final resource cleanup. Raw archives were never retrieved by the Mac. Archive hashes and the frozen producer are recorded in provenance.json.

| Private Chameleon archive | Image ID | Bytes |
|---|---|---:|
| Original GPU results | `d2a24bf4-ff55-43d0-b2a0-8578b8989417` | 30,100,565,065 |
| Complete results with CPU audit | `af9d87dd-c745-424a-91ea-5beb93ca2942` | 30,100,814,250 |

The six approved reports and figures total 478,700 bytes. Source code and small control metadata were transferred separately.

During preservation, a provider lease extension returned an error and the original lease entered ERROR while the GPU remained ACTIVE. The old controller scheduled an unused future recovery reservation. The operator stopped replacement scheduling and canceled that reservation before its start; no second GPU was launched. A preservation-only service continued on the original resources using the unchanged scientific producer and original auditor. The complete cancellation/recovery records remain private on Chameleon.

Controller fix 8a400bc prevents replacement reservations while an earlier GPU still exists and avoids extension attempts on terminal leases. All 21 controller tests passed remotely; four new regression cases first reproduced failures against the original controller. Formatting and lint passed on Chameleon. This operator repair changes no scientific result, tolerance, cohort, fitting rule or selection criterion.

Fresh provider reads confirmed that owned servers, working volumes, security groups and active leases were released, unrelated resources remained, and temporary delivery images/access were removed. Final credential revocation was checked with a fresh authentication attempt. Both private result archives remain.

Final independent cleanup verification: November 7, 2026, 22:42:16 UTC. The private operator record also confirms removal of revoked credential secrets from local control files.

Resource figures in execution.json are recorded reservation durations and rates, not independently reconciled charges. The report distinguishes two created reservations from the single actual H100 compute attempt; the unused future reservation was canceled before start. Actual billing is unverified.

## Scope and interpretation

A9 is exploratory reuse of A8 development photographs, with unresolved prior criteria exposure. Fitting photographs remain separate from the assessment cohorts. The 374-photo final test was untouched. The dedicated focal classes are lamp, dent and scratch; tracking other labels does not create additional dedicated cohorts.

These are clean-reference, annotation-localized restoration experiments. Reconstruction or reporting improvements do not establish reusable steering, independently semantic token directions or a general reasoning workspace. Review all methods, uncertainty, conditioning, class denominators and collateral behavior together.

[Frozen protocol](../../docs/experiment-a9-v1.md) · [Aggregate](aggregate.json) · [Execution](execution.json) · [Provenance](provenance.json)

The figure shows descriptive point estimates. Use the tables and aggregate report for uncertainty and the eight-photo behavioral denominator.

![Audited A9 comparison](study.png)
