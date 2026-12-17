# Experiment A3: which clean token groups restore lamp reporting?

**Completed, independently audited and backed up. Compute has been released.** Exploratory training-only study; human cross-review remains pending.

At block 0, image-only copying recovered **29/34** eligible reports, non-image-only copying recovered **0/34**, and privileged full-prefix copying recovered **33/34**, on **24 fresh photographs**. The photograph stayed masked in every patched condition. These are generated answers; numerical answer scores are reported separately.

## Generated behavior and the rest of the answer

| Patch scope | Lamp recovery | Clean-answer agreement | Other-label errors vs CarDD annotations |
|---|---|---|---|
| masked | 0/34 pairs; 0/24 photos; image mean/median 0.0% / 0.0% | 0/34 pairs; image mean/median 0.0% / 0.0% | 1.438 / 1.750 mean/median count; 34 valid pairs |
| image | 29/34 pairs; 22/24 photos; image mean/median 85.4% / 100.0% | 28/34 pairs; image mean/median 83.3% / 100.0% | 1.667 / 1.750 mean/median count; 34 valid pairs |
| non_image | 0/34 pairs; 0/24 photos; image mean/median 0.0% / 0.0% | 0/34 pairs; image mean/median 0.0% / 0.0% | 1.417 / 1.250 mean/median count; 34 valid pairs |
| prefix | 33/34 pairs; 24/24 photos; image mean/median 97.9% / 100.0% | 32/34 pairs; image mean/median 95.8% / 100.0% | 1.667 / 1.750 mean/median count; 34 valid pairs |

![Generated recovery alongside collateral annotation disagreements](token-scope-behavior.png)

A photo counts as recovered when at least one eligible prompt recovered. Only qualifying image–prompt pairs enter denominators; both prompts were recorded during screening but are not automatically both eligible. Means/medians average eligible prompts within each original photograph first. Clean agreement compares parsed label sets with clean generation, not JSON bytes. Annotation disagreements count non-lamp annotated labels omitted plus unannotated labels reported; unannotated is not proof that damage is visually absent.

Across all tested patch conditions there were **0 invalid JSON outputs**, **0 failed scientific cells** and **0 incomplete scientific cells**. Invalid JSON is unsuccessful recovery/exact agreement and unknown collateral labels; collateral valid-pair and valid-photo denominators are separate in the aggregate. All unfavorable outcomes remain included.

## Conditional exploratory stage

The frozen trigger was **met**: non-image recovered in 0 pairs, and full prefix recovered without image-only recovery in 4 matched pairs. The three possible secondary choices were fixed before execution. They use this same cohort and are not independent confirmation.

| Exploratory scope | Lamp recovery / eligible | Photos with recovery | Clean-answer exact / eligible | Non-lamp annotation disagreements, mean / median |
|---|---|---|---|---|
| user_text | 0/34; image mean/median 0.0% / 0.0% | 0/24 | 0/34 | 1.208 / 1.000 |
| assistant_prefix | 0/34; image mean/median 0.0% / 0.0% | 0/24 | 0/34 | 1.333 / 1.250 |
| image_assistant_prefix | 32/34; image mean/median 91.7% / 100.0% | 22/24 | 31/34 | 1.688 / 1.750 |

## Cohort, exact grouping and intervention

Recruitment screened **73 fresh training photographs** under both prompts (**146 screened pairs**) and retained **34 eligible pairs from 24 photographs**. Pair exclusions: `{"clean_did_not_report_lamp": 112}`. The 166-photo A1/A2 exposure union and new engineering photo were excluded before recruitment. Screening was deterministically bounded at 200 photos, targeting 24 qualifiers. No recruitment extension or additional condition search followed patch outcomes. The exact cohort, original-photo hashes and group maps were frozen before scientific patches. The 374-image test split was not accessed.

The pinned Qwen2.5-VL-7B model/processor, native BF16, two closed-set prompts, greedy 96-token decoding, gray-128 lamp-polygon-union mask, candidate batch size one and canonical scoring order match A2. Clean states are from the original input prefill only, copied at the selected original-prefix positions after decoder block 0 on every cache-free forward. Generated and teacher-forced response positions are never directly copied.

Image tokens are all verified processor modality image positions, not a lamp pixel region. Non-image is their exact complement and includes the user-question span, assistant-generation template extension and the remaining template/system/structural positions, including image boundary markers. These base groups are disjoint and cover the original prefix. Full prefix is a labeled privileged positive reference; masked baseline is untreated.

![Exact representative copied-token masks](token-scope-map.png)

The diagram uses the exact excluded engineering prefix for each prompt; photo-dependent prefix lengths/counts are summarized separately below. All clean-state conditions are privileged diagnostics, not autonomous robustness or isolated J-Space feature edits.

## Answer scores are separate outcomes

Entries are image-averaged **mean / median gains in nats relative to masked baseline**. The paired margin is full candidate minus that same candidate without lamp. Sequence scores are not calibrated class probabilities.

| Scope / stage | Annotation LL | Annotation margin | Clean-report LL | Clean-report margin |
|---|---:|---:|---:|---:|
| masked / P | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| image / P | 2.686 / 2.139 | 4.234 / 3.871 | 4.592 / 4.627 | 4.186 / 3.148 |
| non_image / P | 0.054 / 0.047 | 0.021 / 0.022 | 0.024 / 0.050 | 0.007 / -0.000 |
| prefix / P | 2.734 / 1.957 | 4.263 / 3.866 | 4.592 / 4.736 | 4.213 / 3.179 |
| user_text / S | 0.041 / 0.057 | 0.025 / 0.014 | -0.011 / -0.010 | -0.021 / -0.003 |
| assistant_prefix / S | 0.016 / 0.027 | 0.009 / 0.000 | -0.025 / -0.052 | -0.020 / -0.016 |
| image_assistant_prefix / S | 2.678 / 1.938 | 4.252 / 3.807 | 4.566 / 4.663 | 4.198 / 3.116 |

![Numerical complete-answer scores, separate from generated recovery](token-scope-scores.png)

| Scope / stage | Copied positions, mean / median | Actually changed positions, mean / median | Prefill L2 edit norm, mean / median | Clean-next-logit matches / eligible |
|---|---:|---:|---:|---:|
| masked / P | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0/34 |
| image / P | 873.000 / 864.000 | 873.000 / 864.000 | 1102.860 / 1094.879 | 0/34 |
| non_image / P | 89.208 / 89.500 | 74.208 / 74.500 | 4.450 / 4.032 | 0/34 |
| prefix / P | 962.208 / 953.500 | 947.208 / 938.500 | 1102.870 / 1094.884 | 34/34 |
| user_text / S | 68.208 / 68.500 | 68.208 / 68.500 | 4.155 / 3.758 | 0/34 |
| assistant_prefix / S | 3.000 / 3.000 | 3.000 / 3.000 | 0.916 / 0.874 | 0/34 |
| image_assistant_prefix / S | 876.000 / 867.000 | 876.000 / 867.000 | 1102.861 / 1094.879 | 0/34 |

Copied positions and positions whose BF16 values actually change differ. Norm/count comparisons are descriptive: groups have different edit sizes and no norm-matched controls were added. Per-forward norms/counts are retained privately. The aggregate separately records exact agreement with annotated sets, clean-reference true non-lamp labels retained/lost, annotated labels reported/missing, absolute unannotated labels and the subset introduced relative to masked generation. A preexisting masked unannotated label is not called newly introduced.

## Numerical audit, provenance and resources

The real two-prompt engineering gate completed **58 cells and 40 identity comparisons**, plus two final-block clean-next-logit sanity checks. No-op, zero-edit and masked-to-masked controls retained identical tokens and passed unchanged `1e-5` LL/logit tolerances. Native copies and every unselected/generated coordinate had exactly zero replacement error. The independent audit verified **272 scientific cells**, **204 patches**, **36 native-state files**, **24 original-photo hashes**, and **46 frozen source modules**, with identical A2 checkpoint hashes. It reconstructed eligibility, exclusions, ordering, trigger decisions, label metrics and image-weighted aggregates; recomputed prefill changed-token counts and norms from saved native states; and checked **5181 scientific hook-call records** and **45476 response-coordinate comparisons across generation and teacher forcing**. Masked input hashes and fixed scope indices matched throughout.

The immutable GPU producer is `0e2edbcad70120d906fb82db1173fb816dbfe033`. It passed [Linux CPU CI](https://github.com/MuneebHoda/vlm-jspace-car-damage/actions/runs/38953967231): **319 tests**, formatting/lint, strict mypy, file policy and offline CLI smoke. CPU machinery checks are separate from GPU parity. Native BF16, model/processor revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, source/config/lock hashes and archive digest are in [run provenance](run-provenance.json).

Runner wall time charged against the four-hour cap: **37.58 minutes**. Scientific peak VRAM: **15.66 GiB**. Resource admissions used a 25% buffer and at least 2 GiB durable disk reserve. Fresh user approval covered one four-A10080GB host, with one visible GPU and one queue. Only owned compute was released, after the **451,358,309-byte** full archive was verified. The final independent CPU audit passed after compute release, following correction of its norm-reference summation precision. Raw backups were already complete. Teardown at **2026-10-17T18:44:01.971509+00:00** confirms zero study instances/leases remain. SSH service/socket inactivity was checked; no floating IP was allocated. Raw outputs, photos and activations remain in private cloud/local backups.

The independent norm check uses double-precision CPU accumulation on the saved native BF16 states. An initial CPU float32 reduction lost summation precision; the stopped audit is retained privately. Across all 204 patches the double-precision reference agreed with the original GPU float32 norms to maximum relative difference 9.69e-08, at the original 1e-5 diagnostic tolerance. Original GPU values, native-copy/unselected zero-error requirements and LL/logit parity tolerances were retained. The native activation dtype remains BF16; only the independent CPU norm reduction uses float64. Details are in run provenance.

A3 had two separately approved four-hour host reservations. The first, October 17, 2:02–6:02 a.m. Central, expired unlaunched while the Mac was in low-power sleep; Chameleon verified it terminated with zero study instances. The replacement, 12:49–4:49 p.m. Central, is the executed run reported here and was released after verified backups. Each reserved a four-GPU host: the two full slots could reserve up to eight host-hours / 32 physical GPU capacity-hours in total, with the replacement released early when possible. The runner time above covers the executed single-visible-GPU run; the first slot had no GPU execution. Both windows are retained in run provenance.

## Interpretation and next scientific question

For `image`, clean-set agreement averaged 83.3%, versus 95.8% for full prefix. Non-lamp annotation disagreements averaged 1.667 versus 1.667; newly introduced unannotated non-lamp labels averaged 0.854 versus 0.854. Collateral valid-pair denominators were 34 and 34 respectively. These reference-specific outcomes describe answer preservation; the groups differ in edit size.

For `non_image`, clean-set agreement averaged 0.0%, versus 95.8% for full prefix. Non-lamp annotation disagreements averaged 1.417 versus 1.667; newly introduced unannotated non-lamp labels averaged 0.042 versus 0.854. Collateral valid-pair denominators were 34 and 34 respectively. These reference-specific outcomes describe answer preservation; the groups differ in edit size.

For `image` versus full prefix on the same 34 pairs: `{"both_recovered": 29, "full_prefix_only": 4, "neither": 1}`. Mean within-photo recovery difference: -0.125. These matched observations describe sufficiency in the tested cohort; they are not population equivalence or a significance test.

For `non_image` versus full prefix on the same 34 pairs: `{"full_prefix_only": 33, "neither": 1}`. Mean within-photo recovery difference: -0.979. These matched observations describe sufficiency in the tested cohort; they are not population equivalence or a significance test.

Adding the three assistant-prefix positions to image copying raised recovery from 29/34 to 32/34. In the matched comparison, both image-plus-assistant and full prefix recovered 31 pairs; 2 recovered only with full prefix and 1 only with image-plus-assistant. This smaller group therefore did not reproduce every full-prefix recovery. Its mean non-lamp annotation-disagreement count was 1.688, versus 1.667 for full prefix; this sample does not show a reduction in those collateral discrepancies. Whole-image copying still restores other clean-report labels, including labels absent from the annotations. The three exploratory choices were fixed before their results.

The tested proper subgroups did not cover every full-prefix recovery. The next preregistered question should use fixed leave-one-role-out/complement ablations on fresh photographs to test which omitted portions explain that gap, with magnitude controls. No further combinations were run here.

These remain exploratory training-image results selected for clean lamp reporting and masked omission, on one model, two prompts and one corruption. Repeated prompts are not independent photos. No p-values/confidence intervals, held-out confirmation, norm-matched causal claim, sparse concept discovery or autonomous detector claim is made. Annotation agreement and agreement with clean model answers are distinct references. Full-token-group copying does not identify a causal J-Space feature. Human cross-review remains pending.

Safe numerical outputs: [aggregate](aggregate.json), [CSV](token-scope.csv), [independent audit](independent-audit.json), [paired contrasts](paired-reference-contrasts.json), [teardown](teardown.json). The private delivery includes the exact audited scripts and raw-archive location. Slides, demo and all earlier scientific artifacts were preserved.
