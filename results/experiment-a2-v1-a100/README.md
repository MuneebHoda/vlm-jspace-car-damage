# Experiment A2: earlier clean-prefix copying restores generated lamp reports

Completed October 16, 2026 on one visible NVIDIA A100 80GB PCIe. Exploratory training-only results; second-contributor review remains pending.

**Answer:** copying the clean original-input prefix after block 0 restored lamp reporting in **35/36 eligible pairs from 24 fresh photographs**, versus **0/36** after block 19. There was recovery on **23/24 photographs**. Mean recovery after averaging eligible prompts within each photograph was **95.8%**; the median was **100%**. The pair-weighted rate is 97.2%, a different denominator. The single block-0 failure produced valid JSON and remains in the results.

The clean next-token distribution matched at both sites, while generated behavior differed. This is evidence that earlier full-prefix information can restore behavior under this protocol. It does not establish a localized lamp concept or a J-Space intervention.

## Generated recovery: primary endpoint

| Cohort | Post-decoder block | Recovered / eligible pairs | Photos with recovery / photos | Image-mean recovery | Image-median recovery |
|---|---:|---:|---:|---:|---:|
| Development | 0 | 16/16 | 13/13 | 100.0% | 100.0% |
| Development | 7 | 16/16 | 13/13 | 100.0% | 100.0% |
| Development | 11 | 15/16 | 12/13 | 92.3% | 100.0% |
| Development | 19 (patched reference) | 0/16 | 0/13 | 0.0% | 0.0% |
| Fresh replication | 0 | 35/36 | 23/24 | 95.8% | 100.0% |
| Fresh replication | 19 (patched reference) | 0/36 | 0/24 | 0.0% | 0.0% |

![Generated lamp recovery by block, with development and fresh replication kept separate](earlier-prefix-recovery.png)

Block indices are zero based. Block 19 receives a full-prefix patch and is a **patched reference**; each eligible pair also has its own untreated clean and masked baselines. All 16 historical development pairs from 13 photos still qualified on recheck; both clean and masked generated token sequences matched their historical records exactly.

Blocks 0 and 7 tied on development recovery. The frozen rule selected block 0 by the third criterion: image-mean annotated margin gain (3.927 versus 3.894 nats). This small score difference does not establish block 0 as uniquely optimal. Block 11's one development failure also produced valid JSON. Only the selected block 0 and reference 19 were run on replication; replication outcomes did not trigger more layer searches.

## Cohorts, masking and intervention

The versioned [protocol](../../docs/experiment-a2-v1-a100.md) and [config](../../configs/experiment-a2-v1-a100.json) retain Qwen2.5-VL-7B revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, native BF16, the two closed-set prompts, greedy decoding with a 96-token limit, canonical multilabel ordering and candidate batch size one. Masking fills the lamp-polygon union with gray 128. Qwen remains frozen.

Among 489 eligible lamp-annotated training photographs, 72 known prior/engineering photographs were excluded before fresh recruitment, leaving 417 candidates in deterministic order. Screening stopped after 94 fresh photographs: both prompts were recorded for all 94, yielding 188 screened pairs, **36 eligible pairs from 24 photographs**, and **152 excluded pairs because the clean answer did not report lamp**. No geometry/alignment, parsing or masked-omission exclusions occurred. Only eligible pairs enter recovery denominators; the cohort does not automatically contribute 48 pairs.

The replication cohort was frozen at **17:58:52.733615 UTC**, before any new development or replication scientific patch outcomes. Independent audit confirmed no overlap with development or prior/engineering exclusions. The 374-image test split was not accessed. All screening, exclusion, engineering and scientific records are preserved privately.

For every patch, the photograph remained masked. Clean states were captured from the original-input **prefill only**, then copied at all original prefix positions after one decoder block on every cache-free forward. Newly generated positions were independently verified unchanged by the patch. Teacher-forced answer positions were also outside the copied prefix. This is privileged full-prefix restoration, including image and prompt coordinates, rather than a sparse or image-only intervention.

## Complete-answer scores: separate endpoints

Entries below are **image-averaged mean / median gains in nats relative to the masked baseline**. Full-answer log-likelihood (LL) and the paired margin, `score(full label set) - score(same set without lamp)`, are reported for both annotation-based and clean-generated-answer families. Sequence scores are not calibrated class probabilities.

| Cohort / block | Annotation LL gain | Annotation margin gain | Clean-report LL gain | Clean-report margin gain |
|---|---:|---:|---:|---:|
| D / 0 | 2.601 / 1.725 | 3.927 / 2.601 | 4.264 / 4.144 | 3.907 / 3.090 |
| D / 7 | 2.523 / 1.357 | 3.894 / 2.539 | 4.187 / 4.140 | 3.887 / 2.966 |
| D / 11 | 2.581 / 1.549 | 3.890 / 2.601 | 4.224 / 4.005 | 3.860 / 2.965 |
| D / 19 | 1.685 / 0.544 | 2.371 / 0.719 | 1.550 / 0.215 | 2.201 / 0.542 |
| R / 0 | 2.511 / 1.915 | 4.373 / 4.303 | 5.126 / 5.362 | 4.024 / 3.038 |
| R / 19 | 1.891 / 1.138 | 2.643 / 2.111 | 1.048 / 0.027 | 1.542 / 0.365 |

![Answer-margin gains, shown separately from generated recovery](earlier-prefix-scores.png)

All 136 scientific patches reproduced the clean initial next-token logits with maximum absolute error **0**, including both sites in all 36 replication pairs. Yet block 19 had no generated recoveries despite positive image-mean annotated margin gains for every replication photograph. Initial-logit agreement and positive complete-answer margins therefore remain separate from generated lamp reporting.

Audited token boundaries were available for all 544 patch/answer-family assessments. On replication, the annotated margin gain at block 0 decomposed into mean damage-label contribution **1.837** and formatting contribution **2.536** nats; at block 19 these were **2.180** and **0.463**. For clean-report margins the corresponding contributions were **1.317 + 2.707**, and **1.007 + 0.535**. Mixed-boundary contributions were zero. These descriptive comparisons involve two different candidate strings and do not isolate a causal lamp feature. Means/medians for all sites, answer families and token regions are in [the descriptive diagnostics](descriptive-diagnostics.json) and [token-margin CSV](token-margin-decomposition.csv).

Other labels changed too. Across the 36 replication pairs, block 0 added crack in 26, glass shatter in 24 and scratch in 12, and removed dent in 4, relative to masked generation. Block 19 added these labels in 4, 3 and 7 pairs respectively, and removed scratch in 4. These are label-change counts over paired prompts, not independent photo counts or accuracy gains. This is broad restoration, not lamp-specific control. All six conditions are retained in [collateral-label changes](collateral-label-changes.csv).

## Numerical, provenance and resource checks

The [real-7B engineering gate](engineering-2026-10-16.json) completed 21 cells. All 14 no-op, zero-edit and masked-to-masked parity comparisons passed with identical tokens and zero LL/next-logit error. Final-block-27 clean-next-logit sanity error was zero. Tolerances remained `1e-5`. Input IDs, grid, sequence masks and model-derived RoPE coordinates aligned; changing the configured block changed the actual hook.

The [independent post-run audit](audit.json) verified all **240 completed scientific cells** (104 clean/masked baselines and 136 patches), no duplicate keys or failed scientific cells, zero invalid patched JSON, 53 native BF16 state-file hashes, 37 selected original-photo hashes, 44 producer module hashes, the unchanged dependency lock and the exact A1 model checkpoint. It checked 4,298 saved hook-call records and 41,462 generated-coordinate comparisons: native-copy and unselected-coordinate errors were zero throughout. Masked input hashes remained unchanged for every patch. The exact frozen cohort, selection ordering and all eligible denominators were independently reconstructed. Raw photo identities, outputs and activations stay private.

Actual prefill edit norms and prefix sizes are in [the diagnostics](descriptive-diagnostics.json). On replication, prefix lengths were 950–1,101 tokens. Block-0 L2 edit norm mean/median was **1,125.38 / 1,153.38**; block-19 was **2,936.17 / 3,048.58**. These are full-prefix norms, not norm-matched concept edits. Per-forward norms remain in the private raw records.

Runner wall time charged against the four-hour cap was **39.04 minutes**; scientific peak VRAM was **15.71 GiB**. The early-block benchmark averaged 4.154 seconds per cell. Resource admissions applied the 25% forecast buffer and 2 GiB disk reserve. The user explicitly approved reserving the physical four-A100 host, while the experiment exposed one GPU to one queue. The host existed for **61.55 minutes** including provisioning and backup. The full **1,603,915,700-byte** archive was hash-verified and audited before [teardown](teardown.json): the instance and lease were released at **18:28:56.927907 UTC**, with zero study instances/leases remaining. SSH service/socket stayed inactive, and no floating IP was allocated.

[Run provenance](run-provenance.json) records the immutable GPU producer `67f1abe1f266b21a474b0050daed3426c67f51c9`, model/processor and artifact hashes, reporter revision and backup digest. Subsequent reporter edits only clarified figure captions/reference labels and score-axis headroom; regenerated numerical aggregates exactly match the remote producer's aggregate. The producer passed [Linux CPU CI](https://github.com/MuneebHoda/vlm-jspace-car-damage/actions/runs/38938600657): **280 tests**, Ruff format/lint, strict mypy, tracked-file policy and offline CLI smoke. Numerical GPU evidence is recorded separately from these synthetic CPU tests.

## Interpretation and next step

Earlier full-prefix copying is behaviorally sufficient for almost all eligible cases in this fresh exploratory sample, whereas contemporaneous block-19 copying is not. The earlier hypothesis about masked influence on newly generated states remains a hypothesis: A2 changes copying depth and leaves generated positions untouched; it does not directly test that mechanism.

The sample is conditioned on clean lamp reporting and loss after one gray masking procedure, uses training photographs and two frozen prompts, and covers one checkpoint/hardware setting. Repeated prompts are averaged within photographs, development and replication stay separate, and no p-values or confidence intervals are claimed. Neither the near-complete early success nor zero late successes establishes a population rate. Human cross-review and held-out testing remain outstanding.

The next useful study is a **preregistered token-scope ablation at the successful early site**, comparing full-prefix and image-only copying on fresh photographs before attempting sparse J-Space decomposition. A subsequent same-history generated-position experiment could test the late-failure mechanism. Neither follow-up was run automatically. Existing A1 artifacts, the demo and slides were preserved; this PR remains unmerged.

Machine-readable primary and score summaries: [aggregate JSON](aggregate.json), [CSV](earlier-prefix.csv). PNG and SVG versions of both figures accompany this report. Authorized local delivery also contains the exact independently executed audit/diagnostic scripts; their hashes are in the public audit records. Full raw records are retained in verified private cloud and local backups.
