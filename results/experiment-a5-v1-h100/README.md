# Experiment A5 — audited H100 results

A5 completed on October 23, 2026: **24 fresh training photographs, 40 eligible prompt pairs, 440 planned result slots**. All slots are accounted for: **400 completed and 40 geometry-unavailable**, with no failed execution cells. One magnitude-matched spatial-control answer was invalid JSON and is counted as unrecovered. All 291 previously exposed A1–A4 photographs were excluded; no final-test photographs were accessed.

Native lamp-region restoration recovers **34/40 pairs** (21/24 photos; photo-averaged mean **85.42%**, median **100%**) while copying a photo-averaged **20.00%** of visual tokens (median **19.46%**). All-image restoration recovers **38/40**, full-prefix **39/40**, and the complementary non-lamp region **3/40**. These are clean-reference copying results on an eligibility-selected training cohort, not held-out accuracy or exclusive concept localization.

Random-outside native controls recover **0/38 measured pairs**, with 2 unavailable; same-geometry translated controls recover **0/22 measured pairs**, with 18 unavailable. The same geometry limitations recur in the three norm diagnostics. Missing controls are retained on the frozen cohort and are not replaced; full-cohort means for incomplete conditions remain null. Magnitude-matched all-image restoration recovers **21/40**, with all 40 edit norms within the frozen tolerance. Region copying still introduces unannotated non-lamp labels (photo mean **0.7292** versus **0.7917** for all-image), so recovery does not establish collateral selectivity.

The **64-cell / 40-identity numerical gate passed**, at 2.6173 seconds per assessment and 15.6646 GiB peak VRAM. Runner execution took **28.64 minutes**. The [independent saved-state audit](independent-audit.json) reconstructed all 40 original-pixel maps and actual processor inputs, verified 42 native-state files, and checked 320 patch cells / 7,954 hook-call records / 69,976 generated-coordinate comparisons, with **zero native or untouched-state errors**. Numerical answer likelihoods and margins remain separate from generated recovery in [aggregate.json](aggregate.json).

The original GPU producer is immutable commit `c606181`. Its science execution completed successfully; the automatic report then exited with a tuple-versus-list comparison error after JSON serialization. Commit `3ae4fff` makes processor metadata stable across JSON round trips. The report and audit were regenerated from the unchanged, hash-verified saved data on CPU; no new GPU inference or cohort selection was performed. All **401 CPU tests**, Ruff, strict mypy and [Linux CI](https://github.com/MuneebHoda/vlm-jspace-car-damage/actions/runs/39918833384) pass for that fix.

The 529,238,043-byte raw archive is privately preserved in Chameleon and locally, with SHA-256 `73571b9692c4fc623a7347f3f7fe1b18d5fdbdb60d620854c398648cd595819b` and matching remote SHA-512. Owned VM, lease, boot volume, security group and scoped credential were released and independently checked absent/inactive at **2:38 AM Central**. Network interruptions delayed local preservation; cleanup waited for verified backup. No licensed photographs, private activations or individual raw answers are in Git.

Figure 1 (original photograph, annotation and mapped tile overlay) stays private. Figure 2 contains only exact token positions. Figures 3–5 show the actual measurements; unavailable conditions are omitted from the token-count scatter and have no full-cohort collateral mean. The [protocol](../../docs/experiment-a5-v1-h100.md), [config](../../configs/experiment-a5-v1-h100.json), [run provenance](run-provenance.json), historical [CPU proof](cpu-validation.json), [mapping validation](cpu-mapping-validation.json) and pre-run [resource proposal](resource-proposal.json) are retained. The CPU/proposal files describe their pre-authorization snapshot, not current execution status.

A5 is stacked on unmerged A4 [PR #41](https://github.com/MuneebHoda/vlm-jspace-car-damage/pull/41). Human scientific cross-review remains pending; neither PR is merged automatically. A6 is reasonable only as a separately authorized direction/selectivity study with fresh exposure accounting, since A5 supports spatial-origin relevance but does not isolate a selective J-Space direction. A6/A7 have not run.

| Condition | Recovered / eligible pairs | Photos with recovery | Photo mean | Unavailable | Invalid JSON | Copied visual fraction |
|---|---:|---:|---:|---:|---:|---:|
| P:masked | 0/40 | 0/24 | 0.0000 | 0 | 0 | 0.0000 |
| P:prefix | 39/40 | 24/24 | 0.9792 | 0 | 0 | 1.0000 |
| P:image | 38/40 | 24/24 | 0.9583 | 0 | 0 | 1.0000 |
| P:lamp_region | 34/40 | 21/24 | 0.8542 | 0 | 0 | 0.2000 |
| P:non_lamp | 3/40 | 2/24 | 0.0625 | 0 | 0 | 0.8000 |
| P:random_outside | 0/40 | 0/24 | unavailable | 2 | 0 | unavailable |
| P:spatial_control | 0/40 | 0/24 | unavailable | 18 | 0 | unavailable |
| M:image | 21/40 | 15/24 | 0.5000 | 0 | 0 | 1.0000 |
| M:random_outside | 0/40 | 0/24 | unavailable | 2 | 0 | unavailable |
| M:spatial_control | 0/40 | 0/24 | unavailable | 18 | 1 | unavailable |

Numerical LL/margin scores are separate from generated behavior; all fields and both score families are in aggregate.json.

Privileged clean-reference copying on eligibility-selected fresh training photos.
Repeated prompts are averaged within photos before means/medians.
Patch origins are geometric; bicubic preprocessing, vision attention and block-0 attention mix information.
Spatial control avoids annotations where possible; residual overlap and unavailable controls are explicit.
Primary edits differ in norm; BF16-scaled diagnostics are not exact native copies.
Invalid JSON is unrecovered; collateral labels are unknown. Unavailable conditions retain the cohort denominator.
No population necessity, held-out success, exclusive locality or selective J-Space claim.

Figure 1 contains licensed photographs and stays in the private mapping-review directory. Figure 2 derives from its exact recorded map. Figures 3–5 below derive only from these recorded measurements.

![Recovery](figure-3-recovery.png)

![Recovery versus copied tokens](figure-4-token-count.png)

![Collateral](figure-5-collateral.png)
