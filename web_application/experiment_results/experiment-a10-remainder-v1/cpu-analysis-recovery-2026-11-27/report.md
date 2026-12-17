# A10 results: J-Space and the remainder at the early visual-token site

The frozen A10 study completed on 200 training photographs with both prompts. At the same per-pair SVD25 BF16 edit magnitude, the original J-OLS25 component reported the focal label on **165/400** prompt pairs (41.25%) and the remainder on **160/400** (40.00%). Their paired difference was **+1.25 percentage points** for J-OLS25 (95% photo-bootstrap interval **−1.50 to +4.00**, 200 complete photos). The study leaves the direction of the overall matched-magnitude effect uncertain.

The site was the saved, localized visual-token region after decoder block 0. The remainder was the clean-minus-masked activation change minus the **unscaled** J-OLS25 reconstruction. Native restoration copied the full localized clean change in one BF16 write. The separate 24-photo engineering pilot was excluded from evaluation estimates. This report concerns the early-site study. The earlier layer-22 study used a different site and its full-restoration control recovered zero reports.

## Reporting, recovery and applied magnitude

Focal reporting includes all 400 photo–prompt pairs. Conditional recovery covers the 53 pairs on 42 photos where the clean input reported the focal label and the masked input omitted it. The last four columns show full-cohort means of unscaled residual L2 norm, recorded multiplier, achieved BF16 edit L2 norm and BF16 rounding L2 error. The three matched arms used the same saved target per pair, with mean target 435.5950 and relative tolerance 0.001.

| Condition | Focal reports / 400 | Recoveries / 53 | Natural L2 | Multiplier | Applied BF16 L2 | Rounding L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean replay | 185 | 53 | — | — | — | — |
| Masked replay | 139 | 0 | — | — | — | — |
| Native full restoration replay | 184 | 41 | 615.07 | 1.000 | 615.07 | 0.000 |
| J-OLS25, matched | 165 | 14 | 163.76 | 2.586 | 435.60 | 1.118 |
| Remainder, matched | 160 | 18 | 592.69 | 0.730 | 435.60 | 0.887 |
| J component, natural | 141 | 1 | 163.76 | 1.000 | 163.77 | 0.926 |
| Remainder, natural | 173 | 33 | 592.69 | 1.000 | 592.69 | 1.012 |
| Full change, matched | 174 | 30 | 615.07 | 0.702 | 435.60 | 0.883 |

All evaluation outputs parsed, and all planned matched edits were representable within tolerance. The main matched contrast yielded 147 pairs reporting the focal label under both edits, 18 under J-OLS25 alone, 13 under the remainder alone, and 222 under neither. On the 53 recovery opportunities the corresponding counts were 6, 8, 12 and 27. The paired difference on those 42 photos was −4.76 points for J-OLS25 (95% interval −21.43 to +10.71). Native restoration missed 12 of those 53 pairs. Matched J-OLS25 recovered zero of the 12, and the matched remainder recovered two.

The natural remainder recovered 33 pairs at roughly 3.6 times the average applied norm of the natural J component, which recovered one. Once their norms were matched, the difference in recovery narrowed to four pairs. The magnitude-matched full change recovered 30, and native full restoration recovered 41. Together these observations show that the change left after subtracting the J reconstruction can restore focal reporting and that both the edit content and magnitude warrant attention.

## Class-specific matched comparisons

The difference is J-OLS25 minus remainder, using both prompts averaged within each photo. Class intervals are exploratory and unadjusted.

| Focal class | Photos | Matched focal reports, J / remainder | Paired difference in points [95% CI] | Eligible pairs | Matched recoveries, J / remainder |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lamp broken | 80 | 9 / 13 | −2.50 [−7.50, +2.50] | 28 | 4 / 10 |
| Dent | 60 | 106 / 105 | +0.83 [0.00, +2.50] | 0 | — |
| Scratch | 60 | 50 / 42 | +6.67 [+0.83, +12.50] | 25 | 10 / 8 |

The matched scratch estimate favored J-OLS25 in this cohort, and the lamp estimate favored the remainder with uncertainty in both directions. Dent contributed to overall reporting but had zero eligible recovery pairs. These results concern a donor-conditioned edit on reused training photos. Generalization to independent photographs and donor-independent steering remain open.

## Collateral label changes

The first two recovery columns partition the successful pairs among the 53 opportunities. The label-instance columns count nonfocal labels across all 400 pairs. A correct label loss means a label present in both the annotation and the clean output was omitted after the edit. A new unannotated label was absent from both the clean and masked outputs.

| Condition | Recoveries without loss | Recoveries with loss | Recoveries without loss or a new unannotated label | Correct labels lost | New unannotated labels | Unannotated labels already in either baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native full restoration replay | 40 | 1 | 40 | 15 | 7 | 114 |
| J-OLS25, matched | 14 | 0 | 13 | 36 | 19 | 89 |
| Remainder, matched | 17 | 1 | 16 | 34 | 3 | 103 |
| J component, natural | 1 | 0 | 1 | 64 | 2 | 78 |
| Remainder, natural | 32 | 1 | 32 | 23 | 4 | 114 |
| Full change, matched | 29 | 1 | 28 | 23 | 3 | 115 |

The matched J arm introduced 19 annotation-disagreeing label instances absent from both baselines, versus three for the matched remainder. Seventeen of the 19 were on lamp-focal pairs. The [label audit aggregate](label-audit-tables.json.gz) includes per-label and class counts, full reporting strata, native failures and photo-level uncertainty for A10 and the saved A8/A9 comparisons.

## Recovery and reproducibility

The archived GPU workload contained 432 pilot and 2,800 evaluation records. The original reporting step stopped because it applied the original configuration file checksum to a reserialized copy. The repaired analysis checks the original frozen file and still validates the prepared copy against its own manifest checksum. Thirty CPU tests passed, including a regression test for precisely that distinction. The CPU analysis used the checksummed GPU archive, A6 materials and A8 parent. Original and derived private records are preserved on Chameleon. The recovery used saved outputs and CPU replay.

[Comparative figure](remainder-aggregate.svg) · [A10 aggregate tables, overlaps and scaling](remainder-aggregate.json) · [A8 parent method aggregates](a8-aggregate.json) · [Provenance and checksums](provenance.json)
