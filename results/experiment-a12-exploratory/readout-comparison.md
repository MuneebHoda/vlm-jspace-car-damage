# A12 matched readouts and steering disposition

Verification addendum: An unchanged CPU replay preserved all 810 scores per readout in private storage and reproduced the original aggregate files byte-for-byte. `matched-readout-pr.png` shows calibration and scoring curves; `paired-readout-bootstrap.json` contains 2,000 paired photo-bootstrap draws summarized as percentile intervals. On scoring, probe minus nonnegative sparse J-Space was +0.4767 AUROC (95% CI 0.4599–0.4889) and +0.7437 AP (0.6872–0.7915). The historical-run retention limits noted below do not apply to the replay. No signed-coefficient result is available.

All four readouts used the same 391 valid baseline omissions in the frozen exploratory scoring partition (64 annotated lamp positives, 327 annotation-negative). The average-precision prevalence reference was 0.1637. These photographs had been examined historically; no independent confirmation or TEST result is claimed.

| Readout | AUROC | Average precision | Qualified on calibration |
|---|---:|---:|---|
| Supervised probe | 0.9767 | 0.9074 | Yes |
| Ordinary vocabulary proxy | 0.4290 | 0.1497 | No |
| Jacobian vocabulary proxy | 0.6105 | 0.2513 | No |
| K=25 sparse J-Space (nonnegative coefficient sum) | 0.5000 | 0.1637 | No |

The CPU reconstruction used the pinned output weights, final RMS gain, layer-22 J100 transport and eligible token IDs; each input material digest matched the published record. The reconstructed dictionary is compatible in inputs, orientation, dtype and dimensions, not byte-identical to the historical GPU-built dictionary. The solver's orientation, chunked/full scan agreement, reconstruction identity, nonnegativity and tiny exhaustive-oracle checks passed. The independent checks do not establish K=25 global optimality.

The completed sparse analysis used nonnegative pursuit and summed selected coefficients on the frozen lamp-alias token IDs. This is a genuine coefficient-based sparse readout, not the Jacobian proxy. It is **not** the proposed signed-coefficient gate. The score definition was not changed after seeing its outcome. Its calibration scores had only one distinct threshold on 389 eligible omissions, and scoring AUROC was 0.5 with AP equal to prevalence. This tests one simple lamp-alias score: it does not establish that the dictionary lacks recoverable lamp information or that a signed score would fail. No threshold qualified and no sparse steering followed. Raw sparse per-image scores were not persisted by this runner; the aggregate and calibration curve are preserved.

The supervised gate did qualify on calibration, but its frozen 64-photo steering subset had only one annotation-negative suggestion, below the predeclared minimum of five. No steering was run, no cohort was topped up, and no conclusion comparing steering to direct addition is possible. The direct-add results and their paired photo-bootstrap intervals are in `probe-direct-add.json`; paired uncertainty for discrimination differences between readouts was not computed. The observed pattern supports a supervised readout for this omission task more strongly than the tested vocabulary-based scores, without establishing causal use or a deployable correction.
