# A12 exploratory natural-omission correction: supervised probe

No new GPU inference contributes to these results. The original October 2 baseline captures were located in the authorized derived-data directory. The importer reverified the backup inventory hashes for the two baseline manifests, prediction ledgers, and every selected capture. It checked image bytes by recorded image hash, labels against the frozen plan, paired prompt/input fingerprints, revision, decoding, BF16 capture site and stored output parsing. Coverage: 5,560 TRAIN feature rows, 405 calibration and 405 scoring original predictions/captures. All validation images were previously examined; this result is exploratory, not independent confirmation. No TEST images or tensors were accessed.

## Frozen gate and direct addition

The CPU refit retained the established six-head grouped TRAIN-only methodology. The calibration gate qualified: 32 annotated omissions recovered among 39 suggestions (82.05% observed precision; seven annotation-negative suggestions). The locked logit threshold was 0.1449947357. Calibration PR and intervention-frequency curves are attached; the scoring split was not used to choose a threshold.

On the 405 scoring photos, 391 had valid baseline omissions, including 64 annotated lamps. The probe achieved 0.9767 AUROC and 0.9074 AP on that omission subset (AP prevalence reference 0.1637). The previous 0.9688/0.8650 is from a different, broader exposed subset; this difference is not a matched improvement. Direct addition recovered 47/64 annotated omissions, yielding 58 suggestions at 81.03% suggestion precision (95% paired-photo bootstrap interval 70.45–91.07%); 11 were annotation-negative. It modified 14.32% of all scoring outputs and did not remove any non-lamp labels. Full-cohort lamp precision went from 92.86% to 83.33%, recall from 16.88% to 77.92%, micro-F1 from 0.6798 to 0.7263, and exact-match from 47.90% to 50.62%. The paired recall improvement was 61.04 percentage points [50.55, 71.83]. See the JSON for all intervals. Annotation-negative does not establish absence.

## Steering decision

The prespecified 64-photo subset had 23 gated annotated omissions but only one annotation-negative suggestion (five required). It cannot test the intended false-suggestion rejection trade-off at the required support. Do not run or top up the steering pilot for this gate. No steering result is claimed.

## Pending readout comparisons

The exact historical J100 transport was recovered and matched its recorded digest. Ordinary and Jacobian vocabulary readouts and genuine sparse layer-22 coefficients require the pinned output weights and separate verification/computation. They are not measured in this release. Do not interpret the historical J100 vocabulary proxy as a new sparse-scoring result. Private model parameters, generated answers and activations were retained outside Git.
