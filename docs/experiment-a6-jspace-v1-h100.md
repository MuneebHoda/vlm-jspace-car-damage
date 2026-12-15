# A6 follow-up — complete block-0 J-Space construction

User authorization on October 23, 2026: “Run these to create full J-Space”.
This is a separate, bounded follow-up from A6 publication commit
`d66e4025bab68fa29613b6acb4b8666ee2f9cf66` / draft PR #43. Original A6's
20-minute fitting cap and its results remain unchanged. The new
[config](../configs/experiment-a6-jspace-v1-h100.json) allows 45 minutes fitting.
One full H100, one visible GPU, one queue, at most four hours / 16 SUs, an owned
150 GiB disk and a final 45-minute preservation window apply. No automatic
extension, new cohort search, A7, final-test access, slides or demo changes.

## What “full J-Space” means here

The [pinned J-Lens contract](methods/jlens-contract.md) defines a context-averaged
linear sensitivity map, not model-weight training. Source is the residual after
zero-indexed decoder block 0; target is after block 27 before final normalization.
For every target coordinate, sum target cotangents over valid prefix positions,
then mean source gradients over the same positions (skip the first 16 and final
prompt positions). Average the four original clean fitting contexts equally.

Compute **all 3,584 rows in each of four contexts**: 14,336 full-fit VJPs and a
3,584-by-3,584 matrix (12,845,056 entries). “Full” denotes width, not an exhaustive
corpus, all layers, all positions separately, or a universal semantic workspace.
Native BF16 derivatives and four-context coverage retain A6's limitations.

Construct every eligible vocabulary direction as a unit row of
`(W_U * learned_final_RMS_gain) @ J`, with the same checkpoint, normalization,
151,651 eligible nonspecial vocabulary IDs and orientation as A6. Ordinary uses
J=I. This creates vocabulary-linked candidate readout/steering directions; a word
label alone does not establish a clean semantic feature or a usable intervention.
No low-rank replacement or old blocks-19/22/26 J100 is relabeled block-0 J-Space.

## Frozen stages and measured admission

1. Recheck prior resource cleanup, clean producer source, data/checkpoint/processor
   hashes, one full native-BF16 H100, available disk and the 70-cell / 44-identity
   numerical gate. Existing exact protected-coordinate checks remain unchanged.
2. Repeat the 16-row four-context probe with deterministic gradient algorithms
   and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Save all probes and their immediate
   repeats before fitting; require absolute 1e-6 agreement. Restore the prior
   gradient setting after each call, preserving generation settings. The earlier 25%-buffered forecast was
   1,255.13 seconds, above the old 1,200-second cap but below the new 2,700-second
   cap. Recompute on this hardware; admit only within the new cap and remaining
   budget. The full matrix must reproduce independently repeated probe rows to
   the pinned float32 1e-6 absolute tolerance. Save all four context matrices and
   their checksums so their equal mean can be reconstructed independently.
3. Build ordinary and J-Space dictionaries. Preserve seeded 96-row weight/gain
   samples privately for independent CPU checks of orientation and row
   normalization. Failed/incomplete full construction stops the follow-up; it
   cannot become a completed “full J-Space” result.
4. Rerun all 29 frozen A6 conditions/baselines on all ten original eligible prompt
   pairs: 290 scientific slots, K=1,5,10,25, identical signed group pursuit,
   native BF16 application and rank/actual-norm-matched random controls. Original
   baseline generations must reproduce the saved eligibility. All unavailable,
   invalid, failed and native-copy failures retain the original denominator.

The fit corpus is exactly the earlier four A5 fitting prompt contexts, selected
before A6 outcomes from the 16-photo SVD fit partition. Confirmation does not fit
J or SVD. The eight-photo / ten-pair A6 cohort and 24 screening records are bound
to the verified parent archive SHA-256
`792014d8523d4530924cb0335b8a425f2631581b29d297fbf3063b55739bb28f`.
The immutable input manifest pins every parent cohort/screen file. Their
**parent outcomes are already known**; this is a fixed-cohort follow-up, not a
new blind confirmation. There is no additional screening or favorable-case
replacement. The original cohort remains separate from fitting/development.

At a five-second planning floor and 25% buffer, fixed-cohort admission covers
370 equivalent inference units plus 2,700 seconds fit and 1,800 seconds planning
overhead: about **132.4 minutes** inside the science window, plus setup/gates and
45 minutes preservation. New measured rates and decomposition time can refuse
execution. Each dictionary is about 2.03 GiB; two dictionaries, four 49 MiB context
matrices and the averaged matrix fit within the existing disk plan. Gradient probe
peak was previously about 19.46 GiB on a full H100. The previous actual full A6
runner took 16.98 minutes with J-Space blocked; new full-fit time is not invented.

## Preservation, independent audit and interpretation

Freeze source/config/authorization/checkpoint hashes, inputs, context IDs, rows,
coefficients, actual BF16 edits and outputs privately. Save context-completion
checkpoints as well as engineering/dictionary/cohort/science snapshots. Preserve
and verify the complete private cloud/local archive before owned-resource cleanup;
independently confirm deletion and revoke the scoped credential. CPU reporting
follows resource release. Verify all four full-context matrices and their equal
mean, probe replay, 96 dictionary rows per method, exhaustive signed-selection
certificates, exact applied source hashes, geometry, labels and protected traces.
All prior 1e-5 numerical, 0.1% norm and exact unselected/generated-state tolerances
are unchanged.

Publish aggregate recovery, reconstruction, actual span/BF16 ranks, coefficients,
collateral/annotation-relative disagreement, paired comparisons and six measured
figure pairs. Report true generated lamp recovery, not only likelihood. Any
vocabulary-support overview is aggregate, descriptive and does not by itself
validate the meaning of a direction. Compare all methods on the same cohort;
a result may support or fail to support J-Space beyond ordinary/SVD/random controls.
No individual data, raw tensors, credentials or model weights enter Git.
A7 remains a separate donor-independent study; computing J does not validate it.


## First full-fit verification failure and bounded retry

Producer `de40b9a` saved all four full-context matrices on October 23, but its
full/probe comparison failed before dictionaries or scientific conditions ran.
The private raw archive SHA-256 is
`9ee6931df44f2fb4df996300671c592c3bd7bc83d5cecaef12f010234e247935`
(268,551,709 bytes). These matrices are unvalidated. Compute, lease, security group
and credential were independently confirmed removed. The first reserved interval
was 18:44:00–19:00:47.973655 UTC (1,007.973655 seconds).

CUDA gradient nondeterminism is a suspected cause, not established from the
first attempt because those probe tensors were not saved. The retry explicitly
requests deterministic gradients, preserves immediate probes, and retains the
same full/probe absolute 1e-6 check. It must stop before expensive fitting if the
immediate replays differ. The independent CPU audit also checks both probe sets.
The retry ends no later than the original 22:44 UTC resource deadline and retains
the 21:59 UTC science cutoff; total reserved seconds across attempts remain below
14,400, at four SUs/hour. No extra budget, cohort or scientific tolerance is added.


The deterministic second attempt fitted all four contexts in 630.9053 seconds,
with a buffered forecast of 1,436.2750 seconds. Immediate and full/averaged probe
replays both had zero maximum error. It then failed before J-Space dictionary
construction because fit metadata `transport.json` collided with the checksum
sidecar for `transport.pt`. Fit metadata now uses `transport-fit.json`; the matrix
retains its standard numerical-artifact sidecar. A regression test runs actual
dictionary construction, persistence and reload without mocking those boundaries.
No scientific conditions executed in this attempt. Its private archive SHA-256 is
`a601868e4428cd8c943fa1c5db160e8d59c69c1afeeef85d7601edba0c03d426`
(2,193,524,719 bytes). A clean retry repeats the full fit and original gates; no
outcome, cohort, numerical tolerance or original deadline is changed.


The clean retry also carries forward cumulative fitting time. The first attempt's
full fitting is conservatively bounded by 555.274364 seconds (engineering-complete
mtime through job exit, including its probes/failure overhead); the second fit
measured 630.905344 seconds. The third attempt therefore receives at most
1,513.820292 seconds, keeping all full fitting within the original 2,700-second
allowance. Its fresh approval may only lower the configured cap. The original
25%-buffered probe admission, 21:59 UTC science cutoff and 22:44 UTC resource
cutoff remain in force. The third reservation is 19:36–22:44 UTC; prior reserved
time is conservatively bounded by 2,282.314730 seconds, below the shared four-hour
ceiling when combined with this reservation. No resources overlap.


## Completed outcome — October 23, 2026

Producer `80e03972bd57f545c80d81b65965bb0d1d5dc440` completed all 290 slots with
zero failed/unavailable cells and zero invalid JSON. The full-width 3,584-by-3,584
transport and 151,651-row dictionary were built. The final fit took 624.158388
seconds; its 1,465.870072-second buffered forecast fit the remaining
1,513.820292-second allowance. Immediate/full probe errors were both zero.

J-Space recovered 0/10 missing lamp reports at every K=1,5,10,25; SVD K=10
reproduced 8/10 and native copying 9/10. At K=25, J-Space applied relative error
was 0.967834 versus ordinary 0.983045 and SVD 0.640537. All 210 prior completed
generations reproduced exactly, and the four full context matrices repeated the
previous completed fit bit for bit. Independent CPU auditing passed for all
270 applied patches, 80 selection certificates, 7,047 hooks, 62,541 generated
coordinate comparisons and 96 dictionary samples per method. Six measured figure
pairs and the full interpretation are in the [completed report](../results/experiment-a6-jspace-v1-h100/README.md).

Cumulative full fitting is bounded by 30.172302 minutes; total reservations by
83.820532 minutes. Every private archive is verified, and all owned resources and
scoped credentials were independently confirmed removed. No A7 or final-test
execution occurred. The known-outcome cohort and oracle clean-reference edits
retain their original interpretation limits. Human scientific review is pending.
