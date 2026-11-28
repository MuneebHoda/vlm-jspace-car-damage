# A11: Spatial selectivity of donor-independent steering

**November 28, 2026 outcome: GPU workload complete, saved-edit audit failed, aggregate results pending.**

A11 tests whether the frozen A7 prototype is more effective on the target visual
tokens than on an equal-area wrong region at the same per-token strength. Its
frozen design uses 16 training photographs, two prompts and six conditions for
192 scientific assessments. The engineering pilot and identity checks precede
evaluation. The frozen source passed [229 CPU checks](verification.json).

## November 27 initial attempt

The one-H100 Chameleon reservation opened at 8:32 PM Pacific. The launcher
recorded a `ValueError` around startup and a later monitoring connection timeout.
A checksum-verified manifest subsequently confirmed that the cloud worker had
started and had published a partial preservation archive. The worker's manifest
reported `ValueError`, scientific workload incomplete, analysis incomplete, and
an empty aggregate inventory. The preserved status records contain only the
exception class. The failing stage, exception message and number of completed
assessments are unverified. The exception's connection to the launcher events
is also unverified.

The original and partial preservation records remain private on Chameleon.
Live verification found the lease inactive and the worker and its boot volume
gone. There is no A11 comparison to interpret from this attempt.

## Startup repair and rerun

Replaying the original source archive reproduced a startup failure. The
extractor removed executable permissions from three tracked scripts, so Git
reported a dirty checkout and the source guard raised `ValueError`. The repaired
extractor restores owner-only executable permissions for source files and
leaves TRAIN extraction permissions unchanged. The exact frozen source archive
then passed the original clean-checkout and checksum checks. All 117 focused
CPU tests passed.

The repaired H100 worker launched at 11:57 PM Pacific on November 27. It then
reported a `ValueError` during TRAIN archive recovery, before recording any
engineering or scientific assessments. The exact older worker's failure
message was unavailable, so the reproducible source-permission issue does not
establish which check ended that attempt. The new failure record is preserved
privately on Chameleon and the rerun worker and lease were released.

## Verified TRAIN intake repair

An approved CPU diagnostic on Chameleon read the preserved exception and
recovered the exact TRAIN archive. The path guard rejected the archive because
it contained two extra files outside the training image tree and required
annotation path. The verified inventory contained 5,632 training-tree files and
one required training annotation.

The repaired intake validates the full archive inventory for unsafe members and
protected-split paths, then materializes only the required annotation and files
inside the training tree. The repaired code passed an actual extraction on
Chameleon, and the extracted annotation matched its frozen checksum. The CPU
diagnostic was released after verification. The focused suite passed 116 tests.

## November 28 GPU rerun

The repaired H100 worker passed TRAIN recovery, source validation, model
checkpoint validation and geometry preparation. It finished all 32
engineering assessments, passed the engineering gate and saved all 192
planned evaluation records. The independent saved-edit audit failed
after inference, and the verified manifest lists zero aggregate result files.
Both the original inference archive and the partial archive with audit logs
remain private on Chameleon. The worker and lease were released.
