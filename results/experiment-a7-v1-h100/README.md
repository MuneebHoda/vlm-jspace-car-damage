# A7 — donor-independent steering: completed exploratory run

All **192 scientific cells** completed on one full H100 on October 30, 2026.
All 18 engineering checks passed. Independent CPU replay passed for 128 applied
edits and 2,856 protected hook calls. There were **zero failed/unavailable cells
and zero invalid JSON answers**. No final-test data or new fitting was used.

The fixed training-derived update changed reporting without an evaluation donor,
but it also introduced lamp reports on annotation-negative photos and changed
other damage labels. This small experiment does **not establish selective visual
damage control, validated J-Space semantic steering, or a reasoning workspace**.

## Design and approved exposure limitation

Eight lamp-positive and eight annotation-lamp-negative TRAIN photographs were
selected before inference; each received both frozen prompts and six conditions.
The intervention is the existing training-only mean-difference prototype in the
K25 SVD space, broadcast across prepared image tokens after block 0. Its direction
and training magnitude were fixed. Controls used seeds 1, 2 and 3 and matched the
prototype's actual BF16 edit norm. There was no per-photo donor, polygon,
coefficient fitting, generated-outcome screening or gain optimization.

The user explicitly approved the [exposure amendment](exposure-amendment.json)
before GPU execution: keep the 192-cell design and document possible prior
criteria exposure. Chenxin's criteria-run photo IDs were unavailable; its reported
489 positive photos equal the TRAIN lamp-positive count. Actual membership is
unverified. **These photos must not be called untouched or globally unseen.**
They remain disjoint from the documented 379-photo A1–A6/source-fit union plus
the conservative single-class exclusions (2,056 unique exclusions total). Three
available swap CSV ledgers were checked and had zero overlap with this cohort.
The selected photos are multilabel; conclusions concern that limited population.

Producer: `54d23c741e27d3f936751c9b95b0a97a0defdd81` (implementation `102e2b6`
plus the approved exposure amendment). The [frozen config](../../configs/experiment-a7-v1-h100.json),
[protocol](../../docs/experiment-a7-v1-h100.md), and
[execution plan](../../docs/experiment-a7-execution.md) retain the computational
design. The earlier [readiness snapshot](readiness.json) describes preparation,
not the subsequent execution. Actual execution evidence is in [execution.json](execution.json).

## Actual generated reporting

Each table denominator is **eight photos × two prompts = 16 assessments**, not
16 independent photos. Analysis averages the two prompts within each photo.

| Condition | Lamp-positive reports | Annotation-negative reports |
|---|---:|---:|
| Baseline | 5/16 (31.25%) | 2/16 (12.50%) |
| Sham | 5/16 (31.25%) | 2/16 (12.50%) |
| Fixed prototype | 7/16 (43.75%) | 5/16 (31.25%) |
| Random 1 | 3/16 (18.75%) | 1/16 (6.25%) |
| Random 2 | 0/16 (0.00%) | 1/16 (6.25%) |
| Random 3 | 1/16 (6.25%) | 0/16 (0.00%) |

![Audited photo-level A7 lamp reporting](lamp-reporting.png)

Bars are photo means; error bars are descriptive image-bootstrap 95% intervals
(2,000 resamples, seed 17). The prototype's positive-stratum rate interval is
12.5–75.0%; its negative-stratum interval is 6.25–62.5%. Eight photos per stratum
provide limited precision; no significance or population-generalization claim is
made. Annotation-negative means no lamp annotation, not verified absence of damage.

The frozen primary endpoint, positive-photo prototype reporting minus the mean of
the three random controls, was **+35.42 percentage points**, with descriptive
image-bootstrap interval **+10.42 to +62.50 points**. Random controls also suppressed
baseline lamp reporting: their positive-stratum mean was 8.33%, versus baseline
31.25%. Thus the primary contrast is not all newly recovered reporting. The
prototype's net increase over baseline was **12.50 points on positives**, while
annotation-negative reporting increased **18.75 points**.

## Transitions, preservation and numerical endpoints

On positives, the prototype introduced three lamp reports across two photos but
lost one previously present report, giving the net gain of two
prompt assessments. On annotation-negatives, it introduced three reports across
two photos and lost none. All examples remain in their original denominators.

Within the positive photos with at least one baseline omission, descriptive
photo-averaged reporting was 25% under the prototype (six photo memberships).
For initially reported positive cases it was 66.67% (three memberships).
These prompt-defined groups overlap at the photo level; they are not nine
independent photos. Full subgroup Ns and uncertainty are in [aggregate.json](aggregate.json).

Other-label changes were substantial. Across the 32 prototype-versus-baseline
prompt assessments, 40 non-lamp label instances were added: 18 were consistent
with the annotations and 22 were not. The prototype lost two of 40 previously
correct non-lamp label instances (both in the positive stratum). These are paired
label-instance counts, not independent statistical observations. Exact complete
annotation-label agreement remained 0/16 on positives; on negatives it increased
from 0/16 to 3/16. Target-word frequency therefore does not summarize full-task
performance.

Photo-averaged complete annotated-answer log-likelihood changes versus baseline
were −0.2065 nats on positives and +0.2447 on negatives. The full-answer
`with_lamp − without_lamp` margin increased +0.2901 and +3.8759 nats, respectively.
These are separate, unnormalized complete-answer endpoints; their candidate
lengths can differ. The larger negative-stratum margin shift and increased
negative-stratum reports are compatible with a general reporting bias rather
than established selectivity. They do not identify a unique causal mechanism.

The result supports the narrow statement that this fixed SVD-derived update can
influence reporting without an evaluation donor. It does not validate a clean
lamp concept, prove useful intervention specificity, or test vocabulary-linked
J-Space directions. Future work should test selective directions and counterbalanced
tasks with disjoint fitting/evaluation data and an explicit exposure policy.

## Numerical audit and preservation

The independent saved-artifact audit rebuilt prepared inputs, scoped positions,
seeded directions, actual BF16 rows, source/config hashes and norm targets;
redecoded generated token IDs; verified answer-token likelihood sums and margins;
and checked engineering identities and protected positions. It performed no
new model inference. All 128 scientific edits replayed; all 2,856 checked hook
calls respected the fixed scope and norm checks.

Maximum relative norm mismatch was **3.8375e-7**, below the unchanged 0.001
tolerance. Actual applied norms ranged 1,889.69–2,041.10 across prepared image
sizes. The intended shared-direction broadcast is rank 1; the realized BF16
difference has rank 864–1,008 because quantization depends on the underlying
native rows. Its rounding residual was 0.217–0.266% of applied norm. No claim of
exact rank 1 for the realized quantized matrix is made. Parity remained at 1e-5;
no tolerance, seed, prompt or cohort was changed to obtain completion.

The first local CPU audit used an incorrect cache location and stopped before
replay. Explicitly setting the existing pinned `HF_HOME` resolved it; both logs
are preserved privately. No GPU cell was rerun. The public aggregate adds the
approved exposure context to the original audited numerical output, records its
source SHA256, and preserves every metric exactly. Figures use actual audited
data and were visually inspected.

The **1,025,626,052-byte** private archive has SHA256
`0ffc52e7612687d6ce47fee016892db418feb190095dda7861568d7ba06a5274`.
The active/private/hidden cloud copy and downloaded local bytes were verified
using SHA256 and the cloud SHA512 before teardown. Raw photos, photo identities,
generated answers, tokens, states and credentials are not exported here.

## Runtime, resources and cleanup

The worker job including setup took **611.64 seconds (10.19 minutes)**; the
bounded runner took **535.27 seconds (8.92 minutes)**. Hardware was one full
NVIDIA H100 with 99,981,918,208 bytes VRAM, native BF16, PyTorch 2.14.0+cu126,
CUDA 12.6 and Python 3.11.18. No Jacobian/SVD fitting or model training occurred.

The reservation was 11:30 AM–12:30 PM Central on October 30, capped at one hour
and four GPU-VM SUs. All owned compute resources were independently verified
released by **11:47:39 AM Central**: instance, 100 GiB boot volume, lease, security
group and temporary credential. Verified private backups remain. Actual billing
was not reconciled; four SUs is the authorization ceiling, not a claimed invoice.

The 374-image final test split and historical A1–A6/progress-report files remain
unchanged. No results have been pushed or published. Preparation validation
remains 490 passed CPU tests, Ruff, and strict mypy on 66 files; actual H100
engineering and independent saved-data replay add the execution evidence above.

## Reproduce the saved-data report locally

Use the preserved private archive and existing pinned cache, with a new output
directory. This command loads no model weights and performs no new inference:

```sh
A7_PRIVATE=/Users/muneebhoda/.local/share/vlm-jspace/experiment-a7-h100-20261030-attempt01
HF_HOME=/Users/muneebhoda/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 venv/bin/python -m vlm_jspace.reusable_report \
  --run "$A7_PRIVATE/preserved/private-results/run-01" \
  --dataset-root /Users/muneebhoda/Datasets/CarDD \
  --output /private/tmp/a7-report-replay
```

The numerical aggregate is preserved privately in `report-01`; the public export
adds the approved exposure amendment without changing any audited measurement.
[Paired transitions](paired-transitions.json) record supplementary descriptive
label-instance accounting from the same saved cells, with no method selection.
