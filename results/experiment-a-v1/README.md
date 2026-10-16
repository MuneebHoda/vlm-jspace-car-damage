# Experiment A v1 — implementation and execution status

**The H100 pilot has not run. There are no new restoration results.** The new
implementation and versioned [protocol](../../docs/experiment-a-v1.md) are ready
for hardware validation. The October 2 predecessor remains immutable.

On October 15, 2026, authenticated Chameleon queries found two H100 nodes at TACC.
Immediate four-, two-, and one-hour reservation requests each failed with
“Not enough resources available.” Both nodes have existing allocations extending
past the current date, with the earlier current allocation ending October 21 at
10:41 AM Central. This is not a guarantee of subsequent availability. UC was
authenticated and exposed no H100 nodes to this project. The safe
[capacity audit](capacity-audit.json) records these observations. No lease or
instance was created during those initial checks. No test image was evaluated.

The subsequent **KVM@TACC retry** authenticated to the correct project and found
the full single-GPU flavor `g1.h100.pci.1`. A direct launch request entered ERROR
immediately with “No valid host was found”; it never booted and was removed.
The reservation-backed workflow used by this project's October study was then
tested explicitly: four-, two-, and one-hour `flavor:instance` reservations each
failed with **“Not enough hosts available.”** The accessible allocation records
also showed no useful immediate H100 window. Listing a flavor is not evidence of
available launch capacity.

The failed request and its outbound-only security group were removed. No new
volume or running instance remains, and all three pre-existing private volumes
are unchanged. The clean producer bundle and authorized training-only dataset
archive are staged as private Chameleon artifacts, with their SHA256 values and
combined 2,134,791,402-byte size recorded in the capacity audit. No public SSH
service or demo was exposed. **GPU execution remains 0 seconds; the numerical
H100 gate and scientific pilot have not run.** Authentication is no longer the
blocker; an available full-H100 reservation is required.

## Completed verification

| Check | Actual outcome |
|---|---|
| Locked CPU/dev/lens/demo dependency installation | Passed; dependency lock unchanged |
| Full CPU suite | **257 passed in 10.81 seconds** |
| Ruff formatting and lint | Passed; 103 Python files formatted consistently |
| Strict mypy | Passed; 45 source files |
| Locked dependency consistency | Passed; 126 resolved packages |
| Run/report CLI help | Passed without loading a model |
| Native FP32/BF16 synthetic replacement | Exact state equality; no-op/zero parity; absolute indices persist |
| Official tiny Qwen architecture, random weights | Exact final-block clean next-token logits; complete-answer scores match direct causal scoring; cache-free generation parity |
| Pinned real 7B processor on one authorized training photograph and its polygon-masked pair | Alignment passed: 957 prefix tokens, 864 image tokens, grid `[1,48,72]`, merger size 2 |
| Real pinned 7B H100 numerical gate | **Not run** |
| H100 23-cell benchmark and runtime forecast | **Not run; cost unmeasured** |
| Baseline eligibility screening and scientific pilot | **Not run** |

CPU tests use synthetic fixtures and random tiny-model weights, not trained 7B
behavior. The additional processor check used the established preprocessing and
no model weights/inference. Local pytest used an absolute `PYTHONPATH=src` because
this host did not load the editable installation's `.pth` path in subprocesses.
No source/dependency change was made to work around that host behavior.

## Research coverage

| Zero-based block | Pre-generation | Final user text | All image tokens | Full prefix |
|---|---|---|---|---|
| 19 | Untested | Untested | Untested | Untested |
| 22 | Untested | Untested | Untested | Untested |
| 26 | Untested | Untested | Untested | Untested |
| 27, final | Untested | Not planned in v1 | Not planned in v1 | Not planned in v1 |

“Untested” is not a negative outcome. No behavioral heatmap can be produced until
measurements exist. The report generator is tested on synthetic data and will
export PNG/SVG figures, pair/image denominators, image-averaged score gains and
explicit failed/untested conditions from a private run.

## What changed and what remains

Reused the existing runtime, processor, position mapping, hook contract, polygon
rasterization and scoring tensor audit. Extended them in separate modules with
configurable absolute-prefix restoration, native-state verification, paired
multilabel answer scoring, immutable resumable cells and measured admission gates.
The study does not touch presentation/demo work or decompose J-Space components.

Obtain an available H100 through the authorized Chameleon project or identify an
existing eligible private instance. Verify the complete pinned checkpoint,
authorized dataset, CUDA and free memory/disk; then run the 23-cell numerical gate
and benchmark. Proceed to Stage A only if its measured 25%-buffered forecast fits
the smaller of four hours and the actual reservation deadline. Follow the staged
position/confirmation rules without changing selection after seeing patch results.

Until that work completes, the scientific question remains unanswered. The earlier
layer-22 null result remains evidence about one tested coordinate, and no J-Space
restoration or wider impossibility claim follows from this implementation.
