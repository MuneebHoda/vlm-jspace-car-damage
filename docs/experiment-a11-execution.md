# A11 implementation and scheduled execution

Status on 2026-11-20: **implemented, CPU-tested, frozen, and scheduled; no A11
engineering or scientific GPU inference has occurred.** All future findings are
exploratory. The design remains the [reviewed A11 plan](experiment-a11-spatial-selectivity-plan.md).

Chameleon accepted one full H100 for **Friday, November 20, 8:23–9:23 PM Pacific**
(November 21, 04:23–05:23 UTC). Lease:
`93900f18-eaa1-4296-8da9-b1cbc7f3f1e8`. The authorization ceiling is **one GPU,
one hour, four service units**, with no extension or replacement launch. The
[official rate](https://www.chameleoncloud.org/learn/frequently-asked-questions/)
was checked on November 20: `g1.h100.pci.1` costs four SUs/hour; reservations are
charged even while unused. This is a ceiling, not a reconciled invoice.

The A11 launcher is installed as `org.vlm-jspace.a11-20261120`, with preflight at
8:13 PM Pacific and launch after the lease becomes active at 8:23 PM. A finite
keep-awake job is installed. **Keep the Mac plugged in, awake with its lid open,
logged in, and online through 9:40 PM Pacific.** The launcher depends on this Mac;
it is not a cloud-hosted scheduler. A10's 4:07–8:07 PM lease and all its launch
jobs remain unchanged. Its 82 scientific and 21 execution freeze hashes verify.

## Implemented and verified

- Exact A7 prototype, cohort and exposure validator passed locally without
  photographs or model weights. The original preparation archive's eight files
  and manifest hashes verify. The existing private preparation and TRAIN images
  on Chameleon are active, hidden, and hash-bound. No raw archive was downloaded.
- Six conditions, fixed A7 magnitude per token, exact equal-shape regions,
  deterministic negative controls, actual BF16 matching and unavailable-case
  retention are implemented in `spatial_steering.py`.
- `spatial_steering_run.py` freezes all 16 scientific and two engineering photo
  geometries before loading model weights. Its TRAIN-only preparation and bounded
  runner preserve immutable assessments, failed matches and exact source lineage.
- `spatial_steering_report.py` implements all-arm overlaps, separate positive and
  negative strata, paired photo-bootstrap comparisons, label changes, joint
  collateral outcomes, actual scaling/norm summaries, missing-data bounds and a
  comparative figure. Independent CPU replay checks saved inputs, BF16 sources,
  rounding, norms, hook traces and saved-answer accounting. Spatial processor
  alignment and tokenizer decoding remain explicit preparation/runtime checks.
- **229 distinct CPU tests passed**, including 116 new A11 tests and relevant
  existing A7/A5/transport regressions. Lint, formatting and strict type checking
  of all five new source modules/scripts passed. Synthetic runtime tests exercised
  36 engineering work units, all 192 scientific cells, resume/failure behavior,
  scope/parity and private-export boundaries. These are engineering tests, not
  scientific measurements.

The final formatting pass changed two files without changing their Python ASTs.
Their 14 runner tests passed again. Source revision 1's records and cloud code
archive were preserved; revision 2 is staged for this same reservation. The final
clean producer commit is `20fc76280a732770532d9ea0da2991800b81841c` on an isolated
`research/experiment-a11-spatial-selectivity` snapshot. It has **not been pushed**.
The original working checkout and unrelated work were preserved.

The [source freeze](../results/experiment-a11-spatial-selectivity-v1/source-freeze.json)
binds 115 files; its SHA256 is
`ca077289fb6fbe21c168ee036ca4213bd482ddb83e5cd3ff30b15f7680882d73`.
The packaged clean checkout and all 78 runtime source modules were checked.
Private scheduling state is under
`~/.local/share/vlm-jspace/experiment-a11-20261120`, separate from all A10 state.

## Workload, gates and resource estimate

There are **192 scientific assessments**: 16 original A7 TRAIN photographs × two
frozen prompts × six conditions. The separate engineering pilot contains 24
study-arm assessments, eight zero/native-copy assessments and four numerical
identity checks: **36 engineering units**, or **228 total work units / 224 full
assessments**. No scientific inference starts unless its engineering gate passes.
Parity tolerance remains `1e-5`, BF16 relative norm tolerance `0.001`.

Historical A7 measurements on the same full H100 were 535.27 seconds for its runner
and 611.64 seconds including setup, for 192 scientific and 18 engineering units.
A11's conservative initial forecast is **2,925 seconds (48m45s)**:
`228 × max(5, measured pilot seconds/unit) × 1.25 + 1,500`.
This is not an A11 measurement or a completion guarantee. Admission uses the real
pilot rate and remaining reservation time; no automatic extension is permitted.

The VM has one full H100, 48 vCPUs, 250,000 MB RAM and an owned 200-GiB boot volume.
Input sizes are 131,555 bytes for the preserved preparation bundle, 2,116,116,976
bytes for the original TRAIN archive, and about 73 MB for the clean source package.
Unpacked TRAIN, pinned model/dependency caches and outputs need additional space.
Transport/extraction/preservation retain the existing 16-GiB free-space reserve;
the scientific runner additionally checks projected remaining output growth from
the pilot with 25% margin and its unchanged minimum 2-GiB free-space floor.

Setup and inference stop 15 minutes before lease expiry. CPU-only saved-data audit
uses the remaining period until five minutes before expiry; private publication
ends before the hard stop. The guest has finite stop/poweroff timers. Cleanup
requires verified private preservation; an unpreserved owned disk is retained for
recovery rather than deleted. No final-test files, dictionary fitting, neuron work,
K changes or scientific layer search are included.

## Commands and result delivery

The installed launcher runs this exact local command. Before the preflight window
it reports `waiting` and launches no resources:

```sh
PYTHONDONTWRITEBYTECODE=1 \
  /Users/muneebhoda/.local/share/vlm-jspace/chameleon-client/bin/python \
  scripts/chameleon_a11.py supervise
```

On the owned Chameleon worker, after verified input recovery, offline preparation
and creation of the source-bound approval, the scientific entry point is:

```sh
cd /srv/a11/code/source
HF_HOME=/srv/a11/model-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /srv/a11/environment/bin/python -m vlm_jspace.spatial_steering_run run \
  --config configs/experiment-a11-spatial-selectivity-v1.json \
  --prepared /srv/a11/derived/prepared \
  --resource-approval /srv/a11/derived/resource-approval.json \
  --dataset-root /srv/a11/parents/train \
  --output /srv/a11/derived/a11-run \
  --reservation-ends-at 2026-11-21T05:23:00+00:00
```

The source module path is explicitly supplied by the worker. Private records,
activations, raw answers and CarDD files stay on Chameleon. Verified raw output is
preserved there before analysis; an audited private copy is preserved before
aggregate export and owned-resource cleanup. Only these six approved files can be
collected into `results/experiment-a11-spatial-selectivity-v1/completed/`:
`aggregate.json`, `reproducibility.json`, `independent-audit.json`, `report.md`,
`comparative.png`, and `comparative.svg`.

The report and figure are implemented but **await actual GPU measurements**.
Remaining real-data checks are checkpoint/processor compatibility, actual geometry
availability, GPU pilot/parity, scientific inference, independent saved-data replay,
publication and teardown. Failed/null outcomes will be retained and reported.
