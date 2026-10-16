# Experiment A2: implementation and execution status

The earlier-prefix extension is implemented on a new branch from merged PR #38.
**Scientific GPU execution has not started. No A2 behavioral result is claimed.**
The [versioned protocol](../../docs/experiment-a2-v1-a100.md) and
[config](../../configs/experiment-a2-v1-a100.json) freeze blocks 0/7/11/19, original
prefix scope, model/data provenance, cohorts, selection rule and resource bounds.

The original private archive and all **40 native-state files** passed SHA256
reverification. The private predecessor source freezes the 16 exposed development
pairs from 13 images and 71 known prior screening/engineering image exclusions.
Baseline eligibility will be rechecked, and up to 200 new training photographs
will be screened to recruit 24 qualifying replication photographs before new
scientific patch outcomes. Below 12 qualifying replication images, execution
must stop for a revised plan.

CPU validation: **280 tests passed in Linux CI in 21.42 seconds**, including image-based
selection, complete two-prompt recruitment, bounded shortfall, unselected/generated
position preservation, actual block changes, immutable resume compatibility,
token-boundary score partitioning, image-weighted medians and incomplete/invalid
measurement reporting. The full orchestration test verifies cohort freeze before
patching and replication of only the selected early site plus block 19.
[CI evidence](cpu-validation-2026-10-16.json) also records passed Ruff lint/format,
strict mypy, tracked-file policy and offline CLI smoke checks. No dependency
lock change was needed. CPU tests do not establish trained-7B behavior or CUDA
numerical parity.

Current authenticated capacity inspection found one CHI@UC A100 PCIe host without
a four-hour calendar conflict. The site reserves complete four-GPU hosts; explicit
approval is requested under the A2 resource boundary before booking, with one
visible full 80 GB A100 and one execution queue. KVM@TACC lists H100 GPU flavors,
not A100 flavors. No A2 compute reservation or instance has been created.

Existing scientific artifacts, private volumes, collaborators' work, the demo,
slides and the 374-image frozen test set are preserved. Private predecessor
records, photographs, states, masks, individual outputs and cloud credentials
remain outside Git. A subsequent generated-position experiment is not authorized
by A2 and will not run automatically.
