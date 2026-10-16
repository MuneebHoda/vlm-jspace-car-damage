# Experiment A2: implementation and execution status

The earlier-prefix extension is implemented on a new branch from merged PR #38.
**The real 7B numerical gate passed; baseline recheck and fresh recruitment are running.
No A2 behavioral result is claimed yet.**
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

The user explicitly approved a fresh four-A100 host reservation for up to four
hours on October 16. CHI@UC accepted **17:27-21:27 UTC (12:27-4:27 p.m. Central)**.
Only one full 80 GB A100 is exposed to the single execution queue. The new private host is active.
The [21-cell A2 engineering gate](engineering-2026-10-16.json) passed with exact
generated tokens and **zero answer-LL/next-logit error in all 14 identity controls**,
including masked-to-masked copying at 0/7/11/19. The final-block clean-next-logit
error is zero. The measured benchmark averaged **4.15398 seconds per cell**, at
**15.63 GiB peak VRAM**. These are numerical checks, not behavioral findings. The immutable
GPU producer is `67f1abe1f266b21a474b0050daed3426c67f51c9`. Source and verified
predecessor material are backed up privately; no public services are provisioned.

Existing scientific artifacts, private volumes, collaborators' work, the demo,
slides and the 374-image frozen test set are preserved. Private predecessor
records, photographs, states, masks, individual outputs and cloud credentials
remain outside Git. A subsequent generated-position experiment is not authorized
by A2 and will not run automatically.
