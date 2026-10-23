# Experiment A4 — implementation and resource proposal

**Not run on a GPU. No A4 lease or instance has been created.**

The prospective [protocol](../../docs/experiment-a4-v1-a100.md) and
[config](../../configs/experiment-a4-v1-a100.json) fix block 0, nine native scopes,
two magnitude diagnostics, a 24-photo target and a 200-photo screening cap.
The private exposure source excludes all 240 previously used A1–A3 training photos.

[CPU validation](cpu-validation-2026-10-22.json): **356 tests passed**, including
37 new A4 checks, with formatting/lint, strict mypy and offline CLI smoke.
The complete 86-cell gate is exercised with synthetic CPU machinery; the real
pinned 7B/A100 gate remains mandatory.

The CPU implementation includes the runner, immutable/resumable cells, engineering
gates, native-state reconstruction audit, paired/rescue tables and separate
recovery/collateral/score figures. Synthetic report fixtures are validation data,
not A4 scientific evidence, and remain outside the versioned results folder.

[Resource proposal](resource-proposal.json): one four-A10080GB CHI@UC host for up
to four hours, one visible GPU and one queue; at most 16 physical GPU capacity-hours.
At the published 16-SU/hour host rate, the four-hour reservation can consume
64 project service units. Remaining quota and capacity need checking.
The worst-case planning forecast uses 1,712 post-gate cell equivalents with 25%
buffer, plus the 86-cell engineering gate and setup/preservation. An actual A4 GPU
benchmark and explicit new-lease authorization are required before execution.
