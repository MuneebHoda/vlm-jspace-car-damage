# A6 J-Space follow-up — full dictionary built; comparison running

The H100 run constructed all four full 3,584-by-3,584 context matrices, passed
the probe replay check, built the full token dictionary, and started the frozen
290-slot comparison. Independent CPU dictionary verification and behavioral
reporting are pending; no completed-study or recovery result is claimed yet.
See [execution status](execution-status.json).

Producer `80e03972bd57f545c80d81b65965bb0d1d5dc440` passes 457 CPU tests and Linux
CI. It fixes deterministic replay and a fit-metadata/checksum filename collision.
The [first](attempt-01.json) and [second](attempt-02.json) unsuccessful attempts
are preserved with verified archives and independent cleanup. All attempts share
the original four-hour / 16-SU ceiling, 45-minute cumulative full-fitting allowance,
and October 23 22:44 UTC resource deadline.

The [protocol](../../docs/experiment-a6-jspace-v1-h100.md) and
[config](../../configs/experiment-a6-jspace-v1-h100.json) freeze the new run.
Original [A6 results](../experiment-a6-v1-h100/README.md) and their 20-minute cap
are preserved. This branch starts at A6 `d66e402` / draft PR #43, which in turn
depends on unmerged A5 / PR #42. Do not merge automatically.

One full H100, one queue, at most four hours / 16 SUs and an owned 150 GiB disk;
science stops 45 minutes before lease end. The user authorized this follow-up on
October 23, 2026. Prior A5/A6 resources were independently checked absent before
new staging. Private records, numerical tensors, coefficients and individual
answers stay outside Git.

Full means all 3,584 rows across the same four clean fitting contexts, not a
corpus-wide guarantee of interpretability. The existing eight-photo / ten-pair
cohort is reused after its parent outcomes were known; this is not a new blind
confirmation. No new screening, frozen-test access or A7 execution is planned.
