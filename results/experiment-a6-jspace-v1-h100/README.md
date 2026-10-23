# A6 J-Space follow-up — deterministic retry preparation

The first H100 attempt passed the 70-cell / 44-identity numerical gate and saved
all four full 3,584-by-3,584 context matrices, but failed the independent probe
replay check. It did not construct validated dictionaries or execute behavioral
conditions. Its complete private archive is verified and compute/credential
cleanup was independently confirmed. See [execution status](execution-status.json).

A retry enables deterministic gradient algorithms and saves immediate repeated
probes before the full fit. The absolute 1e-6 verification tolerance is unchanged.
Both attempts share the original four-hour / 16-SU ceiling and October 23
22:44 UTC resource deadline; this is not a fresh four-hour allocation.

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
