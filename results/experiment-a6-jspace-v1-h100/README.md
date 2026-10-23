# A6 J-Space follow-up — full fit passed; persistence fix ready

The deterministic H100 attempt completed all four full context matrices in
10.52 minutes. Immediate and averaged full/probe replays both matched exactly
(maximum error 0). Dictionary construction then stopped on a filename collision:
fit metadata and the matrix checksum sidecar both used `transport.json`. This is
fixed by storing fit metadata as `transport-fit.json`; 457 CPU tests pass,
including actual dictionary build/save/reload coverage. No new behavioral
condition has executed yet. See [execution status](execution-status.json).

A clean retry repeats the same full fit and gates. All attempts share the original
four-hour / 16-SU total ceiling and October 23 22:44 UTC resource deadline.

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
