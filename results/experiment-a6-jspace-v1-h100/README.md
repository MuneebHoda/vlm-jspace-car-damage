# A6 J-Space follow-up — authorized, GPU execution pending

This separate follow-up constructs the full-width block-0-to27 transport and its
vocabulary dictionary under a **45-minute fitting cap**, then repeats the fixed
A6 comparison. No completed fit or new generated outcome is claimed yet.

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
