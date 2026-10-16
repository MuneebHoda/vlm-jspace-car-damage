# Experiment A v1: A100 hardware amendment

The user authorized this separately labeled A100 pilot on October 16, 2026 after
H100 reservations failed. It uses `configs/experiment-a-v1-a100.json` and study ID
`experiment-a-restoration-sites-v1-a100`. The original H100 config remains frozen.

The amendment changes the GPU requirement to **one visible full 80 GB A100 with
native BF16**. CHI@UC reserves a complete four-A100 host; only device 0 is exposed
to the single experiment queue. No distributed execution is used. The reservation
is at most four hours, including boot/setup; the experiment stops earlier to allow
private artifact preservation. Existing data, volumes and predecessor results
are preserved. No floating IP, public demo or public SSH service is provisioned.

All scientific settings in [v1](experiment-a-v1.md) remain unchanged: pinned
Qwen2.5-VL-7B weights and processor, BF16, training-only seed-17 selection, masks,
prompts, 16 target pilot pairs, up to eight independent confirmation pairs,
multilabel scoring, layer/scope search, exact-state controls and 1e-5 numerical
tolerances. No quantization or CPU offload is introduced.

Rerun clean/masked baselines and all 23 engineering cells on this A100. Its own
measured runtime and peak memory determine admission with the 25% buffer, 2 GiB
disk reserve and actual reservation deadline. Numerical failure stops scientific
interpretation; the hardware change does not justify relaxing tolerances.

Keep A100 artifacts and aggregates separate from H100 evidence. Report the
actual hardware, code/config/model/data hashes and every exclusion. Baseline
answers and floating-point scores are not assumed identical across GPU families.
The causal question is unchanged, but any later H100 replication is a new run.

Use the existing runner with the amended config:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src" python -m vlm_jspace.restoration_sites_run \
  --config configs/experiment-a-v1-a100.json \
  --dataset-root "$CARDD_ROOT" --output "$PRIVATE_A100_RUN" \
  --reservation-ends-at "$ACTUAL_A100_EXECUTION_DEADLINE"
```
