# Reproducibility and provenance

Every experiment must preserve this chain:

```text
experiment -> normalized configuration -> code/dependencies -> model/lens/data -> result
```

If any link is missing, a plausible output is not independently reproducible. The
file-based run store keeps the chain inspectable without operating a tracking
service.

## Run directory

Each run receives a collision-safe directory under the ignored artifact root:

```text
runs/<run-id>/
  manifest.json
  metrics.json
  predictions.jsonl  # when applicable
  readouts.jsonl     # when applicable
  resume.json        # when applicable
  ...local tensors   # ignored; never assumed shareable
```

`manifest.json` begins as `running` and is atomically replaced when the run becomes
`completed`, `failed`, or `interrupted`. Terminal manifests cannot be changed
through `RunStore`. Explicit restoration resume can reopen a failed or interrupted
run while retaining its partial artifacts; a completed run cannot be reopened.
Existing run IDs are never overwritten.

## Manifest fields

- Schema version, run ID, parent run IDs, run kind, UTC creation/update times, and
  status identify the run and its lifecycle.
- The recorded command and canonical configuration hash identify what was asked.
  Normalization sorts JSON keys and omits machine-local dataset, cache, and output
  paths. Seeds and scientific settings remain part of the hash.
- Git commit plus dirty state identifies the code. A commit alone is insufficient:
  local tracked or untracked changes can alter execution.
- The `uv.lock` SHA-256 identifies resolved dependencies.
- Resource fields identify model, tokenizer, processor, lens, J-Space dictionary,
  and dataset inputs. JSON `null` means unknown or not applicable; synthetic runs
  must not invent these identities.
- Execution fields record seed, dtype, backend, device, layers, and positions when
  they were actually used.
- Lens-fit metadata records corpus/sample IDs, source/target reductions, and
  checkpoint hashes when applicable.
- A compatibility override must state a reason. Diagnostics for failed or
  interrupted runs are redacted before storage.

The tracked fixture at `tests/fixtures/synthetic/run-manifest.json` is an invented
schema example, not an experiment result.

## Stable hashes and atomic writes

Canonical JSON uses sorted keys and compact separators, so irrelevant mapping
order does not change the SHA-256. Meaningful setting changes do. Machine-specific
absolute storage paths are excluded because moving the same experiment between
machines should not change its identity.

Writers create a temporary file in the destination directory, flush and `fsync`
it, then atomically replace the destination. A crash before replacement leaves the
previous complete JSON file, not a valid-looking partial manifest.

## Artifact compatibility

Equal tensor shapes do not establish compatibility. Model and tokenizer revisions,
processor behavior, hook location, layer and position policy, target normalization,
lens protocol, and dictionary hash can change the meaning of every coordinate.
`check_compatibility` rejects any mismatch unless the caller supplies a documented
override reason that can be stored with the run.

## Sensitive and shareable outputs

Licensed images, annotations, model weights, raw activations/tensors, local paths,
credentials, signed URLs, and private diagnostics stay local. Concise manifests,
aggregate metrics, and reviewed figures may be shared only when their licenses and
privacy permit it. The tracked-file check rejects common local-artifact roots,
credential filenames, tensor formats, and files over 10 MiB.

## Determinism

Record seeds, deterministic decoding settings, software versions, dtype, backend,
and device. Deterministic decoding does not promise bit-identical values across
hardware, kernels, library versions, or reduced-precision backends. Numerical tests
must state tolerances instead of assuming exact equality.

## CPU CI boundary

Ordinary pushes and pull requests explicitly select the locked `cpu` dependency
profile for Python 3.11, enforce the tracked-file policy, check
formatting/lint/types, run the synthetic CPU tests, and create one offline
synthetic run. CI receives read-only repository permission and no project secrets.

The CPU suite exercises the synthetic J-Lens contract, Qwen position maps, and
Qwen hook lifecycle without network access. The opt-in SmolLM2 reproduction is
recorded in `results/jlens-text-reference.json`; the opt-in Qwen MPS engineering
check is recorded in `results/qwen-adapter-integration.json`. CI redownloads or
runs neither checkpoint. CUDA, CarDD, authenticated downloads, and provider
credentials are not exercised by CPU CI. The October 2 research queue separately
records real H100 correctness and throughput checks, pinned 7B model/processor
identity, full-validation captures, and nested WikiText lens fits in private run
manifests. Those GPU measurements are not inferred from the synthetic tests.
