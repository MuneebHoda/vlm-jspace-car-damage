# CarDD authorization and local import

CarDD is licensed separately from this repository. A project member must obtain
prior consent from the dataset owner before importing it. Permission records,
signatures, personal information, provider locations, and licensed dataset bytes
remain private and are never committed.

The license permits consented statistical and scientific research, requires the
CarDD paper to be cited, and prohibits transferring or distributing any part of
the dataset to third parties without prior authorization. It does not clearly
grant public use of images, annotations, crops, screenshots, cloud storage, or a
public demo. Obtain explicit permission before any such use; code-level import
approval is not a legal interpretation or permission grant.

## Local storage contract

Keep the dataset outside the repository and point `CARDD_ROOT` at the validated
release root:

```bash
export CARDD_ROOT="$HOME/datasets/CarDD"
uv run python -m vlm_jspace --config configs/smoke.toml data
```

Persist the export in the local shell profile when appropriate. Do not put a
personal absolute path in TOML or Git. The check expects the observed official
release boundary containing `CarDD_COCO` and `CarDD_SOD`; it validates layout,
file inventory, and annotation hashes without interpreting labels or regions.
That parsing work belongs to issue #10.

## Import an authorized local copy

The package does not download CarDD. Import an already-authorized local directory,
ZIP, or TAR explicitly:

```bash
uv run python -m vlm_jspace --config configs/smoke.toml data import \
  /path/to/authorized/CarDD_release \
  --authorization-status approved
```

The destination defaults to `CARDD_ROOT`; `--destination` can select another
external location. If the provider supplies an archive digest, pass
`--expected-sha256 HEX_DIGEST`. A hash computed locally is useful for identifying
the same bytes later, but it is not independent proof of authenticity.

Before extraction, the importer rejects malformed archives, absolute or parent
paths, links and special files, path collisions, encrypted members, excessive
member counts, and more than 25 GiB of declared expansion. It copies or extracts
into a same-filesystem staging directory, verifies the observed CarDD layout,
writes `.cardd-import.json`, makes original files read-only, and atomically moves
the completed root into place. The source is not modified.

An existing different destination is never overwritten. A matching import record
allows an idempotent retry. Failed or interrupted attempts leave a redacted
`.<destination>.import-incomplete.json` marker beside the intended destination and
remove staging bytes. Import records and CLI output contain hashes and aggregate
counts, not source URLs or private absolute paths.

## Sharing boundary

Do not commit or attach CarDD archives, images, annotations, crops, permission
forms, signed URLs, or credentials. Keep original licensed files and derived image
material local. Only reviewed aggregate results may be shared, and only when both
the dataset permission and the research protocol allow it.
