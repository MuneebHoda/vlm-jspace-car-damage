# CarDD image and split integrity

`data/audit.py` verifies source image bytes without changing the official dataset.
Pillow is the one runtime dependency because it can fully decode both JPEG and PNG,
detect malformed/truncated data, and report byte-derived dimensions. Each image is
opened in a context manager, decoded, reduced to a tiny in-memory fingerprint, and
closed before the next image.

COCO IDs identify records only within one annotation file. SHA-256 identifies
exact file bytes independently of IDs and filenames. Exact hashes are grouped
within and across official splits; a cross-split group is marked ineligible for
later research decisions but is never moved or deleted automatically.

Near-duplicate diagnostics use a 64-bit difference hash from a 9×8 grayscale
resize. Pairs within six bit changes are warnings, excluding exact SHA-256 matches.
The threshold is a fixed source-integrity heuristic, not a model-performance
choice. Comparison is deterministic and bounded at 10,000 images; at most 1,000
candidate identities are retained while relationship counts cover every match.
Candidate images require human review before being called duplicates.

## Authorized local audit

The read-only September 12, 2026 audit produced:

| Measure | Result |
| --- | ---: |
| Referenced/decoded images | 4,000 / 4,000 |
| Corrupt or unreadable images | 0 |
| COCO-versus-byte dimension mismatches | 0 |
| Exact duplicate groups | 0 |
| Cross-split exact duplicate groups | 0 |
| Perceptual warning candidates | 14 |
| Train/train candidates | 8 |
| Train/validation candidates | 5 |
| Train/test candidates | 1 |

The audit took about 51 seconds and peaked near 165 MiB resident memory on the
local machine. Candidate reporting was not truncated. These counts inspect source
integrity only: no model outputs, prompts, layers, concepts, or interventions were
examined, and official split membership remains unchanged.

No licensed image, annotation, thumbnail, absolute local path, or private
acquisition record is stored in this repository.
