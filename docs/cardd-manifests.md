# CarDD research manifests

`data/manifest.py` combines the strict COCO records from `data/cardd.py` with the
decoded-byte identities from `data/audit.py`. The result is deterministic for a
fixed seed and contains only relative image paths. Real manifests remain private
and must be written outside a Git worktree.

Each image record carries its split-scoped identity, official role, labels, region
annotation IDs, original dimensions, annotation and image SHA-256 values,
eligibility reasons, and an original-image group derived from exact content. Exact
cross-split groups are retained in the source manifest but excluded from every
research subset. Perceptual-hash candidates remain warnings and do not change
eligibility.

## Subset policy

- Train supplies a six-image engineering smoke set, a disjoint 30-image
  exploratory pilot, and the remaining concept-discovery records. Greedy class
  coverage breaks ties with a stable hash of the seed and scoped identity.
- Validation is reserved for tuning. Test is reserved for final/confirmatory
  evaluation. No model result is used to select any record.
- One exact-content group cannot cross subset assignments. Future crops,
  perturbations, and other derivatives must inherit that group ID.
- The exploratory pilot is a debugging/discovery sample, not representative final
  accuracy.

The manifest also contains per-split class counts, the full eligible-label
co-occurrence matrix, single- versus multi-damage counts, exclusion counts,
deterministic class-present/class-absent matches, and per-subset class coverage.

## Authorized local audit

The fixed-seed manifest audit produced the following safe aggregate counts. All
4,000 images were eligible; there were no exclusion reasons in this authorized
copy.

| Split | Images | Single damage | Multi damage | Dent | Scratch | Crack | Glass shatter | Lamp broken | Tire flat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 2,816 | 1,732 | 1,084 | 1,242 | 1,507 | 434 | 469 | 489 | 219 |
| Validation | 810 | 504 | 306 | 352 | 431 | 122 | 134 | 139 | 59 |
| Test | 374 | 234 | 140 | 157 | 183 | 48 | 71 | 65 | 31 |

Counts overlap because each image retains every damage label. For example, the
private co-occurrence matrix records 648 eligible train images with both dent and
scratch; downstream work must not attribute every scratch-associated signal to
scratch alone.

The private artifact is about 3.4 MB and has manifest SHA-256
`22c6b6d045170bbbcc82a9b25f72a213aa578bfd65decd78946af4f76a87b6e1`.
It contains no image bytes and was not added to Git. Building it, including the
full image audit, took about 53 seconds with roughly 216 MiB maximum resident
memory on the local corpus.

## Fit-corpus and resize boundaries

Lens fitting uses a separate content-hash-only manifest for an independently
chosen generic corpus. The constructor rejects CarDD scoped IDs and any exact
CarDD image hash. It stores no corpus text, image, or caption. Semantic independence
still requires protocol review; hashes cannot prove that an arbitrary text sample
was not derived from a CarDD caption.

No resize target is invented at the dataset layer. When a later model processor
chooses one, `ResizeTransform` records original/resized dimensions, independent x/y
scales, bicubic image interpolation, and nearest-neighbor mask interpolation.
Bounding boxes and polygon coordinates can be transformed and restored without
mutating the original region records.
