# CarDD annotation boundary

The authorized release uses three COCO-style annotation files beneath
`CarDD_COCO/annotations`, paired with the official `train2017`, `val2017`, and
`test2017` image directories. Raw COCO image and annotation IDs are scoped to one
annotation file; package identities therefore include the split.

Category meaning is resolved from each file's category records, never from an
assumed numeric order. A valid file contains exactly the six CarDD names: dent,
scratch, crack, glass shatter, lamp broken, and tire flat. Token or prompt concept
mappings are a separate research object and must not change these source labels.

`load_cardd_split` validates category/image/annotation identity and references,
safe relative image paths, positive declared image dimensions, finite in-bounds
bounding boxes, positive areas, polygon masks, and crowd flags. Every instance is
preserved as a region. Image-level labels are a deduplicated view, so two scratch
instances yield one `scratch` label and two regions.

An image with no damage annotation is retained with an empty label set and the
explicit exclusion reason `no_damage_annotations`; it is not relabeled as a
healthy car. Image decoding, dimension checks, content identity, and split-integrity
diagnostics are documented in [CarDD image and split integrity](cardd-integrity.md).
Private manifests, deterministic research subsets, eligibility summaries, and
reversible resize metadata are documented in
[CarDD research manifests](cardd-manifests.md); none are inferred by this loader.
