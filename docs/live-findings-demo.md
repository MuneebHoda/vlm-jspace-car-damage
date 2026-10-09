# Saved research demo

The existing consolidated workbench now opens in **Present**, a three-question story: read omitted damage information, hide the damaged region, and restore an internal component. **Explore** retains the detailed research viewers. Every screen identifies this as a saved experiment replay; the daily launcher never starts a model.

## Open it

In this follow-up checkout, run `./demo`, or double-click **Start Demo.command**. The launcher uses the existing private site and login in the sibling Chicago Capstone Deliverables folder. Private Explore requires that login. Leave Terminal open while presenting; press Ctrl+C to stop the local server.

Use `./demo --aggregate-only` for the portable presentation. You can also double-click the existing `2026-10-02-unified/site/index.html`. It contains the presentation, saved metrics, exact prompts and measurement details in one file and works offline. Photographs and full research inspectors require the authenticated local server. Missing site or login files fall back to the same presentation with bundled safe aggregates.

For another authorized artifact location, use `./demo --site /path/to/site --auth-file /private/login.json`. Discovery is limited to the supplied paths and known sibling project locations. The login stays outside the web root with permissions 0600. No GPU, weights, downloads, remote host, SSH tunnel or internet connection is needed.

## Present

Press **Start demo**. Reveal each saved result, keep its comparison visible, then use **Next**. **Finish** ends with a conclusion. **Start again** resets the reveals and notes. Deep links are `#demo/read`, `#demo/hide` and `#demo/restore`; browser Back preserves the recorded condition. Arrow keys navigate when focus is outside an interactive control. Presenter notes are off by default.

The [three-minute script](presenter-script.md) gives the words and clicks. The [QA report](presentation-qa.md) records the actual tests and three screenshots.

The default screens show labeled schematics and cohort summaries. Optional recorded cases are separately identified and available only through the private launcher. The case selector follows frozen evidence order and compatible completed records; restoration additionally requires baseline-defined recovery eligibility. It does not select for a favorable intervention outcome. Per-photograph probe scores are not saved and remain **Not measured**.

## Explore

The existing tools remain grouped under the saved 7B study, separate earlier experiments, and presentation material:

| View | Saved evidence |
|---|---|
| Study overview | Research scope and measured findings |
| Image assessment | Original saved image records; no live inference in this launch path |
| Saved measurements | Original predictions, perturbations, layer records and aggregate readouts |
| Readability | Supervised readers, omitted-label comparisons, blank and permuted controls |
| Sparse structure | Vocabulary decompositions, coefficients and reconstruction diagnostics |
| Region grounding | Frozen validation cases, masks, controls and recorded outcomes |
| Restoration | All frozen lamp cases and planned arms, including exclusions |
| 3B steering replay | Earlier 3B runs, including not-run records |
| Restoration pilot | Earlier 3B study and its original selectors |
| Text J-Lens reference | Five CPU text-model reproductions with separate provenance |
| Figures & briefing | Original and follow-up figures, briefing and aggregate downloads |

The 3B, 7B and text studies retain separate models, cohorts and sources. Do not pool them. Scientific artifacts remain unchanged. The prior standalone compiled exports were removed on October 9; the consolidated bundle retains their recorded viewers.

## Refresh this bundle in place

The presentation updater checks the existing hash catalog before replacing the entry page, shared style and presentation metadata. It preserves every recorded scientific asset and rejects unaccounted local changes. The supplied report directory contains the canonical omitted-lamp comparator, matched region-cohort audit and restoration-arm audit.

```bash
PYTHONPATH=src python3 -m vlm_jspace.unified_demo \
  --refresh-site /private/existing-unified-site \
  --presentation-reports results/h100-followup-2026-10-02
```

Photographs, image-level records, login files and the compiled private bundle stay outside Git. Missing or incompatible optional measurements say **Not measured**. No new uncertainty estimates are generated from aggregates.

The existing stdlib server still requires authentication for the entry page and every asset, refuses directory listings and secret files, and rejects symlinks escaping the site. Public hosting and sharing have not been changed. The optional historical live assessment proxy remains available in the server implementation, but `./demo` does not enable it.
