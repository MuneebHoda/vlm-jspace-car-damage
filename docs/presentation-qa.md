# Presentation QA — October 9, 2026

The existing consolidated workbench was updated in place. The portable entry is still `2026-10-02-unified/site/index.html`; private recorded viewers remain in its original asset tree. PR #37 remains open and unmerged. No new model run, training, test-set access, slide edit, remote deployment or sharing change was performed.

## Actual checks

| Check | Observed result |
|---|---|
| Full CPU suite | 281 tests passed; original tests retained |
| Static checks | Ruff format/lint, strict mypy, JavaScript syntax, whitespace and tracked-file policy passed |
| Lock file | Offline lock verification passed; no dependency changes |
| Metric metadata | Exact values, rounding, units, counting units, cohorts, eligibility and source manifests verified against canonical reports |
| Cold browser tour 1 | Existing file opened in fresh Chromium; complete tour visually inspected at 1280×720 |
| Cold browser tour 2 | Independent fresh Chromium context; network disabled before file navigation; complete tour at 1440×900 |
| Navigation | Deep routes, Previous/Next, Finish without wrap, Back/Forward, condition retention, restart and notes reset passed |
| Focus and full screen | Arrow keys ignored focused controls, worked from main; reveal focus retained; full-screen enter/exit passed |
| Browser checks | 26 executable presentation assertions passed; no external requests; missing metrics produced Not measured and an unavailable conclusion |
| Narrow layout | All three steps at 390×844 had no horizontal overflow; vertical scrolling expected |
| Browser zoom | Native Safari Page Menu confirmed 200%; all three steps, comparisons and Finish inspected; readable reflow and reachable controls; restored to 100% afterward |
| Private case panels | Three masking photos and two restoration photos loaded; case identity, question and stage source aligned; clearly separate from cohort summaries |
| Private Explore | All 11 existing views, nine iframe routes and four follow-up figure thumbnails loaded; zero final console errors/warnings |
| Access protection | Eight anonymous/incorrect-login checks rejected with HTTP 401; original asset/proxy tests passed; server implementation unchanged |
| Offline launch | Current template and bundled metadata opened with model imports and socket creation blocked; missing artifacts/login fell back to the same aggregate presentation |
| Bundle preservation | All 4,682 current catalog entries hash-match; retained 16,926 original records and 3,626 detail pages; recorded scientific assets preserved |

The independent Chromium run recorded zero resource requests and zero console errors/warnings. The authenticated browser used only localhost resources and made no assessment-service request. Its temporary server and test login were closed/removed. Private photographs were not captured in repository screenshots.

The masking cohort is 134 matched photographs averaged across prompt wordings and fills. Its rates are not converted into invented photo counts. Restoration compares 0/48 and 0/51 with distinct eligibility. The trained reader’s ranking score is not answer accuracy or a per-photograph prediction. The selected private cases follow frozen evidence order and compatible completed records; restoration additionally uses baseline-defined recovery eligibility, independent of patch outcome.

## Screenshots and presenter script

The three screenshots show labeled schematics and aggregate results at 1280×720:

- [Read omitted information](presentation/screenshots/read-1280x720.png)
- [Hide the damage region](presentation/screenshots/hide-1280x720.png)
- [Restore an internal component](presentation/screenshots/restore-1280x720.png)

Use the [three-minute script](presenter-script.md). Presenter notes remain off by default.

## Reproduce browser checks

Open the portable file at `#demo/read` in a fresh Playwright CLI session, disable its network, and run `scripts/check_demo_presentation.js` with `run-code --filename`. The function tests the saved presentation and temporarily removes in-memory metadata to check unavailable behavior; it does not alter artifacts or call a model. Reload afterward.

The Playwright CLI blocks file URLs by default; the QA sessions used its documented file-access option. The actual demo browser requires no such configuration. The separate 720×450 Chromium reflow check was an approximation of 200% zoom; native Safari supplied the actual zoom check.

No novice-user, screen-reader, Windows launcher or new public-host verification was performed. Private full Explore requires local authenticated serving; the portable file provides the three-step story and aggregate details. The existing remote site was not redeployed.
