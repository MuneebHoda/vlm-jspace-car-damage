# Presentation QA — October 9, 2026

The existing consolidated workbench was updated in place. The normal authenticated local launch now shows actual saved photographs and reported damage labels in the main presentation, with cohort measurements clearly separated at right. The six photograph views across the three steps comprise one omission photograph, three masking views and two restoration views. The readability step also supports a paired recorded uniform-gray condition and its saved output; this is a blank replacement, not a healthy-car photograph.

The same `2026-10-02-unified/site/index.html` remains the entry point. Opening it directly as a portable file provides labeled schematics and aggregate evidence, with an explicit explanation that private photographs require the local launcher. Original research viewers remain in the existing asset tree. PR #37 remains open and unmerged. No new model run, training, test-set access, slide edit, remote deployment or sharing change was performed.

## Actual checks

| Check | Observed result |
|---|---|
| Full CPU suite | 284 tests passed; original tests retained |
| Static checks | Ruff format/lint, strict mypy, JavaScript syntax, whitespace and tracked-file policy passed |
| Lock file | Offline lock verification passed; no dependency changes |
| Metric metadata | Exact values, rounding, units, counting units, cohorts, eligibility and source manifests verified against canonical reports |
| Portable fallback cold tours | Existing file opened in fresh Chromium at 1280×720; independent fresh context completed the tour at 1440×900 with network disabled before navigation |
| Actual-data cold tour | Separate fresh authenticated Chromium session completed the corrected three-step presentation at 1280×720; external origins blocked, localhost resources allowed |
| Navigation | Deep routes, Previous/Next, Finish without wrap, Back/Forward, condition retention, restart and notes reset passed |
| Focus and full screen | Arrow keys ignored focused controls, worked from main; reveal focus retained; full-screen enter/exit passed |
| Executable browser check | Final two-mode check passed: 35 assertions in the actual-data view at 1440×900, with 17 localhost saved-resource URLs and no assessment/API requests; 27 assertions in the offline portable view, with zero resource requests |
| Actual case visibility | Original omission photograph and saved labels visible immediately; masking reveals real control/target photographs and labels; restoration shows original/masked labels and each revealed patch output in the main panel |
| Case/aggregate separation | Read displays actual scratch-only output while stating its per-photo reader score is Not measured; 0.97/0.50/0.48 remain cohort ranks. Masking case labels and cohort percentages remain separately labeled |
| Photo enlargement | Enlarge opens the actual image; Escape and Close photograph dismiss it; focus returns to the photo button; arrow keys do not navigate while modal controls are focused |
| Actual-data 1280×720 layout | All three final screenshots visually inspected: actual photographs, saved labels, cohort metrics, limitations, navigation and secondary controls fit without horizontal overflow; footer bottoms 671.6px, 694.6px and 687.0px |
| Narrow layout | All three corrected actual-data steps at 390×844 loaded their photographs without horizontal overflow; portable fallback also passed this width; vertical scrolling expected |
| Browser zoom | Earlier portable aggregate/schematic revision checked in native Safari at 200%, then restored to 100%. A separate 720×450 Chromium check covered zoom-like reflow. Native zoom of the corrected actual-photo revision has not been checked |
| Private case provenance | Read, masking and restoration cases align identity, exact question, model, condition and source; generated text retained only when actually saved; no fabricated per-image reader score |
| Private Explore | All 11 existing views, nine iframe routes and four follow-up figure thumbnails loaded; zero final console errors/warnings |
| Access protection | Eight anonymous/incorrect-login checks rejected with HTTP 401; original asset/proxy tests passed; server implementation unchanged |
| Offline launch | Current template and bundled metadata opened with model imports and socket creation blocked; missing artifacts/login fell back to the same aggregate presentation |
| Bundle preservation | Independent recheck of the corrected bundle matched all 4,682 catalog entries; retained 16,926 original records and 3,626 detail pages; recorded scientific assets preserved |

The independent portable Chromium tour recorded zero resource requests and zero console errors/warnings. The corrected authenticated actual-data session loaded only localhost records and photographs, with all external origins blocked, and recorded zero console errors/warnings. No assessment service or model was used. Its Back action preserved actual photographs, labels and the revealed condition. Reset retained the actual original photograph, cleared the blank comparison and cohort reveals, and hid notes. Keyboard navigation worked from main; focused controls were protected. Temporary test authentication is kept outside the bundle and tracked files. Private photographs appear only in local private QA captures, not repository screenshots.

The masking cohort is 134 matched photographs averaged across prompt wordings and fills. Its rates are not converted into invented photo counts. The displayed scratch example reports dent and scratch for the original and matched-control views, and dent for the damage-covered view; these labels belong to that case, not to 66%, 63% or 41% of a photograph. The case is the first compatible baseline-positive example in frozen evidence order, independent of the target-mask outcome.

The displayed restoration case reports dent, scratch and broken lamp before masking, then dent and scratch for masked, component-patch and full-state conditions. The separate cohort comparison is 0/48 versus 0/51, with distinct eligibility. Restoration selection uses baseline-defined recovery eligibility, independent of patch outcome. The trained reader’s ranking score is neither answer accuracy nor a per-photograph prediction. Its omission example is linked to the saved source answer and photograph; no individual reader score is invented.

## Screenshots and presenter script

The three repository screenshots below show the **portable aggregate/schematic fallback**, not the actual-data default:

- [Read omitted information](presentation/screenshots/read-1280x720.png)
- [Hide the damage region](presentation/screenshots/hide-1280x720.png)
- [Restore an internal component](presentation/screenshots/restore-1280x720.png)

Final actual-data screenshots are saved in the existing private deliverable QA folder:

- `qa/actual-read-1280x720.png`
- `qa/actual-hide-1280x720.png`
- `qa/actual-restore-1280x720.png`

Use the [three-minute script](presenter-script.md). Presenter notes remain off by default.

## Reproduce browser checks

For the portable check, open the existing file at `#demo/read` in a fresh Playwright CLI session, disable its network, and run `scripts/check_demo_presentation.js` with `run-code --filename`. For the corrected actual-data check, use a fresh session with the local authenticated launcher, block external requests and permit localhost. Disabling every browser request would also block the local photograph server. The executable check passed in both modes: 35 actual-data assertions and 27 portable assertions.

The independent actual-data evidence is recorded locally in `output/playwright/actual-review-qa.json`; the earlier independent portable evidence is in `output/playwright/review-qa.json`. These QA artifacts do not call a model. The executable check temporarily removes only in-memory metric metadata to exercise unavailable behavior; reload afterward.

The Playwright CLI blocks file URLs by default; the QA sessions used its documented file-access option. The actual demo browser requires no such configuration. The separate 720×450 Chromium reflow check was an approximation of 200% zoom; native Safari supplied the actual zoom check.

No novice-user, screen-reader, Windows launcher or new public-host verification was performed. Native zoom has not been rechecked against the corrected actual-photo presentation. Actual photographs and full Explore require local authenticated serving; the portable file provides the three-step story and aggregate details. The existing remote site was not redeployed.
