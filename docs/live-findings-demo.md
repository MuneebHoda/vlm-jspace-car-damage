# Unified live research demo

One website now presents the resident 7B image assessment, the full original research explorer, the four causal follow-up views, the earlier 3B steering/restoration replays, the CPU text-model J-Lens reference, and figures/briefing material. Shared navigation and presentation mode keep the research story on one URL. Earlier experiments retain their own model, cohort, status and provenance.

The website has 11 navigation views:

| View | Evidence and interaction |
|---|---|
| Study overview | Research question, measured findings and links into the study |
| Image assessment | Existing resident Qwen2.5-VL-7B service; saved cases, authorized uploads, layer inspection, perturbation diagnostics and result export |
| Saved measurements | Original 7B study; 16,926 prediction/perturbation records, 3,626 image-detail pages and all-checkpoint aggregate readouts |
| Readability | Train-only supervised probes, omitted-label comparisons, blank and permuted-label controls |
| Sparse structure | Saved full-vocabulary decompositions, token pieces, coefficients and reconstruction diagnostics |
| Region grounding | Frozen validation cases, damage masks, matched controls and recorded likelihood/reporting outcomes |
| Restoration | All 120 frozen lamp-positive validation cases and 12 planned arms, including norm-ineligible cells |
| 3B steering replay | Three earlier recorded runs; 122 rows, including six explicitly not-run CPU records |
| Restoration pilot | Earlier 3B single-label study; 348 source records and the original evaluation/showcase selectors |
| Text J-Lens reference | All five completed CPU SmolLM2-135M reproductions: three September 13 runs and two September 25 presentation runs |
| Figures & briefing | 43 original-study figure pairs, four follow-up figures, the original briefing and speaker notes, walkthrough video and aggregate downloads |

The eight-step Present mode follows overview, assessment, saved measurements, the four follow-up views and presentation material. The earlier experiment views remain available from navigation. On narrow screens, the View selector provides the same 11 choices. The safe repository inventory is [unified-demo-inventory.json](unified-demo-inventory.json), and current hosting and verification evidence is in [unified-demo-deployment.json](unified-demo-deployment.json). Photographs, predictions, login files and the compiled site stay private.

The original offline packages remain intact. The unified bundle copies their saved evidence into a private directory, compresses large HTML/JSON files without dropping measurements, and loads each inspector when first selected. Same-origin embedded views retain the existing scientific controls and tables. The original explorer shows a compact table; selecting a row exposes every field and its layer-detail link.

Build the bundle outside Git from the completed private artifacts:

```bash
python -m vlm_jspace.unified_demo \
  --research-report /private/original-report \
  --followup-demo /private/followup-demo \
  --steering-artifacts /private/earlier-runs \
  --restoration-artifacts /private/earlier-runs/jspace-restoration \
  --jlens-artifacts /private/earlier-runs/cpu-jlens-demo \
  --dataset-root /private/CarDD --output /private/unified-site
```

Pass the parent of the earlier `demo`, `demo-cpu` and `demo-gpu` collections to `--steering-artifacts` to include all three recorded steering runs. For all five CPU text runs, prepare a private collection containing their `manifest.json`, `metrics.json`, `readouts.jsonl` and optional `presentation.png`. Model weights and lens checkpoints are unnecessary for replay. Partial, failed and not-run records remain visible; the CPU text reproduction is engineering evidence rather than vehicle-damage evidence.

Serve the private bundle on its existing authorized machine. Keep photographs and case records outside Git. The stdlib server binds to localhost and requires HTTP Basic authentication for the page and every asset. It refuses directory listings, secret files and symlinks escaping the asset directory. Browser caching and indexing are disabled. Expose it through an HTTPS tunnel; do not expose the localhost origin through plaintext public HTTP.

Store a JSON file with `username` and a strong random `password` outside the web root, with file permissions 0600. Do not put passwords in commands, Git, URLs or shared logs.

```bash
python -m vlm_jspace.serve_demo /private/completed-demo \
  --auth-file /private/login.json --port 8130 --assessment-port 7860

cloudflared --no-autoupdate tunnel --url http://127.0.0.1:8130 --protocol http2
```

Run the server and tunnel under a persistent session on the hosting machine. The generated HTTPS URL survives closing the local laptop, provided the remote machine and tunnel keep running. A Quick Tunnel URL changes when a new tunnel is created and is intended for temporary demonstrations; a stable production address requires a named tunnel/domain. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

The optional assessment port must refer to the existing localhost-only Gradio service. The server forwards its UI, queue events and bounded uploads under `/assessment/`, keeping the warmed model and single GPU queue. Every route and request method requires the same login. File downloads are limited to the assessment cache/export directories; direct dataset and arbitrary file paths are refused. Assessment uploads retain the existing PNG/JPEG, size, pixel-count and frozen-test hash checks. Omitting `--assessment-port` runs only the saved-evidence server.

Before publishing the link, verify anonymous and incorrect-password access is rejected for HTML, assets, uploads, queue events and cached files. Exercise every navigation view, selectors, downloads, assessment export/reset and mobile layout in a real browser. Verify the bundle against its file SHA256 catalog. Keep the research files immutable, preserve the original warm GPU service, and retain at least 2 GiB of durable-disk reserve. The deployed site uses the existing tunnel and login.
