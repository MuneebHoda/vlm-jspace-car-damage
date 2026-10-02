# Unified live research demo

One website now presents the resident 7B image assessment, the full original research explorer, the four causal follow-up views, the earlier 3B steering/restoration replays, the CPU text-model J-Lens reference, and figures/briefing material. Shared navigation and presentation mode keep the research story on one URL. Earlier experiments retain their own model, cohort, status and provenance.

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
