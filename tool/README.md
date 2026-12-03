# Neuron tool

Internal diagnostic tool for exploring and testing neuron-level
interventions on the damage-classification model.

Read `docs/neuron-tool-architecture.md` first — it covers the layers, the
tab contract (how to add your own tab), the model-backend interface, and
what's built vs. still designed-for.

## J-Space Studio

Start the shared application in GPU-free mode from the repository root.

```bash
uv sync --locked --group webapp --extra cpu
PYTHONPATH=src MODEL_BACKEND=mock-remote uv run --locked --group webapp --extra cpu python -m tool.app
```

Open [J-Space Studio](http://localhost:8765/tabs/jspace-explorer/). The other
tabs use Alex's mock backend with this launch command. Studio reads saved
Qwen2.5-VL-7B evidence directly from disk. It works with either backend selection.
To run Alex's live 3B tabs, also install `--group qwen`, configure `CARDD_ROOT`
and start with `MODEL_BACKEND=local`.

### Offline exhibition

The **Inside Artificial Intelligence** landing is at
`/tabs/jspace-explorer/?exhibit=1` on the same Neuron Tool server. Choose the
**J-Space Laboratory** (`?exhibit=lab`) or **Vehicle Intelligence**
(`?exhibit=vehicle`). Each has its own scene navigation, Play tour, Idle loop
and Reset. Home returns to the animated landing and the top navigation switches
destinations directly without exiting fullscreen. Vehicle Intelligence starts
in aggregate mode; **Load available saved case** opt-in uses the original
verified replay configuration. A8 case evidence only appears where that prompt
pair has a saved record. The measured dictionary comparison is A6-only, with
an archive-index fallback when no audited local dictionary is configured.

From a checkout with the web dependencies already installed, run without a
package download or inference backend:

```bash
PYTHONPATH=src MODEL_BACKEND=mock-remote HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python -m uvicorn tool.app:app --host 127.0.0.1 --port 8769
```

Open `http://127.0.0.1:8769/tabs/jspace-explorer/?exhibit=1` and select
**Presentation mode**. **Play tour** runs about 73 seconds in the Laboratory
and 96 seconds in Vehicle Intelligence. Try the riddle, nudge a Jacobian
column, build a lamp direction, then carry it into reconstruction. Use the
**Span Lab** to compare exact decompositions and rotate a 3D toy span.
In Vehicle Intelligence, follow the eight X-ray stages or start **Find the
Missing Damage** for a prediction-and-debrief mission using A8 evidence.
The investigation map still covers A2–A12. A12 compares the baseline and frozen
direct-add policy. **Reset** clears visitor state in the selected destination;
**Idle loop** repeats that destination’s tour until someone interacts.

The teaching computations run in the browser. A12 does not use private per-image
scores in the exhibit; only the verified endpoints and locked threshold are shown.
Audited A6 files, when configured as below, enable measured coordinates and
full-width cosine comparison. The exhibit and its saved 3B handoff use local
resources; Alex's existing tabs are separate and unchanged. Do not present mock
responses as inference. The previous showcase is `?showcase=1`, the classic
fallback is `?showcase=1&classic=1`, and the original replay is the same URL
without a query string.

### Local case replay

Point these arguments at the verified A8 pilot checkpoint archive and the
existing October consolidated demo's `site` directory.

```bash
PYTHONPATH=src uv run --locked --group webapp --extra cpu python -m tool.tabs.jspace_explorer.prepare_replay \
  --pilot-archive "$A8_PILOT_ARCHIVE" \
  --unified-site "$OCTOBER_UNIFIED_SITE"
```

The exporter verifies the pilot archive SHA-256 and the relevant consolidated
package hashes. It saves a local `runs/jspace-studio/replay.json` with three
prompt pairs from distinct pilot photos and one October validation reference.
The tab uses a schematic vehicle illustration. Keep the replay JSON in ignored
local storage and serve the app on loopback. The public aggregates and
frozen vocabulary index are available in a fresh checkout.

The layer scrubber uses the October reference's saved label-free readouts or the
810-photo validation summaries. The mask scene uses closed-prompt outputs at
recorded endpoints and offers the matched region, brightness and blur controls on the
October reference. The study view reads the separate A8 evaluation. Its
recovery denominator is 53 prompted pairs from 42 photos, and reconstruction
energy spans all 200 evaluation photos.
[A8 evaluation report](../results/experiment-a8-v2/README.md)

### Signed dictionary coordinates

The default search index reads recorded tokenizer pieces and published sparse
supports. To inspect signed coordinates across the complete early-site A6
dictionary, install `--group qwen` and set these variables before launching.

```bash
export JSPACE_STUDIO_DICTIONARY=/path/to/audited-a6/dictionaries/jspace.pt
export JSPACE_STUDIO_TOKENIZER_SNAPSHOT=/path/to/7b/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5
```

Use the original audited file from the archive. The service verifies its
SHA-256, checks the eligible-row count and opens the array read-only on CPU.
The tokenizer directory holds `tokenizer.json` from the pinned 7B snapshot.
The coordinate plot shows the 14 largest coordinates by magnitude, with the
coordinate index and signed value available below the chart.

### Vehicle illustration

Artwork was generated with the built-in ImageGen tool and is saved as
[`vehicle.webp`](tabs/jspace_explorer/static/vehicle.webp). The generation prompt follows.

> A wide cinematic hero illustration for a dark automotive research instrument. Photorealistic product render of an unbranded modern silver-gray performance sedan, whole car visible in an almost side-on front three-quarter view with the front facing right. Rear near x=13%, front near x=86%, car centered horizontally and slightly below center. The front lamp on the visible side is cracked, and there are small superficial scratches and a subtle dent on the visible side door. Camera at headlamp height. Moody black charcoal inspection bay, soft directional overhead lighting with subtle gray-blue reflections, warm amber rim light on the right and dark matte floor. Isolated subject, very dark vignette and generous negative space around the car for interactive markers to be drawn separately. Wide 16:9 landscape. No UI, no diagrams, no numbers, no lettering, no license plate text, no logos or people.
