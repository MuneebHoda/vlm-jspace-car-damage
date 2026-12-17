# Neuron tool

Internal diagnostic tool for exploring and testing neuron-level
interventions on the damage-classification model.

Read [`web_application/docs/neuron-tool-architecture.md`](docs/neuron-tool-architecture.md) first — it covers the layers, the
tab contract (how to add your own tab), the model-backend interface, and
what's built vs. still designed-for.

## Present on Windows

On an existing demo laptop, keep the installed GPU environment. Put the private
`jspace-talk.local.json` beside [run.bat](../run.bat) for the two recorded cases.
Start `run.bat` and open [the eight-minute talk](http://localhost:8765/tabs/jspace-explorer/?exhibit=lab&tour=capstone).
The launcher sets `CARDD_ROOT` to the local CarDD release in Downloads.
The J-Space talk uses saved 7B results even while the other tabs run the 3B model.

## Fresh installation

Set `CARDD_ROOT` to the authorized folder containing `CarDD_COCO` before
starting the shared app. Install the web and model dependencies in a new environment.

```bash
uv sync --locked --group webapp --group qwen --extra cpu
uv run --no-sync python -m web_application.app
```

## Running on a small GPU (about 8 GB)

The fresh installation above installs the CPU build of PyTorch on Windows and Linux. To use an
NVIDIA GPU, install the CUDA build and bitsandbytes into the venv, then load
the model in 4-bit (PowerShell):

```powershell
uv pip install torch==2.14.0 torchvision==0.29.0 --reinstall-package torch --reinstall-package torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install bitsandbytes
$env:MODEL_4BIT = "1"
uv run --no-sync uvicorn web_application.app:app --host localhost --port 8765
```

`--no-sync` matters: without it, `uv run` puts the CPU build back. 4-bit
shifts the numbers slightly, so don't compare its neuron scores or logprobs
with results recorded in bfloat16.

## J-Space Studio

For a separate CPU installation, start the shared application from the repository root.

```bash
uv sync --locked --group webapp --extra cpu
PYTHONPATH=src MODEL_BACKEND=mock-remote uv run --locked --group webapp --extra cpu python -m web_application.app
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
  .venv/bin/python -m uvicorn web_application.app:app --host 127.0.0.1 --port 8769
```

For the eight-minute capstone, choose **Present the 8-minute talk** inside Studio,
or open [the Laboratory presentation](http://127.0.0.1:8769/tabs/jspace-explorer/?exhibit=lab&tour=capstone).
Open on the untimed team credits. Start the eight-minute clock when you advance
to the title. Let the title fall to reveal the Anthropic paper, then follow the
project goals from Discover through Analyze to Control. Ask “What animal barks?” and
give the room a moment before revealing the illustrated dog, fox, and wolf signals.
A nudge connects the riddle to the word-direction calculation. Follow “lamp” into
the six choices in Qwen’s prompt. CarDD has 4,000 photos in total, and each study
used a subset. Advance to enlarge one photo, ask the room to choose every applicable
label, compare the reference labels with Qwen’s recorded answer, and follow
the omitted headlamp through eight readings from the same run. The next cue shows
medians for a separate validation cohort. After the image-token experiment,
point out the illustrated label returning while the lamp stays covered. The sliders
compare the average changes inside Qwen, and each filled dot counts a recovered
label. Advance to match the two strengths. Teach a small reader with labeled
practice examples. Give the audience time to inspect
a different car and Qwen’s draft, then reveal the human annotation on that same photo.
Compare the rule’s recoveries and unannotated additions before returning to the proposed CCC review desk.

Choose **Full screen**. Use **Next**, Right Arrow or Page Down to advance and
**Previous**, Left Arrow or Page Up to go back. Each cue holds until you advance.
You can select a phrase or layer on its slide. **Restart** returns to the team credits.
**Speaker notes** opens a separate tab with pacing and click cues.
[Editable speaker notes](tabs/jspace_explorer/static/capstone-notes.md)

<details>
<summary>Opening illustration and prompt</summary>

The built-in image generator produced the [headlamp illustration](tabs/jspace_explorer/static/cover/headlamp.webp) for the credits. The presentation renders the question and names separately.

> Cinematic automotive editorial photograph for a 16:9 opening still, a tight close-up of a visibly cracked headlamp on a midnight-blue car. Compose the lens on the far right, a fine amber reflection tracing the fractures, cool blue rim light on the hood, deep navy negative space on the left half and bottom third for live credits. Crisp realistic glass, premium studio lighting, no text, logos or people.

</details>

On the presentation computer, Studio reads the optional case records from
`runs/jspace-studio/presentation-photo.json`, a path ignored by Git. The photos
are served only when both the browser connection and the requested host are on
loopback. Each case has a labeled illustration for use when its verified record
is unavailable. To prepare the opening case and the probe case from the authorized archives, run
`PYTHONPATH=src .venv/bin/python -m web_application.tabs.jspace_explorer.prepare_case --cardd-coco /path/to/CarDD_COCO --artifacts /path/to/h100-oct02/artifacts --a12-dir /path/to/a12-exploratory-preflight`.
Without `--a12-dir`, preparation refreshes the opening case and retains any existing probe record.

### Presenting on a second computer

Use the second computer's own authorized CarDD release. On the original computer,
run `python -m web_application.tabs.jspace_explorer.portable_case` in the project environment.
This creates a private `jspace-talk.local.json` in the repository root. It contains
only the two model results and their provenance. Keep it outside version control.

Put that file in the root of the presentation checkout and set `CARDD_ROOT` to the
folder containing `CarDD_COCO`. Open [the talk on the shared server](http://localhost:8765/tabs/jspace-explorer/?exhibit=lab&tour=capstone).
Studio checks the two photos, annotations and readings against the verified pair.
The existing full local record takes precedence. Missing or mismatched data leaves
the labeled illustrations and aggregate results available. To check before the talk,
advance to the inspection. Look for training photo 000063, then choose **Restart**.

For the visitor tours, open `http://127.0.0.1:8769/tabs/jspace-explorer/?exhibit=1` and select
**Presentation mode**. **Play tour** runs about 73 seconds in the Laboratory
and 64 seconds in Vehicle Intelligence. Try the riddle, nudge a Jacobian
column, build a lamp direction, then carry it into reconstruction. Use the
**Span Lab** to compare exact decompositions and rotate a 3D toy span.
In Vehicle Intelligence, use the Qwen decoder in the pipeline to explore saved
layer readouts. The seven-stop tour also includes the **Find the Missing Damage**
mission and a comparison of the original and corrected reports. **Reset** clears visitor state in the selected destination;
**Idle loop** repeats that destination’s tour until someone interacts.

The teaching computations run in the browser. The visitor exhibit shows published
A12 results and the locked threshold. The capstone can also replay the verified
score for one validation photo from the optional local case record.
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
PYTHONPATH=src uv run --locked --group webapp --extra cpu python -m web_application.tabs.jspace_explorer.prepare_replay \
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
[A8 evaluation report](experiment_results/experiment-a8-v2/README.md)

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
