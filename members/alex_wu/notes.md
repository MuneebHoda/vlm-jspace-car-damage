# Alex Wu — working notes

## Stage 0 — what actually happened (2026-09-14 to 2026-09-15)

### CarDD authorization
Official written authorization received from Xinkuang Wang (CarDD corresponding
author, PIC Lab/CAS) on 2026-09-14, via a Google Drive link. Imported through
the team's authorized pipeline (`vlm_jspace.data.acquire.import_cardd`) into
`~/datasets/CarDD` (16,007 files, 6.1GB, layout `CarDD_COCO+CarDD_SOD`) — kept
outside the repo per `docs/data-access.md`, `CARDD_ROOT` set in `~/.zshrc`.
The authorization email itself is saved locally at `members/alex_wu/private/`
and excluded via `.git/info/exclude` — never committed, never will be.

Retired the original mirror-based `download_dataset.py` (HuggingFace
`harpreetsahota/CarDD`) and the original `stage0_setup.ipynb` (Colab notebook
that reimplemented model loading from scratch) — both were untracked scratch
files from the initial handoff and never entered git history. Superseded by
the team's real import pipeline and by `colab_runner.ipynb` +
`stage0_cardd_baseline.py`.

### Local vs. Colab
Local M4/MPS was validated as feasible (24GB unified memory, matches the
team's own `docs/setup.md` MPS validation) but execution moved to **Google
Colab (T4, CUDA)** instead — keeps the laptop free, and CUDA is closer to the
project's actual A100/H100 target than MPS. All CPU-only work (writing code,
unit tests, lint/type-check, the CarDD archive import) still happens locally;
only the actual GPU run happens on Colab.

`members/alex_wu/notebooks/colab_runner.ipynb` is a **runner, not an
editor** — it only clones the repo, syncs deps, and executes already-
committed, already-tested `.py` files (`scripts/verify_qwen_adapter.py`,
`stage0_cardd_baseline.py`). All real logic lives in git as normal Python.
GitHub access from Colab uses a token in Colab Secrets, never pasted into a
cell.

### CarDD data on Colab: Drive, not browser upload
Originally planned to re-upload `CarDD_release.zip` fresh each Colab session
(`files.upload()`) to avoid a persistent copy on third-party cloud storage.
In practice, the browser upload widget stalled indefinitely on a 6GB file
with zero progress feedback (confirmed stuck via a `KeyboardInterrupt`
traceback, not just slow) — not usable. Switched to mounting Google Drive
instead: upload once via Drive's own (resumable) uploader, then copy
Drive → Colab local disk with a `tqdm` progress bar before running the
import, since extracting/hashing 16k files directly off the Drive FUSE mount
was what actually made the import hang.

This means a persistent copy of the licensed CarDD archive now sits in
Google Drive. Treated as an accepted, deliberate tradeoff for this project,
not something checked against the CarDD license's "no distribution to third
parties" term with the team or Xinkuang Wang directly — worth a real
confirmation before anyone treats this pattern as settled precedent for
other data.

### Real bug found: torch is CPU-only on any Linux GPU machine, not just CI
`pyproject.toml`'s `[tool.uv.sources]` forces `torch` onto the CPU-only wheel
index whenever `sys_platform == 'linux'`. That's meant for the GPU-less CI
runner, but the marker doesn't distinguish CI-Linux from GPU-Linux — Colab is
Linux too, so `uv sync --group qwen` installs a `+cpu` torch build there,
which then breaks with `RuntimeError: operator torchvision::nms does not
exist` the moment `transformers`/`torchvision` try to load (ABI mismatch
against the CPU build). This would hit anyone running the project on a Linux
GPU box, not just Colab — **worth flagging to Muneeb**, not something to fix
unilaterally in the shared `pyproject.toml` from this branch.

Worked around per-Colab-session only (`colab_runner.ipynb` step 2b):
reinstall `torch==2.14.0 torchvision==0.29.0` from plain PyPI (no special
index) inside the project's `.venv`, letting normal dependency resolution
pull in torch's CUDA runtime libs and keep the torch/torchvision ABI pairing
valid. Two earlier attempts failed instructively: `--no-deps` on just torch
skipped its CUDA runtime libs (`libcudart.so` missing); pinning an exact
torch version against a specific CUDA-tagged index (`.../whl/cu128`) failed
because that tag doesn't publish every patch version.

### Git identity
Local git had an auto-generated bogus email; fixed to `sw107@illinois.edu`
and reset on the existing commit (`--amend --reset-author`) before pushing.
Separately, Colab's own "Save in GitHub" feature commits via GitHub's API
using whatever account authorized the OAuth prompt — that produced a commit
authored as `trumanalex187@gmail.com` (Google account), different from the
local git identity. Left as-is (not worth rewriting history over); just
something to expect, not a bug.

### Verified end-to-end (2026-09-15)
`stage0_cardd_baseline.py` ran successfully on Colab's T4:
`image=validation:13 labels=('crack', 'glass shatter', 'tire flat')`,
`logits.shape=(1, 896, 151936)`, each captured layer (`layer_2`, `layer_4`,
`layer_6`) shape `(1, 896, 2048)`. As far as the repo history shows, this is
the first time a real, authorized CarDD image went through the team's
Qwen2.5-VL-3B adapter end-to-end — everything before this was either
data-plumbing (no model) or the adapter's own check on two synthetic
project-authored images (no CarDD).

## Things worth raising with the team

- The torch/Linux-CPU-index gap above — affects anyone on a Linux GPU host.
- `doctor.py` never checks `torch.backends.mps.is_available()` — only CUDA —
  so it can't confirm the MPS path `docs/setup.md` claims is validated.
- There's no generation/decoding utility anywhere in `src/vlm_jspace` yet
  (`qwen_vl.py` only has `inference_logits`/`gradient_logits`, both single
  forward passes). M1's closed-set JSON classification baseline needs actual
  multi-token generation — check with Muneeb whether he's already building
  this before duplicating the work.

## Next
- Stage 1 (Jacobian computation) depends on the team's `src/vlm_jspace/lens/`
  work landing — not started yet.

## Future directions — raised in a feedback discussion (2026-10-16), not started

Not yet scoped or actioned — just recording the directions while they're
fresh, from a conversation about the live demo tool
(`members/alex_wu/private/demo_server.py`).

- **Image ambiguity vs. conceptual overlap**: is the crack↔dent confusion
  specific to the one test photo currently used, or does it hold across
  multiple real crack photos? Re-run the 2c auto-flip sweep on several
  different crack images and compare.
- **Consistency of the flip point across images**: for the crack↔dent pair,
  is "how many neurons it takes to flip" (currently 3-4 for the one test
  photo) roughly the same number across different crack images, or does it
  vary a lot photo to photo?
- **Model confidence**: practical interest in surfacing the model's
  confidence level more directly — e.g. flagging in the UI when a result
  is near a probability tie (the kind of near-tie that produced the
  crack/dent badge flip-flop at K=3 in testing).
- **Why reasoning and the final answer can disagree**: dig into *why*
  generated reasoning text and the regenerated forced-choice label
  sometimes don't match (not just that it's possible because they're two
  separate generations — see `demo_server_page.html`'s `forced_choice`/
  `joint_logprob` info cards for the mechanical explanation already
  written up).
- **Localizing what drives low confidence**: which part of the image is
  responsible for the model's confidence dropping — a spatial/visual
  question, not yet connected to anything built so far.
