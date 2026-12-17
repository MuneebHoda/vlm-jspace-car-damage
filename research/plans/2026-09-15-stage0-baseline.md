# Alex Wu — Stage 0 Baseline Implementation Plan (Colab execution)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Get Alex's personal Stage 0 slice of the capstone actually running end-to-end — authorized CarDD data imported through the team's existing pipeline, the team's existing Qwen2.5-VL-3B adapter verified on a real GPU, and one small, tested, reusable sanity-check script that loads a real CarDD image through the model and captures hidden states — executed on Google Colab, without touching anything the team already built and without committing data, model weights, credentials, or scratch handoff files.

**Architecture:** Split by where GPU is needed. Everything CPU-only (writing code, unit tests, lint, type-check, the CarDD archive import/validation) happens locally in VS Code, same as any other repo work — fast iteration, normal git. Everything that needs a real GPU (the team's `scripts/verify_qwen_adapter.py` engineering check, and Alex's own sanity-check script) runs on Colab, which only ever does two things: `git pull` the already-tested code, and execute it. Colab is a remote runner, not an editor — this keeps the notebook thin (orchestration only) and keeps git history clean (no notebook-diff noise from re-running cells).

**Tech Stack:** Python 3.11, `uv`, PyTorch (CUDA via Colab's T4 runtime), Transformers 5.17, pytest, ruff, mypy strict.

**Spec:** This conversation's requirements (get Stage 0 running via Colab, follow team conventions, don't commit data/handoff scratch/credentials, keep personal work under `members/alex_wu/`) plus the team's own documented contracts in `docs/setup.md`, `docs/data-access.md`, and `docs/milestones.md` (M1 exit criteria).

## Global Constraints

- Never commit: `CarDD_release.zip`, anything under `CARDD_ROOT`, `HANDOFF.md`, model weights/checkpoints, `runs/` artifacts, or a GitHub token. All are either moved outside the repo, gitignored, or held in Colab Secrets — never pasted into a cell or file.
- Never modify shared files the team owns: `pyproject.toml`, `.gitignore`, `src/vlm_jspace/**`, `tests/**`, `configs/smoke.toml`, `docs/**` (outside this plan file). All new files live under `members/alex_wu/`.
- Reuse `vlm_jspace.data.acquire.import_cardd` for the dataset — it already refuses destinations inside a Git worktree and validates layout/hashes. Do not resurrect the ad hoc `download_dataset.py` mirror-based downloader now that official authorization exists.
- Reuse `vlm_jspace.models.qwen_vl` / `vlm_jspace.models.hooks` for the model — do not write a second model-loading path.
- `pick_sample_image` / `resolve_device` / `LABEL_FREE_PROMPT` / `main()` are written once and run unchanged on either backend — `resolve_device("auto")` already picks CUDA when available, MPS otherwise, CPU as last resort, so nothing in the script is Colab-specific. Only the *orchestration* (Task 7's notebook) is Colab-specific.
- Python 3.11, `mypy --strict`-clean, `ruff` clean at line-length 100 for personal files, mirroring `src/` conventions even though `members/` is outside mypy's configured `files = ["src"]` scope.
- Split discipline (`docs/milestones.md`): train = discovery, validation = prompt/layer selection, test = final held-out. This is a plumbing sanity check, not discovery — use the **validation** split.
- Label-free protocol: the sanity-check prompt must not name any of the six CarDD damage classes.
- Pushing `alex-wu` to `origin` (Task 6) is visible to the whole team — confirm before running, even though it only touches a personal branch.

---

### Task 1: Install `uv` and verify the existing checkout is healthy

**Files:** none (environment + verification only)

- [ ] **Step 1: Install uv**

```bash
brew install uv
uv --version
```

- [ ] **Step 2: Sync the CPU dev environment and confirm the existing suite passes untouched**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv sync --group dev
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run python scripts/check_tracked_files.py
uv run python -m vlm_jspace doctor
```

Expected: all commands exit 0. This is the same sequence CI runs (`.github/workflows/ci.yml`) — running it first confirms the fast-forwarded `main` (which now includes the teammate's Qwen adapter work) is clean before Alex adds anything on top of it.

- [ ] **Step 3: If ruff/mypy fail on the personal files added in later tasks**, fix them before moving on — do not add ignore comments or loosen config, since `pyproject.toml` is shared.

_No commit — this task only verifies existing state._

---

### Task 2: Move the CarDD archive out of the repo and import it through the authorized pipeline

**Files:** none inside the repo (destination lives outside the working tree)

**Context:** `CarDD_release.zip` is currently sitting at the repo root. `.gitignore`'s `/CarDD*/` pattern only matches **directories**, not this file, so a broad `git add .` would stage a multi-GB licensed archive — including onto `origin` once Task 6 pushes the branch. It must be relocated before any commit happens, and `import_cardd` refuses to write inside a Git worktree anyway. This import step needs no GPU, so it stays local: it produces a validated, permanent, authorized copy on disk that's reused later for anything CPU-only (audits, manifests), independent of whichever GPU backend runs the model.

- [ ] **Step 1: Move the zip outside the repo**

```bash
mv ~/Desktop/vlm-jspace-car-damage/CarDD_release.zip ~/Desktop/CarDD_release.zip
cd ~/Desktop/vlm-jspace-car-damage && git status
```

Expected: `git status` no longer lists `CarDD_release.zip` as untracked.

- [ ] **Step 2: Import it through the team's authorized CLI**

Substitute `<APPROVAL_DATE>` with the actual date the authorization email arrived, in `YYYY-MM-DD` form.

```bash
uv sync --group dev --group lens
uv run python -m vlm_jspace --config configs/smoke.toml data import \
  ~/Desktop/CarDD_release.zip \
  --destination ~/datasets/CarDD \
  --authorization-status approved \
  --approval-date <APPROVAL_DATE>
```

Expected: JSON output with `"status": "imported"`, a populated `dataset` summary (`file_count`, `annotation_sha256` for all three splits), and no errors about missing directories.

- [ ] **Step 3: Point `CARDD_ROOT` at the imported copy and re-validate**

```bash
export CARDD_ROOT="$HOME/datasets/CarDD"
echo 'export CARDD_ROOT="$HOME/datasets/CarDD"' >> ~/.zshrc
uv run python -m vlm_jspace --config configs/smoke.toml data
```

Expected: JSON with `"status": "valid"`.

- [ ] **Step 4: Save the authorization email as a private record, not in git**

```bash
mkdir -p ~/Desktop/vlm-jspace-car-damage/members/alex_wu/private
```

Paste the authorization email text into `members/alex_wu/private/cardd-authorization-2026-09-15.txt` (or whatever date matches). This satisfies `docs/data-access.md`'s "permission records ... never committed" — Task 8 below git-ignores this specific subfolder so it can never be staged by accident.

_No commit yet — this task produces external state (`~/datasets/CarDD`) and one local-only file, nothing to stage._

---

### Task 3: Retire the ad hoc handoff scaffolding

**Files:**
- Delete: `members/alex_wu/experiments/download_dataset.py`
- Delete: `members/alex_wu/notebooks/stage0_setup.ipynb`

**Context:** `download_dataset.py` pulled from an unauthorized HuggingFace mirror (`harpreetsahota/CarDD`) as a stopgap before official authorization existed — superseded by `import_cardd` (Task 2). `stage0_setup.ipynb` was the original hand-rolled Colab plan (mirror-based data, reimplements model loading from scratch) — superseded by Task 7's thin bootstrap notebook plus the team's real, tested `vlm_jspace.models.qwen_vl` adapter. Keeping either around would mean two competing, unequal-quality versions of the same thing sitting in the repo — the opposite of "not rough."

- [ ] **Step 1: Delete both**

```bash
cd ~/Desktop/vlm-jspace-car-damage
rm members/alex_wu/experiments/download_dataset.py
rm members/alex_wu/notebooks/stage0_setup.ipynb
rmdir members/alex_wu/notebooks 2>/dev/null || true
```

- [ ] **Step 2: Confirm nothing else references them**

```bash
grep -rln "download_dataset\|stage0_setup" members/ docs/ src/ 2>/dev/null
```

Expected: no matches (or only the historical mention inside `members/alex_wu/HANDOFF.md`, which is never committed — see Task 8).

_Commit deferred to Task 8, bundled with the rest of the scaffold cleanup._

---

### Task 4: Alex's personal CarDD Stage 0 sanity-check module (written and unit-tested locally, run later on Colab)

**Files:**
- Create: `members/alex_wu/experiments/stage0_cardd_baseline.py`
- Create: `members/alex_wu/experiments/dev-alex.toml`
- Create: `members/alex_wu/tests/test_stage0_cardd_baseline.py`
- Create: `members/__init__.py`, `members/alex_wu/__init__.py`, `members/alex_wu/experiments/__init__.py`, `members/alex_wu/tests/__init__.py` (empty — makes this a regular importable package so pytest can find it without touching the shared `pyproject.toml` test configuration)

**Interfaces:**
- Consumes: `vlm_jspace.config.load_config` → `ResearchConfig`; `vlm_jspace.data.cardd.load_cardd_split(cardd_root, split) -> CardDSplit`, `CardDImage`, `EXPECTED_DAMAGE_CLASSES`; `vlm_jspace.models.qwen_vl.{PINNED_QWEN_3B, load_qwen_processor, load_qwen_model, inspect_qwen_architecture, prepare_qwen_input, inference_logits}`; `vlm_jspace.models.hooks.{ResidualHookSpec, scoped_decoder_residual_hooks}`.
- Produces: `pick_sample_image(split: CardDSplit, *, index: int = 0) -> CardDImage`, `resolve_device(name: str) -> torch.device`, `LABEL_FREE_PROMPT: str`, `main() -> int` — for any later personal experiment in `members/alex_wu/experiments/` to import and reuse, and for Task 7's Colab notebook to call as `!uv run python members/alex_wu/experiments/stage0_cardd_baseline.py`.

This mirrors how `scripts/verify_qwen_adapter.py` itself is tested: the pure-logic pieces get real pytest coverage; the GPU/model-dependent `main()` is a documented manual run (on Colab, per Task 7), not faked with mocks.

- [ ] **Step 1: Write the failing tests**

Create `members/__init__.py`, `members/alex_wu/__init__.py`, `members/alex_wu/experiments/__init__.py`, `members/alex_wu/tests/__init__.py`, each empty.

Create `members/alex_wu/tests/test_stage0_cardd_baseline.py`:

```python
"""Unit tests for the Stage 0 CarDD sanity-check helpers (pure-logic pieces only)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vlm_jspace.data.cardd import CardDImage, CardDSplit, EXPECTED_DAMAGE_CLASSES

from members.alex_wu.experiments.stage0_cardd_baseline import (
    LABEL_FREE_PROMPT,
    pick_sample_image,
    resolve_device,
)


def _image(image_id: int, *, eligible: bool) -> CardDImage:
    labels = ("scratch",) if eligible else ()
    return CardDImage(
        image_id=image_id,
        split="validation",
        relative_path=Path(f"CarDD_COCO/val2017/{image_id:012d}.jpg"),
        width=640,
        height=480,
        labels=labels,
        regions=(),
        eligible=eligible,
        exclusion_reasons=() if eligible else ("no_damage_annotations",),
    )


def _split(images: tuple[CardDImage, ...]) -> CardDSplit:
    return CardDSplit(
        split="validation",
        annotation_sha256="0" * 64,
        categories=(),
        images=images,
    )


def test_pick_sample_image_returns_first_eligible_image() -> None:
    split = _split((_image(1, eligible=False), _image(2, eligible=True), _image(3, eligible=True)))
    picked = pick_sample_image(split)
    assert picked.image_id == 2


def test_pick_sample_image_respects_index() -> None:
    split = _split((_image(1, eligible=True), _image(2, eligible=True)))
    picked = pick_sample_image(split, index=1)
    assert picked.image_id == 2


def test_pick_sample_image_raises_when_no_eligible_images() -> None:
    split = _split((_image(1, eligible=False),))
    with pytest.raises(ValueError, match="no eligible images"):
        pick_sample_image(split)


def test_pick_sample_image_raises_when_index_out_of_range() -> None:
    split = _split((_image(1, eligible=True),))
    with pytest.raises(ValueError, match="out of range"):
        pick_sample_image(split, index=5)


def test_resolve_device_passes_through_explicit_names() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


def test_label_free_prompt_never_names_a_damage_class() -> None:
    lowered = LABEL_FREE_PROMPT.lower()
    for damage_class in EXPECTED_DAMAGE_CLASSES:
        assert damage_class not in lowered
```

- [ ] **Step 2: Run the tests to verify they fail on import**

```bash
cd ~/Desktop/vlm-jspace-car-damage
uv run pytest members/alex_wu/tests -v
```

Expected: FAIL / ERROR — `stage0_cardd_baseline` module does not exist yet.

- [ ] **Step 3: Write the implementation**

Create `members/alex_wu/experiments/stage0_cardd_baseline.py`:

```python
"""Stage 0 sanity check: load Qwen2.5-VL-3B and run one real CarDD image through it."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import CardDImage, CardDSplit, load_cardd_split
from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inference_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Label-free protocol (docs/milestones.md): no damage-class name may appear here.
LABEL_FREE_PROMPT = "Describe anything unusual or damaged you notice about this vehicle."

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def pick_sample_image(split: CardDSplit, *, index: int = 0) -> CardDImage:
    """Return the `index`-th eligible (labeled) image in deterministic split order."""
    eligible = [image for image in split.images if image.eligible]
    if not eligible:
        raise ValueError(f"no eligible images in {split.split} split")
    if index >= len(eligible):
        raise ValueError(f"index {index} out of range for {len(eligible)} eligible images")
    return eligible[index]


def resolve_device(name: str) -> torch.device:
    """Resolve config device strings, including CUDA/MPS auto-detection."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the Stage 0 sanity check")

    split = load_cardd_split(config.paths.cardd_root, "validation")
    image = pick_sample_image(split)
    image_path = Path(config.paths.cardd_root) / image.relative_path
    pil_image = Image.open(image_path).convert("RGB")

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]

    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    prepared = prepare_qwen_input(processor, model.config, LABEL_FREE_PROMPT, image=pil_image)

    specs = [
        ResidualHookSpec(name=f"layer_{layer}", layer=layer)
        for layer in config.capture.source_layers
    ]
    with scoped_decoder_residual_hooks(architecture.decoder_blocks, specs) as trace:
        logits = inference_logits(model, prepared, device=device)

    print(f"image={image.identity} labels={image.labels}")
    print(f"logits.shape={tuple(logits.shape)}")
    for name, activation in trace.activations.items():
        print(f"{name}.shape={tuple(activation.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Create `members/alex_wu/experiments/dev-alex.toml`:

```toml
[model]
id = "Qwen/Qwen2.5-VL-3B-Instruct"
revision = "66285546d2b821cf421d4f5eb2576359d3770cd3"
device = "auto"
dtype = "bfloat16"

[capture]
source_layers = [2, 4, 6]
target_layer = 8
token_policy = "label_free"
position_policy = "final_user"

[paths]

[run]
seed = 0
artifact_root = "runs"
```

`device = "auto"` is what makes this file backend-agnostic: `resolve_device` picks CUDA on Colab's T4, MPS if ever run on the M4 locally, CPU otherwise — no edits needed depending on where it runs.

- [ ] **Step 4: Run the tests to verify they pass**

```bash
uv run pytest members/alex_wu/tests -v
```

Expected: PASS — 7 passed.

- [ ] **Step 5: Lint and type-check the new files**

```bash
uv run ruff format members/alex_wu/experiments/stage0_cardd_baseline.py members/alex_wu/tests/test_stage0_cardd_baseline.py
uv run ruff check members/alex_wu/
uv run mypy src members/alex_wu/experiments/stage0_cardd_baseline.py
```

Expected: no findings. (`mypy` isn't configured to check `members/` by default since `files = ["src"]` in the shared `pyproject.toml`. Passing the personal file alone triggers `import-untyped` errors on every `vlm_jspace` import — there's no `py.typed` marker in `src/`, so mypy treats it as an untyped third-party package unless it's also in the file list being checked. Passing `src` alongside the personal file makes mypy analyze both as first-party in the same run, without touching the shared config.)

- [ ] **Step 6: Commit**

```bash
git add members/__init__.py members/alex_wu/__init__.py \
  members/alex_wu/experiments/__init__.py members/alex_wu/tests/__init__.py \
  members/alex_wu/experiments/stage0_cardd_baseline.py \
  members/alex_wu/experiments/dev-alex.toml \
  members/alex_wu/tests/test_stage0_cardd_baseline.py
git commit -m "feat(alex-wu): stage 0 CarDD baseline sanity check"
```

_Actually running `main()` end-to-end happens on Colab — Task 7._

---

### Task 5: Retire scaffolding + Task 4's commit exist locally — commit the Task 3 cleanup now too

**Files:** none new — this task just commits Task 3's deletions so the branch is in a pushable state before Task 6.

- [ ] **Step 1: Commit the cleanup**

```bash
cd ~/Desktop/vlm-jspace-car-damage
git add -u members/alex_wu/experiments members/alex_wu/notebooks
git status
git commit -m "chore(alex-wu): retire mirror-based download script and rough Colab notebook"
```

Expected: `git status` shows the two deletions staged, nothing else. If `members/alex_wu/notebooks/` no longer exists (Task 3 removed it), `git add -u` still correctly records the deletion.

---

### Task 6: Push `alex-wu` to GitHub

**Files:** none — this is the step that makes the branch visible to the rest of the team, since Colab will clone from `origin`, not from this laptop.

**⚠️ Confirm with the user before running** — pushing is a shared, visible action even on a personal branch.

- [ ] **Step 1: Push**

```bash
cd ~/Desktop/vlm-jspace-car-damage
git push -u origin alex-wu
```

- [ ] **Step 2: Verify what actually went up**

```bash
git log --oneline main..origin/alex-wu
git diff main..origin/alex-wu --stat
```

Expected: only the two commits from Tasks 4 and 5, touching only `members/alex_wu/**`. No `CarDD_release.zip`, no `HANDOFF.md`, no `private/`.

- [ ] **Step 3: If the repo is private**, generate a GitHub Personal Access Token (fine-grained, read-only is enough since Colab only needs to `git pull`) at github.com → Settings → Developer settings → Personal access tokens, and keep it somewhere you can paste into Colab's Secrets panel (Task 7, Step 1) — never into a notebook cell directly.

---

### Task 7: Colab bootstrap notebook

**Files:**
- Create: `members/alex_wu/notebooks/colab_runner.ipynb`

**Context:** This notebook's only job is: clone the repo, sync dependencies, run the already-tested code. No model-loading logic, no data-handling logic — all of that lives in `src/vlm_jspace/**` (the team's) and `stage0_cardd_baseline.py` (Task 4's), both already committed and pushed. Keeping the notebook this thin means there's almost nothing here that can go stale or need its own tests.

Each cell below is a separate Colab cell, in order.

- [ ] **Step 1: Cell 1 — markdown**

```markdown
# Stage 0 runner (Colab GPU)
Clones `alex-wu`, installs deps, runs the team's Qwen adapter check and the
CarDD Stage 0 sanity check. All logic lives in the repo, not in this notebook.
```

- [ ] **Step 2: Cell 2 — clone and check out the branch**

If the repo is private, first open the 🔑 **Secrets** panel (left sidebar) and add `GITHUB_TOKEN` with the token from Task 6 Step 3, then toggle "Notebook access" on for it.

```python
import os
from pathlib import Path

try:
    from google.colab import userdata

    token = userdata.get("GITHUB_TOKEN")
except Exception:
    token = None

repo_url = (
    f"https://{token}@github.com/MuneebHoda/vlm-jspace-car-damage.git"
    if token
    else "https://github.com/MuneebHoda/vlm-jspace-car-damage.git"
)
repo_path = Path("/content/vlm-jspace-car-damage")

if not repo_path.exists():
    os.system(f"git clone {repo_url} {repo_path}")

os.chdir(repo_path)
os.system("git fetch origin")
os.system("git checkout alex-wu")
os.system("git pull origin alex-wu")
```

- [ ] **Step 3: Cell 3 — install `uv` and sync the model dependency group**

```python
!pip install -q uv
!uv sync --group dev --group qwen
```

- [ ] **Step 4: Cell 4 — get the CarDD archive onto this Colab runtime**

```python
from google.colab import files

uploaded = files.upload()  # select CarDD_release.zip from your machine
zip_name = next(iter(uploaded))
```

This re-uploads the archive fresh into Colab's ephemeral disk each session — slower than mounting Google Drive, but it never leaves a persistent copy on Google's infrastructure. Mounting Drive for a faster repeat workflow is worth doing later, but only after confirming with the team/CarDD author that storing a copy there doesn't conflict with the "no distribution to third parties" license term (`docs/data-access.md`) — don't default to it silently.

- [ ] **Step 5: Cell 5 — import through the same authorized pipeline used locally**

Substitute `<APPROVAL_DATE>` as in Task 2.

```python
!uv run python -m vlm_jspace --config configs/smoke.toml data import \
  {zip_name} \
  --destination /content/cardd_root \
  --authorization-status approved \
  --approval-date <APPROVAL_DATE>
```

- [ ] **Step 6: Cell 6 — point `CARDD_ROOT` at it and validate**

```python
import os
os.environ["CARDD_ROOT"] = "/content/cardd_root"
!uv run python -m vlm_jspace --config configs/smoke.toml data
```

Expected: JSON with `"status": "valid"`.

- [ ] **Step 7: Cell 7 — run the team's Qwen adapter engineering check on a real GPU**

```python
!uv run python scripts/verify_qwen_adapter.py --device auto
```

Expected: downloads the pinned 7.51 GB checkpoint, runs end-to-end on two project-authored images on Colab's T4, exits 0.

- [ ] **Step 8: Cell 8 — run Alex's Stage 0 CarDD sanity check**

```python
!uv run python members/alex_wu/experiments/stage0_cardd_baseline.py
```

Expected: prints the picked validation-split image's identity and labels, the logits shape, and one shape line per captured layer (`layer_2`, `layer_4`, `layer_6`). This is the actual Stage 0 deliverable HANDOFF.md described, running on the team's real infrastructure.

- [ ] **Step 9: Before saving, clear all cell outputs** (Edit → Clear all outputs) so the committed notebook doesn't carry large embedded logs/execution counters.

- [ ] **Step 10: Save the notebook back into the cloned repo and push**

In Colab: File → Save a copy in GitHub → select `MuneebHoda/vlm-jspace-car-damage`, branch `alex-wu`, path `members/alex_wu/notebooks/colab_runner.ipynb`. Or, from a shell cell:

```python
!git add members/alex_wu/notebooks/colab_runner.ipynb
!git commit -m "feat(alex-wu): add Colab bootstrap notebook"
!git push origin alex-wu
```

- [ ] **Step 11: Pull the new commit back to this laptop**

```bash
cd ~/Desktop/vlm-jspace-car-damage
git pull origin alex-wu
```

---

### Task 8: Scaffold notes and `.gitignore` guard

**Files:**
- Create: `members/alex_wu/notes.md`

**Context:** `HANDOFF.md` and `members/alex_wu/private/` (Task 2, Step 4) must never be committed, even by accident from a future `git add .` on this branch. The shared `.gitignore` is off-limits to edit, but Git supports a personal, untracked ignore file for exactly this.

- [ ] **Step 1: Add a personal exclude file (never itself committed — it's a local Git config, not a tracked file)**

```bash
cd ~/Desktop/vlm-jspace-car-damage
cat >> .git/info/exclude <<'EOF'
members/alex_wu/HANDOFF.md
members/alex_wu/private/
EOF
```

- [ ] **Step 2: Confirm the guard works**

```bash
git status
```

Expected: `HANDOFF.md` and `private/` no longer appear as untracked at all (excluded, not just unstaged).

- [ ] **Step 3: Write `members/alex_wu/notes.md`**

```markdown
# Alex Wu — working notes

## Stage 0 decisions
- Execution moved to Google Colab (T4, CUDA) instead of running locally on this
  Mac (Apple M4). Local M4/MPS was validated as feasible (24GB unified memory,
  matches the team's own docs/setup.md MPS validation) but Colab was chosen
  instead — keeps the laptop free, and gets real CUDA which is closer to the
  project's actual A100/H100 target than MPS is.
- Colab is a runner, not an editor: `members/alex_wu/notebooks/colab_runner.ipynb`
  only clones the repo, syncs deps, and runs already-committed, already-tested
  `.py` files. All real logic lives in git as normal Python, not notebook cells,
  so git history stays clean and the code is reusable outside Colab too.
- GitHub access from Colab uses a token stored in Colab Secrets (`GITHUB_TOKEN`),
  never pasted into a cell — a token embedded in a notebook cell/output becomes
  part of committed history.
- CarDD: official written authorization received from Xinkuang Wang (CarDD
  corresponding author) on 2026-09-15. Imported locally via
  `vlm_jspace.data.acquire.import_cardd` into `~/datasets/CarDD` (permanent,
  outside the repo), and separately re-imported into Colab's ephemeral
  `/content/cardd_root` each session by re-uploading the archive — deliberately
  *not* mounting Google Drive for this, to avoid leaving a persistent copy of
  licensed data on third-party cloud storage without confirming that's allowed
  under the CarDD license. Revisit if repeat uploads become too slow.
- The authorization email itself is saved locally at `members/alex_wu/private/`
  and excluded via `.git/info/exclude` — never committed.
- Retired the original mirror-based `download_dataset.py` (HuggingFace
  `harpreetsahota/CarDD`) and the original `stage0_setup.ipynb`, both superseded
  by the team's real import pipeline and `colab_runner.ipynb` + `stage0_cardd_baseline.py`.

## Next
- Stage 1 (Jacobian computation) depends on the team's `src/vlm_jspace/lens/`
  work landing — not started yet.
```

- [ ] **Step 4: Commit and push**

```bash
git add members/alex_wu/notes.md
git commit -m "docs(alex-wu): record stage 0 setup decisions"
git push origin alex-wu
git log --oneline main..alex-wu
git status
```

Expected final `git status`: clean. `git log` shows the commits from Tasks 4, 5, 7 (notebook), and 8.

---

## Self-review

- **Spec coverage:** branch creation and personal folder — already exist from the prior turn; file placement — Task 3 retires both misplaced artifacts, Task 4 places the real script, Task 7 places a thin Colab notebook; "don't touch teammate's stuff" — every task only ever touches `members/alex_wu/**` plus one local-only `.git/info/exclude` line; "don't commit data/zip/handoff/credentials" — Tasks 2, 3, 6, 8; "go with Colab" — Task 7 runs the GPU-dependent steps there while Tasks 1/4 keep the fast dev loop local; "how to git-control Colab" — Task 6 (push branch first) + Task 7 (clone/pull in Colab, thin notebook, token via Secrets, clear outputs before commit) directly implements what was discussed; "not rough, written to be extended" — Task 4's module has real types, real tests, and documented seams for later stages to reuse.
- **Placeholder scan:** none — every step has literal commands, complete file contents, or exact cell contents.
- **Type consistency:** `pick_sample_image(split: CardDSplit, *, index: int = 0) -> CardDImage` and `resolve_device(name: str) -> torch.device` are used identically in the test file and the implementation; `LABEL_FREE_PROMPT: str` likewise.
