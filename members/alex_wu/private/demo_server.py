"""Demo prototype (not a project stage, no TDD needed -- presentation
tooling): a small local web server for the LIVE, interactive version of
Demo1+2 (live neuron ranking + ablation proof) and Demo3 (self-explanation
vs measured evidence). Loads the model ONCE at startup, then serves a
single-page frontend that lets you pick a class/photo and watch the real
computation run live in the browser -- no page reload, no pre-baked
output. Pure Python standard library (http.server) on purpose: this is
throwaway demo tooling in a git-ignored directory, not worth adding a web
framework dependency to the shared project environment for.

Usage:
    uv run python -m members.alex_wu.private.demo_server
    then open http://localhost:8765 in a browser.
"""

from __future__ import annotations

import base64
import io
import json
import math
import threading
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

import torch
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3a_neuron_attribution import top_k_neuron_indices
from members.alex_wu.experiments.stage3e_two_word_neuron_attribution import (
    joint_ablate_neurons_logprob,
    joint_neuron_gradients,
)
from members.alex_wu.private.scratch_neuron_heatmap_demo import (
    DEMO_LAYER,
    TARGET_TOKEN_SEQUENCES,
    load_merged_neuron_lists,
    predict_class,
)
from members.alex_wu.private.scratch_photo_prescreen import SAFE_DEMO_PHOTOS
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

PORT = 8765

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class DemoState:
    """Everything loaded once at server startup -- the model stays resident
    in memory across requests; re-loading it per click would make the live
    demo unusably slow (10-20s just to load weights)."""

    def __init__(self) -> None:
        config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
        if config.paths.cardd_root is None:
            raise SystemExit("set CARDD_ROOT before running the demo server")
        self.cardd_root = Path(config.paths.cardd_root)
        self.device = resolve_device(config.model.device)
        dtype = _TORCH_DTYPES[config.model.dtype]
        self.processor = load_qwen_processor(PINNED_QWEN_3B)
        self.model = load_qwen_model(PINNED_QWEN_3B, device=self.device, dtype=dtype)
        self.architecture = inspect_qwen_architecture(self.model)
        self.tokenizer = self.processor.tokenizer  # type: ignore[attr-defined]
        self.neuron_data = load_merged_neuron_lists()
        self.split = load_cardd_split(config.paths.cardd_root, "validation")

        labels = ", ".join(f'"{lbl}"' for lbl in CLASS_PROXY_WORDS)
        self.prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
        print("model loaded -- ready for live requests")


def image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# Caches step 1's (find-and-match) computation so step 2 (ablate-and-measure)
# can reuse the SAME prepared input and the SAME live top-20 instead of
# recomputing them -- these are two separate, sequential demo beats, not
# one combined view. Single global slot: this tool is used by one
# presenter at a time, not multiple concurrent users.
LAST_FIND: dict[str, Any] = {}

# Caches step 2a's per-neuron deltas (full float precision, not the
# rounded dict sent to the frontend) so step 2c (auto-sweep for the flip
# point) can reuse them without recomputing the whole sign-check.
LAST_CHECK_SIGNS: dict[str, Any] = {}


def find_image(state: DemoState, identity: str):
    return next(img for img in state.split.images if img.identity == identity)


def load_photo_preview_png(state: DemoState, identity: str) -> bytes:
    """Raw PNG bytes for a photo, resized for a quick preview -- no model
    involved, just a file read, so the browser can show it the instant the
    dropdown changes instead of waiting for step 1 to run."""
    image_info = find_image(state, identity)
    pil_image = Image.open(state.cardd_root / image_info.relative_path).convert("RGB")
    pil_image.thumbnail((400, 400))
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()


def compute_sign_deltas(
    state: DemoState,
    prepared: Any,
    predicted_tok_ids: list[int],
    neurons: list[int],
    log: Callable[[str], None],
) -> dict[int, float]:
    """For each neuron, checks (forward-only, cheap) how much closing it
    ALONE moves the predicted class's joint log-probability:
    baseline_logprob - solo_logprob. Positive = "promoting" (closing it
    lowers the probability, the expected direction); negative =
    "suppressing" (closing it raises the probability instead); the
    MAGNITUDE is how big that one neuron's individual effect is, not just
    its direction. |gradient| ranking alone can't tell any of this apart
    -- promoting and suppressing neurons land in the same top-20 list,
    and so do big and small individual effects.
    """
    baseline_logprob = joint_ablate_neurons_logprob(
        state.model,
        prepared,
        state.architecture,
        layer=DEMO_LAYER,
        neuron_indices=[],
        target_token_ids=predicted_tok_ids,
        device=state.device,
    )
    deltas: dict[int, float] = {}
    for i, neuron in enumerate(neurons, start=1):
        solo_logprob = joint_ablate_neurons_logprob(
            state.model,
            prepared,
            state.architecture,
            layer=DEMO_LAYER,
            neuron_indices=[neuron],
            target_token_ids=predicted_tok_ids,
            device=state.device,
        )
        delta = baseline_logprob - solo_logprob
        deltas[neuron] = delta
        direction = "promotes" if delta > 0 else "suppresses"
        log(
            f"  [{i}/{len(neurons)}] layer {DEMO_LAYER}, neuron {neuron}: "
            f"forward pass -> {direction} (delta={delta:+.4f})"
        )
    promoting = sum(1 for d in deltas.values() if d > 0)
    log(
        f"checked {len(neurons)} neurons individually: "
        f"{promoting} promote, {len(neurons) - promoting} suppress"
    )
    return deltas


def ablated_generate(
    state: DemoState,
    neuron_indices: list[int],
    inputs: dict[str, Any],
    max_new_tokens: int,
) -> Tensor:
    """Runs model.generate() with `neuron_indices` zeroed at EVERY
    generation step (not just a single forward pass, the way
    joint_ablate_neurons_logprob reads one fixed answer's probability) --
    needed to see whether the model's own free-text output actually
    changes once those neurons are gone, not just a logit.
    """
    mlp = cast(nn.Module, state.architecture.decoder_blocks[DEMO_LAYER].mlp)
    down_proj = cast(nn.Module, mlp.down_proj)
    index_tensor = torch.tensor(neuron_indices, dtype=torch.long)

    def zero_neurons(_module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        ablated = args[0].clone()
        ablated[..., index_tensor] = 0.0
        return (ablated, *args[1:])

    handle = down_proj.register_forward_pre_hook(zero_neurons)
    try:
        with torch.no_grad():
            generate = cast(Any, state.model.generate)
            return cast(Tensor, generate(**inputs, max_new_tokens=max_new_tokens))
    finally:
        handle.remove()


# Deliberately does NOT reference any prior answer -- a leading prompt
# like "you said it looks like X, explain why" would just make the model
# justify a premise we handed it, not report what it actually thinks.
# Names the same 6 labels Step 1's forced-choice prompt uses (so the
# answer is directly comparable to it) but asks for the pick AND the
# reasoning in the SAME, unprimed generation -- editable from the UI,
# this is just the default text that box starts with.
DEFAULT_DESCRIBE_DAMAGE_PROMPT = (
    "Look at the damage on the car in this image. Choose ONE of these "
    "damage types -- crack, dent, scratch, glass shatter, lamp broken, "
    "tire flat -- and in one or two short sentences, explain what about "
    "the image makes you think that."
)


def describe_damage(
    state: DemoState,
    pil_image: Image.Image,
    neuron_indices: list[int] | None,
    prompt_text: str,
) -> str:
    """One generation -- classification and reasoning together, not a
    follow-up primed with an answer from a separate call. prompt_text is
    whatever the presenter has in the UI's editable prompt box (defaults
    to DEFAULT_DESCRIBE_DAMAGE_PROMPT). neuron_indices = None runs the
    normal model; a list closes those neurons throughout this generation
    too (see ablated_generate)."""
    prepared = prepare_qwen_input(state.processor, state.model.config, prompt_text, image=pil_image)
    prepared_dev = prepared.on(state.device)
    input_length = prepared_dev["input_ids"].shape[1]
    if neuron_indices is None:
        with torch.no_grad():
            generate = cast(Any, state.model.generate)
            generated = cast(Tensor, generate(**prepared_dev, max_new_tokens=80))
    else:
        generated = ablated_generate(state, neuron_indices, prepared_dev, max_new_tokens=80)
    text = state.tokenizer.batch_decode(generated[:, input_length:], skip_special_tokens=True)[0]
    return text.strip()


def run_find(state: DemoState, identity: str, log: Callable[[str], None]) -> dict[str, Any]:
    """Step 1 of the demo: (a) we already found a stable set of neurons for
    each class offline (the pre-verified list); (b) here, LIVE, on a new
    photo, we recompute that ranking from scratch and check whether it
    hits the same list. Caches the prepared input + live ranking in
    LAST_FIND so step 2 (run_ablate) can reuse them without recomputing.
    """
    log(f"loading photo {identity} and asking the model what kind of damage this is...")
    image_info = find_image(state, identity)
    pil_image = Image.open(state.cardd_root / image_info.relative_path).convert("RGB")
    prepared = prepare_qwen_input(
        state.processor, state.model.config, state.prompt, image=pil_image
    )

    predicted_raw = predict_class(
        state.model, state.processor, state.tokenizer, prepared, state.device
    )
    predicted_class = next((c for c in CLASS_PROXY_WORDS if c == predicted_raw), None)
    if predicted_class is None:
        predicted_class = next((c for c in CLASS_PROXY_WORDS if c in predicted_raw), None)
    if predicted_class is None or predicted_class not in state.neuron_data:
        raise ValueError(f"model's answer {predicted_raw!r} wasn't a usable class")
    log(f"model answered {predicted_raw!r} -> matched class {predicted_class!r}")

    verified = sorted(state.neuron_data[predicted_class][str(DEMO_LAYER)]["stable_neurons"])
    target_token_ids = TARGET_TOKEN_SEQUENCES[predicted_class]
    log(
        f"loaded the {len(verified)} neurons found offline to play the biggest role in "
        f"{predicted_class!r} decisions -- checking if this photo lands on the same ones"
    )

    log("running ONE backward pass to rank THIS photo's own neurons live (not a lookup)...")
    with torch.enable_grad():
        live_gradients = joint_neuron_gradients(
            state.model,
            prepared,
            state.architecture,
            layer=DEMO_LAYER,
            target_token_ids=target_token_ids,
            device=state.device,
        )
    live_top20 = top_k_neuron_indices(live_gradients, 20)
    overlap = sorted(set(live_top20) & set(verified))
    jaccard = (
        len(overlap) / len(set(live_top20) | set(verified)) if (live_top20 or verified) else 0.0
    )
    log(
        f"live top-20 computed -- overlap with the pre-verified list: "
        f"{len(overlap)}/{len(verified)} (jaccard={jaccard:.2f})"
    )

    LAST_FIND.clear()
    LAST_FIND.update(
        {
            "identity": identity,
            "prepared": prepared,
            "pil_image": pil_image,
            "predicted_class": predicted_class,
            "live_top20": live_top20,
        }
    )

    return {
        "identity": identity,
        "input_photo": image_to_data_url(pil_image.copy().resize((320, 320))),
        "predicted_class": predicted_class,
        "verified": verified,
        "live_top20": sorted(live_top20),
        "overlap": overlap,
        "overlap_count": len(overlap),
        "verified_count": len(verified),
        "jaccard": round(jaccard, 3),
    }


def run_check_signs(
    state: DemoState, identity: str, describe_prompt: str, log: Callable[[str], None]
) -> dict[str, Any]:
    """Demo 2, step a: for each of step 1's live top-20 neurons, check
    (forward-only, cheap) whether closing it ALONE raises or lowers the
    predicted class's probability. |gradient| magnitude ranking alone
    can't tell promoting neurons from suppressing ones -- both land in the
    top-20 the same way. Just reports each neuron's direction; nothing is
    actually closed yet. Reuses step 1's cached prepared input and
    live_top20 (not recomputed).
    """
    if LAST_FIND.get("identity") != identity:
        raise ValueError("run step 1 (find & match) for this photo first")
    prepared = LAST_FIND["prepared"]
    predicted_class = LAST_FIND["predicted_class"]
    live_top20 = LAST_FIND["live_top20"]
    predicted_tok_ids = TARGET_TOKEN_SEQUENCES[predicted_class]

    log(
        f"checking each of the {len(live_top20)} neurons individually -- "
        "|gradient| magnitude alone doesn't tell us which direction a neuron pushes..."
    )
    deltas = compute_sign_deltas(state, prepared, predicted_tok_ids, live_top20, log)
    neurons = [
        {"id": n, "promotes": deltas.get(n, 0.0) > 0, "delta": round(deltas.get(n, 0.0), 4)}
        for n in sorted(live_top20)
    ]

    log("asking it to pick + explain, not primed with any prior answer -- neurons all intact...")
    pil_image = LAST_FIND["pil_image"]
    self_explanation = describe_damage(state, pil_image, None, describe_prompt)
    log(f'model says: "{self_explanation[:80]}..."')

    LAST_CHECK_SIGNS.clear()
    LAST_CHECK_SIGNS.update({"identity": identity, "deltas": deltas})

    return {
        "identity": identity,
        "predicted_class": predicted_class,
        "neurons": neurons,
        "self_explanation": self_explanation,
    }


def run_close_selected(
    state: DemoState,
    identity: str,
    selected: list[int],
    describe_prompt: str,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Demo 2, step b: close exactly the neurons the presenter picked by
    hand (from step a's colored cards) and read out every class's
    probability before/after. Reuses step 1's cached prepared input;
    requires step 1 to have just run for this photo.
    """
    if LAST_FIND.get("identity") != identity:
        raise ValueError("run step 1 (find & match) for this photo first")
    prepared = LAST_FIND["prepared"]
    predicted_class = LAST_FIND["predicted_class"]

    log(f"closing the {len(selected)} neuron(s) you picked for {predicted_class!r}...")
    baseline: dict[str, float] = {}
    ablated: dict[str, float] = {}
    for cls, tok_ids in TARGET_TOKEN_SEQUENCES.items():
        baseline_logprob = joint_ablate_neurons_logprob(
            state.model,
            prepared,
            state.architecture,
            layer=DEMO_LAYER,
            neuron_indices=[],
            target_token_ids=tok_ids,
            device=state.device,
        )
        ablated_logprob = joint_ablate_neurons_logprob(
            state.model,
            prepared,
            state.architecture,
            layer=DEMO_LAYER,
            neuron_indices=selected,
            target_token_ids=tok_ids,
            device=state.device,
        )
        baseline[cls] = math.exp(baseline_logprob)
        ablated[cls] = math.exp(ablated_logprob)
        log(f"  {cls}: {baseline[cls]:.4f} -> {ablated[cls]:.4f}")

    log(
        f"done -- {predicted_class!r} probability: "
        f"{baseline[predicted_class]:.4f} -> {ablated[predicted_class]:.4f}"
    )

    log("with those neurons still closed: does the forced-choice classification change?")
    prepared_dev = prepared.on(state.device)
    input_length = prepared_dev["input_ids"].shape[1]
    ablated_class_tokens = ablated_generate(state, selected, prepared_dev, max_new_tokens=16)
    ablated_class_answer = (
        state.tokenizer.batch_decode(
            ablated_class_tokens[:, input_length:], skip_special_tokens=True
        )[0]
        .strip()
        .lower()
    )
    log(f"  model now answers: {ablated_class_answer!r}")

    log("still closed: asking the same pick + explain question again, same as step 2a...")
    pil_image = LAST_FIND["pil_image"]
    ablated_explanation = describe_damage(state, pil_image, selected, describe_prompt)
    log(f'  model now says: "{ablated_explanation[:80]}..."')

    return {
        "identity": identity,
        "predicted_class": predicted_class,
        "neurons_used": selected,
        "baseline": {k: round(v, 4) for k, v in baseline.items()},
        "ablated": {k: round(v, 4) for k, v in ablated.items()},
        "ablated_class_answer": ablated_class_answer,
        "ablated_explanation": ablated_explanation,
    }


def run_auto_flip(
    state: DemoState,
    identity: str,
    describe_prompt: str,
    log: Callable[[str], None],
    on_round: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Demo 2, step c: automates exactly what a presenter does by hand in
    step b, one neuron at a time -- takes step a's promoting neurons
    (closing them is the direction expected to hurt the predicted class),
    biggest |delta| first, and closes the top K for K=1, 2, 3, ..., running
    the SAME full check step b does at each K (probability table, real
    forced-choice regeneration, real self-explanation regeneration -- no
    cheaper shortcut exists, since the thing worth watching change IS that
    full generated story). Stops the instant the forced-choice answer no
    longer matches the baseline predicted class. Reuses step 2a's cached
    deltas; requires step 2a to have just run for this photo. If given,
    on_round(run) fires right after each round finishes -- lets the
    frontend show a run card per round as it completes, not all at once
    at the end.
    """
    if LAST_FIND.get("identity") != identity:
        raise ValueError("run step 1 (find & match) for this photo first")
    if LAST_CHECK_SIGNS.get("identity") != identity:
        raise ValueError("run step 2a (check directions) for this photo first")

    predicted_class = LAST_FIND["predicted_class"]
    deltas = LAST_CHECK_SIGNS["deltas"]
    promoting = sorted((n for n, d in deltas.items() if d > 0), key=lambda n: -deltas[n])

    if not promoting:
        log("none of step 2a's neurons promote this class -- nothing to sweep")
        return {"identity": identity, "predicted_class": predicted_class, "runs": []}

    log(
        f"auto-sweeping {len(promoting)} promoting neuron(s), biggest |delta| first -- "
        "closing one more each round, same full check as step 2b, until the "
        "forced-choice answer flips..."
    )

    runs: list[dict[str, Any]] = []
    for k in range(1, len(promoting) + 1):
        selected = promoting[:k]
        log(f"--- round {k}/{len(promoting)}: closing {selected} ---")
        run = run_close_selected(state, identity, selected, describe_prompt, log)
        runs.append(run)
        if on_round is not None:
            on_round(run)
        if predicted_class not in run["ablated_class_answer"]:
            log(
                f"flipped after {k} neuron(s): {predicted_class!r} -> "
                f"{run['ablated_class_answer']!r} -- stopping here"
            )
            break
    else:
        log(f"never flipped, even after closing all {len(promoting)} promoting neuron(s)")

    return {"identity": identity, "predicted_class": predicted_class, "runs": runs}


PAGE = (Path(__file__).parent / "demo_server_page.html").read_text()

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

# PyTorch's MPS (Apple GPU) backend is not safe for two threads to submit
# work to the same model concurrently -- a real test here crashed the
# whole server process with a low-level Metal assertion failure when a
# second job started while the first was still running. This lock makes
# sure only one job ever touches the model at a time; a second /start
# while one is in flight is refused outright (not queued), so a stray
# double-click can't silently stack up GPU work either.
MODEL_BUSY_LOCK = threading.Lock()


def start_job(
    state: DemoState,
    identity: str,
    mode: str,
    selected: list[int] | None = None,
    describe_prompt: str | None = None,
) -> dict[str, Any]:
    """Launches the real computation in a background thread and returns a
    job id immediately -- the frontend polls /status for that id to get
    incremental progress text AND the final result, instead of staring at
    a spinner for the 1-1.5 minutes a real run takes. A single-threaded
    HTTPServer is fine here: the heavy work happens off the HTTP thread, so
    /status polls keep getting served promptly while it runs.
    """
    if not MODEL_BUSY_LOCK.acquire(blocking=False):
        return {"error": "the model is still busy with a previous request -- wait for it to finish"}

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {
            "log": [],
            "done": False,
            "result": None,
            "error": None,
            "partial_results": [],
        }

    def log(message: str) -> None:
        with JOBS_LOCK:
            JOBS[job_id]["log"].append(message)
        print(f"[job {job_id[:8]}] {message}")

    def add_partial_result(round_result: dict[str, Any]) -> None:
        # lets the frontend render step 2c's run cards one at a time, as
        # each round actually finishes, instead of all at once at the end
        with JOBS_LOCK:
            JOBS[job_id]["partial_results"].append(round_result)

    def worker() -> None:
        try:
            if mode == "find":
                result = run_find(state, identity, log)
            elif mode == "check_signs":
                prompt = describe_prompt or DEFAULT_DESCRIBE_DAMAGE_PROMPT
                result = run_check_signs(state, identity, prompt, log)
            elif mode == "close_selected":
                prompt = describe_prompt or DEFAULT_DESCRIBE_DAMAGE_PROMPT
                result = run_close_selected(state, identity, selected or [], prompt, log)
            elif mode == "auto_flip":
                prompt = describe_prompt or DEFAULT_DESCRIBE_DAMAGE_PROMPT
                result = run_auto_flip(state, identity, prompt, log, on_round=add_partial_result)
            else:
                raise ValueError(f"unknown mode {mode!r}")
            with JOBS_LOCK:
                JOBS[job_id]["result"] = result
                JOBS[job_id]["done"] = True
        except Exception as exc:  # noqa: BLE001 -- surface any failure to the browser
            print(f"[job {job_id[:8]}] error: {exc!r}")
            with JOBS_LOCK:
                JOBS[job_id]["error"] = str(exc)
                JOBS[job_id]["done"] = True
        finally:
            MODEL_BUSY_LOCK.release()

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


def make_handler(state: DemoState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            print(f"[server] {format % args}")

        def _send_json(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                body = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/photos":
                self._send_json(SAFE_DEMO_PHOTOS)
            elif parsed.path == "/config":
                self._send_json(
                    {
                        "default_describe_prompt": DEFAULT_DESCRIBE_DAMAGE_PROMPT,
                        "forced_choice_prompt": state.prompt,
                    }
                )
            elif parsed.path == "/photo":
                identity = parse_qs(parsed.query).get("identity", [None])[0]
                try:
                    body = load_photo_preview_png(state, identity or "")
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except StopIteration:
                    self.send_response(404)
                    self.end_headers()
            elif parsed.path == "/status":
                job_id = parse_qs(parsed.query).get("job_id", [None])[0]
                with JOBS_LOCK:
                    job = JOBS.get(job_id or "")
                    snapshot = dict(job) if job else None
                self._send_json(snapshot or {"error": "unknown job_id"})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/start":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length))
            self._send_json(
                start_job(
                    state,
                    payload["identity"],
                    payload["mode"],
                    payload.get("selected"),
                    payload.get("describe_prompt"),
                )
            )

    return Handler


def main() -> int:
    state = DemoState()
    handler = make_handler(state)
    server = HTTPServer(("localhost", PORT), handler)
    print(f"demo server running -- open http://localhost:{PORT} in a browser")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("shutting down")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
