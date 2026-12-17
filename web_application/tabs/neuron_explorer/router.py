"""Neuron explorer tab: four steps against one image -- (1) find & match a
live neuron ranking against the offline stable list, each candidate's
promote/suppress direction (real solo-ablation, not just gradient sign),
and the model's own unprimed baseline self-explanation, all from one job;
(2) close the neurons you pick and measure the real effect; (3) auto-sweep
to find the smallest set that flips the answer; (4) apply that set to a
sample of the whole class. Picking neurons (the chip grid / numeric list
under step 1's result) is pure UI state shared by steps 2 and 3 -- no
model call runs until step 2 or 3 is explicitly started. This rebuilds
demo_server.py's feature set (including its self-explanation channel and
its background-job pattern for slow steps) behind the tool's shared
model-backend interface instead of its own standalone HTTPServer.
demo_server.py's own step boundaries split the forced-choice answer
(step 1) from the self-explanation (its step 2a) into two separate model
calls; here they're combined into step 1 instead, since there's no reason
they need to stay apart. demo_server.py stays as-is in
alex_other_research/private/, untouched, as a reference.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from shared.scratch_neuron_heatmap_demo import load_merged_neuron_lists
from web_application.datasets import DEFAULT_DATASET
from web_application.model_backend import (
    BATCH_RANDOM_SEED,
    CLASSES,
    DEFAULT_LAYER,
    N_RANDOM_DRAWS,
    JobCancelled,
    LocalQwenBackend,
    sample_random_neuron_ids,
)
from web_application.tabs import TabSpec
from web_application.tabs.neuron_explorer.jobs import cancel_job, get_job, start_job

router = APIRouter()
STATIC_DIR = Path(__file__).parent / "static"


def _backend(request: Request) -> LocalQwenBackend:
    return request.app.state.model_backend  # type: ignore[no-any-return]


def _stable_neuron_overlap(
    target_class: str, live_neuron_ids: list[int], layer: int = DEFAULT_LAYER
) -> dict:
    """Compares a live, per-photo neuron ranking against the offline,
    pre-verified "stable neuron list" for this class (stage3f, the same
    source demo_server.py's "Find & match" step used) -- answers "is this
    photo's own ranking the same batch of neurons we already established
    matters for this class, or something different?" Returns an empty
    stable list (not an error) for a class/layer the offline data doesn't
    cover, since that's a legitimate, displayable state, not a bug.
    """
    neuron_data = load_merged_neuron_lists()
    class_data = neuron_data.get(target_class, {}).get(str(layer), {})
    stable = sorted(class_data.get("stable_neurons", []))
    live = sorted(live_neuron_ids)
    overlap = sorted(set(live) & set(stable))
    union = set(live) | set(stable)
    jaccard = len(overlap) / len(union) if union else 0.0
    return {
        "stable_neurons": stable,
        "overlap": overlap,
        "overlap_count": len(overlap),
        "stable_count": len(stable),
        "jaccard": round(jaccard, 3),
    }


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/api/classes")
def list_classes() -> JSONResponse:
    return JSONResponse({"classes": CLASSES})


@router.get("/api/images")
def list_images(damage_class: str) -> JSONResponse:
    return JSONResponse({"identities": DEFAULT_DATASET.images_for_class(damage_class)})


@router.get("/api/photo")
def photo(identity: str) -> Response:
    """Raw PNG bytes for a photo, resized for a quick preview -- no model
    involved, just a file read + resize, so the browser can show the real
    picture the instant the dropdown changes, same as demo_server.py's
    /photo endpoint, instead of only showing the identity string.
    """
    image = DEFAULT_DATASET.load_image(identity)
    image = image.copy()
    image.thumbnail((400, 400))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


def _run_rank(
    backend: LocalQwenBackend, identity: str, damage_class: str, top_k: int, log, should_cancel
) -> dict:
    log(f"loading photo {identity} and asking the model what kind of damage this is...")
    image = DEFAULT_DATASET.load_image(identity)
    baseline = backend.predict(image)
    predicted = max(baseline, key=lambda c: baseline[c])
    log(
        f"model's forced-choice answer: {predicted!r} (target class for this run is {damage_class!r})"  # noqa: E501
    )
    log(
        f"running ONE backward pass to rank this photo's own top {top_k} neurons live (not a lookup)..."  # noqa: E501
    )
    log(
        f"checking each of the {top_k} candidates individually -- gradient magnitude alone can't tell us which direction a neuron pushes, so each one gets its own solo-ablation forward pass:"  # noqa: E501
    )
    scores = backend.rank_neurons(
        image, target_class=damage_class, top_k=top_k, log=log, should_cancel=should_cancel
    )
    neuron_ids = [s.neuron_id for s in scores]
    n_supportive = sum(1 for s in scores if s.delta > 0)
    log(
        f"checked {len(scores)} neurons individually: {n_supportive} supportive (promote), {len(scores) - n_supportive} inhibitory (suppress)"  # noqa: E501
    )
    log(
        "comparing this photo's live ranking against the neurons found offline, earlier, for this class..."  # noqa: E501
    )
    stable_comparison = _stable_neuron_overlap(damage_class, neuron_ids)
    log(
        f"live top-{top_k} vs. stable list: {stable_comparison['overlap_count']}/"
        f"{stable_comparison['stable_count']} overlap (jaccard={stable_comparison['jaccard']})"
    )
    baseline_explanation = _explanation_payload(backend, identity, [], log)
    return {
        "layer": DEFAULT_LAYER,
        "baseline": baseline,
        "neurons": [
            {
                "id": s.neuron_id,
                "delta": s.delta,
                "role": "supportive" if s.delta > 0 else "inhibitory",
            }
            for s in scores
        ],
        "stable_comparison": stable_comparison,
        "baseline_explanation": baseline_explanation,
    }


@router.post("/api/rank/start")
async def rank_start(request: Request) -> JSONResponse:
    payload = await request.json()
    identity = payload["identity"]
    damage_class = payload["damage_class"]
    top_k = int(payload.get("top_k", 20))
    backend = _backend(request)
    result = start_job(
        lambda log, add_partial, should_cancel: _run_rank(
            backend, identity, damage_class, top_k, log, should_cancel
        )
    )
    status_code = 409 if "error" in result else 200
    return JSONResponse(result, status_code=status_code)


def _run_batch(
    backend: LocalQwenBackend,
    damage_class: str,
    neuron_ids: list[int],
    sample_size: int,
    log,
    should_cancel,
) -> dict:
    """Apply one closed-neuron set to a sample of a whole class, same
    baseline-correct-only + random-control methodology as
    scratch_confusion_neuron_probe.py, just smaller (fewer images, fewer
    random draws) so a run finishes in a reasonable time. Runs as a
    background job (see jobs.py): this is the exact call that blocked every
    other tab/request for several minutes the first time it ran directly in
    an endpoint, since one closed set against 15-25 images means up to 5
    model calls per image.
    """
    pool_total = DEFAULT_DATASET.pool_size_for_class(damage_class)
    identities = DEFAULT_DATASET.pool_for_class(damage_class, sample_size)
    closed = {DEFAULT_LAYER: neuron_ids}

    rng = random.Random(BATCH_RANDOM_SEED)
    per_image = []
    n_baseline_correct = 0
    n_flipped_targeted = 0
    n_random_flips = 0
    n_random_draws = 0

    log(f"sampling {len(identities)} of {pool_total} {damage_class!r} images...")
    for i, identity in enumerate(identities, start=1):
        if should_cancel():
            log(f"cancelled before image {i}/{len(identities)}")
            raise JobCancelled()
        log(f"[{i}/{len(identities)}] {identity}: running baseline...")
        image = DEFAULT_DATASET.load_image(identity)
        prepared = backend.prepare(
            image
        )  # vision encoder runs once, reused for every condition below

        baseline_logprobs = backend.predict_prepared(prepared)
        baseline_top = max(baseline_logprobs, key=lambda c: baseline_logprobs[c])
        if baseline_top != damage_class:
            log(f"[{i}/{len(identities)}] {identity}: baseline wasn't {damage_class!r}, skipping")
            per_image.append({"identity": identity, "baseline_correct": False})
            continue
        n_baseline_correct += 1

        targeted_logprobs = backend.predict_prepared(prepared, closed_neurons=closed)
        targeted_top = max(targeted_logprobs, key=lambda c: targeted_logprobs[c])
        flipped = targeted_top != damage_class
        n_flipped_targeted += int(flipped)
        log(
            f"[{i}/{len(identities)}] {identity}: {'flipped to ' + targeted_top if flipped else 'held'}"  # noqa: E501
        )

        draw_results = []
        exclude = set(neuron_ids)
        for _ in range(N_RANDOM_DRAWS):
            random_set = sample_random_neuron_ids(rng, exclude, len(neuron_ids))
            random_logprobs = backend.predict_prepared(
                prepared, closed_neurons={DEFAULT_LAYER: random_set}
            )
            random_top = max(random_logprobs, key=lambda c: random_logprobs[c])
            random_flipped = random_top != damage_class
            n_random_draws += 1
            n_random_flips += int(random_flipped)
            draw_results.append(random_flipped)

        per_image.append(
            {
                "identity": identity,
                "baseline_correct": True,
                "flipped": flipped,
                "after_top_class": targeted_top,
                "random_control_flips": sum(draw_results),
                "random_control_draws": len(draw_results),
            }
        )

    log("done")
    return {
        "damage_class": damage_class,
        "pool_total": pool_total,
        "sample_size": len(identities),
        "n_baseline_correct": n_baseline_correct,
        "targeted": {"n_flipped": n_flipped_targeted, "n_testable": n_baseline_correct},
        "random_control": {"n_flipped": n_random_flips, "n_draws": n_random_draws},
        "per_image": per_image,
    }


@router.post("/api/batch/start")
async def batch_start(request: Request) -> JSONResponse:
    payload = await request.json()
    damage_class = payload["damage_class"]
    neuron_ids = [int(n) for n in payload.get("neuron_ids", [])]
    sample_size = int(payload.get("sample_size", 15))
    if not neuron_ids:
        return JSONResponse({"error": "pick at least one neuron to close first"}, status_code=400)
    backend = _backend(request)
    result = start_job(
        lambda log, add_partial, should_cancel: _run_batch(
            backend, damage_class, neuron_ids, sample_size, log, should_cancel
        )
    )
    status_code = 409 if "error" in result else 200
    return JSONResponse(result, status_code=status_code)


def _explanation_payload(
    backend: LocalQwenBackend, identity: str, closed_ids: list[int], log
) -> str:
    image = DEFAULT_DATASET.load_image(identity)
    closed = {DEFAULT_LAYER: closed_ids} if closed_ids else None
    label = f"with {len(closed_ids)} neuron(s) closed" if closed_ids else "with neurons all intact"
    log(f"asking it to pick + explain, not primed with any prior answer -- {label}...")
    text = backend.generate_explanation(image, closed_neurons=closed)
    log(f'model says: "{text[:80]}{"..." if len(text) > 80 else ""}"')
    return text


def _measure_closed_set(
    backend: LocalQwenBackend, identity: str, neuron_ids: list[int], log
) -> dict:
    image = DEFAULT_DATASET.load_image(identity)
    prepared = backend.prepare(image)
    log("running baseline, no neurons closed, all 6 classes...")
    baseline_logprobs = backend.predict_prepared(prepared)
    baseline_top = max(baseline_logprobs, key=lambda c: baseline_logprobs[c])
    for cls, val in baseline_logprobs.items():
        log(f"  {cls}: {val:.4f}")

    log(f"closing the {len(neuron_ids)} neuron(s) you picked: {neuron_ids}...")
    closed = {DEFAULT_LAYER: neuron_ids}
    ablated_logprobs = backend.predict_prepared(prepared, closed_neurons=closed)
    ablated_top = max(ablated_logprobs, key=lambda c: ablated_logprobs[c])
    for cls, val in ablated_logprobs.items():
        log(f"  {cls}: {baseline_logprobs[cls]:.4f} -> {val:.4f}")
    flipped = ablated_top != baseline_top
    log(
        f"done -- {baseline_top!r} probability: {baseline_logprobs[baseline_top]:.4f} -> {ablated_logprobs[baseline_top]:.4f}"  # noqa: E501
    )

    log("with those neurons still closed: does the forced-choice classification change?")
    log(f"  model now answers: {ablated_top!r} ({'flipped' if flipped else 'held'})")

    explanation = _explanation_payload(backend, identity, neuron_ids, log)
    return {
        "identity": identity,
        "neuron_ids": neuron_ids,
        "baseline_logprobs": baseline_logprobs,
        "ablated_logprobs": ablated_logprobs,
        "baseline_top_class": baseline_top,
        "ablated_top_class": ablated_top,
        "flipped": flipped,
        "ablated_explanation": explanation,
    }


@router.post("/api/close-selected/start")
async def close_selected_start(request: Request) -> JSONResponse:
    payload = await request.json()
    identity = payload["identity"]
    neuron_ids = [int(n) for n in payload.get("neuron_ids", [])]
    if not neuron_ids:
        return JSONResponse({"error": "pick at least one neuron to close first"}, status_code=400)
    backend = _backend(request)
    result = start_job(
        lambda log, add_partial, should_cancel: _measure_closed_set(
            backend, identity, neuron_ids, log
        )
    )
    status_code = 409 if "error" in result else 200
    return JSONResponse(result, status_code=status_code)


@router.post("/api/auto-flip/start")
async def auto_flip_start(request: Request) -> JSONResponse:
    """Step 2c: takes the supportive neurons from step 1's ranking (already
    sorted by |delta|, biggest first -- the order that order theory says
    should flip the answer fastest) and closes one more each round,
    running the SAME full check _measure_closed_set does, until the
    forced-choice answer flips or the list runs out. Every round's result
    streams back as a partial result, not just the final one.
    """
    payload = await request.json()
    identity = payload["identity"]
    supportive_ids = [int(n) for n in payload.get("supportive_neuron_ids", [])]
    if not supportive_ids:
        return JSONResponse({"error": "no supportive neurons to sweep"}, status_code=400)
    backend = _backend(request)

    def run(log, add_partial, should_cancel) -> dict:
        log(f"auto-sweeping {len(supportive_ids)} supportive neuron(s), biggest |delta| first...")
        rounds = []
        for k in range(1, len(supportive_ids) + 1):
            if should_cancel():
                log(f"cancelled before round {k}/{len(supportive_ids)}")
                raise JobCancelled()
            selected = supportive_ids[:k]
            log(f"--- round {k}/{len(supportive_ids)}: closing {selected} ---")
            round_result = _measure_closed_set(backend, identity, selected, log)
            rounds.append(round_result)
            add_partial(round_result)
            if round_result["flipped"]:
                log(f"flipped after {k} neuron(s) -- stopping here")
                break
        else:
            log(f"never flipped, even after closing all {len(supportive_ids)} supportive neuron(s)")
        return {"identity": identity, "rounds": rounds}

    result = start_job(run)
    status_code = 409 if "error" in result else 200
    return JSONResponse(result, status_code=status_code)


@router.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> JSONResponse:
    job = get_job(job_id)
    if job is None:
        return JSONResponse({"error": "unknown job_id"}, status_code=404)
    return JSONResponse(job)


@router.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> JSONResponse:
    """Cooperative cancel: flags the job and returns immediately. The job
    only actually stops at its next checkpoint (between neurons in step 1's
    rank, between rounds in auto-flip) -- an already-running forward or
    generate call still finishes first, since there's no safe way to
    interrupt a torch call from outside its own thread."""
    ok = cancel_job(job_id)
    if not ok:
        return JSONResponse({"error": "job not found or already finished"}, status_code=404)
    return JSONResponse({"ok": True})


TAB = TabSpec(slug="neuron-explorer", title="Neuron Explorer", router=router, static_dir=STATIC_DIR)
