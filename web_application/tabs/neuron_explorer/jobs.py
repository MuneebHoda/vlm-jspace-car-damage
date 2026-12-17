"""Background job queue for Neuron Explorer's slower, multi-step actions
(check directions, close & measure, auto-flip) -- each involves one or more
real model.generate() calls, too slow to finish inside one blocking HTTP
request without leaving the page staring at nothing. Mirrors
demo_server.py's JOBS/start_job pattern: the frontend polls for incremental
log lines and partial results instead of waiting on a single response.

Shares web_application.model_backend.MODEL_BUSY_LOCK with every direct (non-job)
endpoint in every tab -- a job and a direct call must never touch the model
at the same time (see that module's docstring for why). A second start
while one job is already running gets an immediate "busy" error, not a
queued job -- same choice demo_server.py made, so a stray double-click
can't silently stack up GPU work.

Cancellation is cooperative, not preemptive: a job can only stop between
discrete steps (one neuron's solo-ablation check, one auto-flip round),
not mid-call -- a single already-in-flight forward/generate pass still
runs to completion, since there is no safe way to interrupt a torch call
from another thread. cancel_job() just sets a flag; run_fn is responsible
for checking should_cancel() at its own natural checkpoints and raising
JobCancelled (web_application.model_backend.JobCancelled) to stop early.

Single global JOBS dict, no per-session scoping: this tool is used by one
presenter at a time (see web_application/docs/neuron-tool-architecture.md), not many
concurrent users.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from typing import Any

from web_application.model_backend import MODEL_BUSY_LOCK, JobCancelled

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

RunFn = Callable[[Callable[[str], None], Callable[[dict], None], Callable[[], bool]], dict]


def start_job(run_fn: RunFn) -> dict[str, Any]:
    """run_fn(log, add_partial, should_cancel) -> result. Launches run_fn in
    a background thread and returns {"job_id": ...} immediately, or
    {"error": ...} if the model is already busy with another job or direct
    request.
    """
    if not MODEL_BUSY_LOCK.acquire(blocking=False):
        return {"error": "the model is busy with another request -- wait for it to finish"}

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {
            "log": [],
            "done": False,
            "result": None,
            "error": None,
            "partial_results": [],
            "cancel_requested": False,
        }

    def log(message: str) -> None:
        with JOBS_LOCK:
            JOBS[job_id]["log"].append(message)

    def add_partial(partial: dict[str, Any]) -> None:
        with JOBS_LOCK:
            JOBS[job_id]["partial_results"].append(partial)

    def should_cancel() -> bool:
        with JOBS_LOCK:
            return bool(JOBS[job_id]["cancel_requested"])

    def worker() -> None:
        try:
            result = run_fn(log, add_partial, should_cancel)
            with JOBS_LOCK:
                JOBS[job_id]["result"] = result
                JOBS[job_id]["done"] = True
        except JobCancelled:
            with JOBS_LOCK:
                JOBS[job_id]["error"] = "cancelled"
                JOBS[job_id]["done"] = True
        except Exception as exc:  # noqa: BLE001 -- surface any failure to the browser
            with JOBS_LOCK:
                JOBS[job_id]["error"] = str(exc)
                JOBS[job_id]["done"] = True
        finally:
            MODEL_BUSY_LOCK.release()

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


def get_job(job_id: str) -> dict[str, Any] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return dict(job) if job else None


def cancel_job(job_id: str) -> bool:
    """Marks a still-running job for cancellation. Returns False if the
    job_id is unknown or the job already finished (nothing to cancel)."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None or job["done"]:
            return False
        job["cancel_requested"] = True
        return True
