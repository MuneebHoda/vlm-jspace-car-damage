#!/usr/bin/env python3
"""Compatibility wrapper for the packaged read-only environment check.

Run: uv run python scripts/environment_preflight.py [--require-cuda]
The JSON report is a diagnostic, not proof that Qwen or J-lens will fit/run.
Review environment metadata before sharing. Redirect output to a local file;
do not commit hardware reports, licensed data, weights, or credentials.
"""

from vlm_jspace.doctor import main

if __name__ == "__main__":
    raise SystemExit(main())
