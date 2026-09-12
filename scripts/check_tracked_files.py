#!/usr/bin/env python3
"""Reject tracked local artifacts, credential files, and oversized binaries.

Run from the repository root: uv run python scripts/check_tracked_files.py
"""

from pathlib import Path

from vlm_jspace.tracked_files import main

if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parents[1]))
