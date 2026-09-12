"""Offline command-line interface for the research package."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from .config import ConfigError, load_config

UNAVAILABLE_COMMANDS = ("baseline", "lens", "jspace", "intervene", "evaluate")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vlm-jspace",
        description="Offline tools for reproducible VLM J-Space research.",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/smoke.toml"), help="TOML configuration path"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Inspect the local Python/PyTorch/CUDA environment")
    doctor.add_argument("--require-cuda", action="store_true")
    data = commands.add_parser("data", help="Check local data or emit a synthetic smoke record")
    data.add_argument("--synthetic", action="store_true", help="Use no licensed or external data")
    for name in UNAVAILABLE_COMMANDS:
        commands.add_parser(name, help="Reserved for a later roadmap issue")
    return parser


def _data_command(config_path: Path, synthetic: bool, environ: Mapping[str, str] | None) -> int:
    config = load_config(config_path, environ=environ)
    if synthetic:
        from .artifacts import create_synthetic_run

        manifest = create_synthetic_run(
            config,
            ("vlm-jspace", "--config", str(config_path), "data", "--synthetic"),
            repo_root=Path.cwd(),
        )
        print(
            json.dumps(
                {
                    "record_type": "synthetic_smoke",
                    "run_id": manifest.run_id,
                    "synthetic": True,
                    "status": manifest.status,
                    "seed": config.run.seed,
                },
                sort_keys=True,
            )
        )
        return 0
    if config.paths.cardd_root is None or not config.paths.cardd_root.is_dir():
        print("error: CARDD_ROOT is not configured as an existing directory", file=sys.stderr)
        return 2
    print("error: real data loading is not implemented yet (tracked by issue #10)", file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "data":
            return _data_command(args.config, args.synthetic, environ)
        if args.command == "doctor":
            from .doctor import main as doctor_main

            return doctor_main(["--require-cuda"] if args.require_cuda else [])
        print(f"error: {args.command} is not implemented yet", file=sys.stderr)
        return 2
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
