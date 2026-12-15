"""Offline command-line interface for the research package."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from .config import ConfigError, load_config
from .data.acquire import AcquisitionError, import_cardd, validate_cardd_root

UNAVAILABLE_COMMANDS = ("jspace", "intervene", "evaluate")
RESEARCH_COMMANDS = {
    "smoke": "Six-image real CarDD GPU correctness checks",
    "benchmark": "Measure real-image generation and capture throughput",
    "baseline": "Frozen real CarDD behavioral evaluation and compact captures",
    "grounding": "Original, blank, and exact-input shuffled controls",
    "perturb": "Numerical sensitivity with matched random controls",
    "lens": "Full-width, resumable Jacobian lens fitting",
    "analyze": "Matched ordinary/Jacobian readouts and base-image bootstrap",
    "demo": "Private localhost image and layer-inspection demo",
    "report": "Offline viewer, measured figures, and presentation package",
}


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
    data_actions = data.add_subparsers(dest="data_action")
    local_import = data_actions.add_parser("import", help="Import an authorized local CarDD copy")
    local_import.add_argument("source", type=Path, help="Authorized local directory, ZIP, or TAR")
    local_import.add_argument(
        "--destination", type=Path, help="External destination; defaults to CARDD_ROOT"
    )
    local_import.add_argument(
        "--authorization-status",
        required=True,
        choices=("not_requested", "requested", "approved", "blocked"),
        help="Redacted authorization state; only approved permits import",
    )
    local_import.add_argument("--approval-date", help="Known ISO-8601 approval date (optional)")
    local_import.add_argument("--expected-sha256", help="Provider-supplied archive SHA-256")
    for name in UNAVAILABLE_COMMANDS:
        commands.add_parser(name, help="Reserved for a later roadmap issue")
    for name, help_text in RESEARCH_COMMANDS.items():
        commands.add_parser(name, help=help_text)
    return parser


def _data_command(args: argparse.Namespace, environ: Mapping[str, str] | None) -> int:
    config_path: Path = args.config
    config = load_config(config_path, environ=environ)
    data_action: str | None = args.data_action
    if args.synthetic and data_action is not None:
        print("error: --synthetic cannot be combined with a data action", file=sys.stderr)
        return 2
    if args.synthetic:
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
    if data_action == "import":
        destination: Path | None = args.destination or config.paths.cardd_root
        if destination is None:
            raise AcquisitionError("set CARDD_ROOT or pass --destination")
        result = import_cardd(
            args.source,
            destination,
            authorization_status=args.authorization_status,
            expected_sha256=args.expected_sha256,
            approval_date=args.approval_date,
        )
        print(json.dumps(result.to_dict(), sort_keys=True))
        return 0
    if config.paths.cardd_root is None:
        raise AcquisitionError("CARDD_ROOT is not configured")
    summary = validate_cardd_root(config.paths.cardd_root)
    print(
        json.dumps(
            {"dataset": summary.to_dict(), "record_type": "cardd_root_check", "status": "valid"},
            sort_keys=True,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in {"baseline", "benchmark", "grounding", "perturb", "smoke"}:
        from .experiments import main as experiment_main

        return experiment_main(arguments)
    if arguments and arguments[0] == "lens":
        from .lens.runner import main as lens_main

        return lens_main(arguments[1:])
    if arguments and arguments[0] == "analyze":
        from .analysis import main as analysis_main

        return analysis_main(arguments[1:])
    if arguments and arguments[0] == "demo":
        from .demo import main as demo_main

        return demo_main(arguments[1:])
    if arguments and arguments[0] == "report":
        from .reporting import main as reporting_main

        return reporting_main(arguments[1:])
    args = build_parser().parse_args(arguments)
    try:
        if args.command == "data":
            return _data_command(args, environ)
        if args.command == "doctor":
            from .doctor import main as doctor_main

            return doctor_main(["--require-cuda"] if args.require_cuda else [])
        print(f"error: {args.command} is not implemented yet", file=sys.stderr)
        return 2
    except (AcquisitionError, ConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
