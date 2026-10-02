"""Package existing private demos behind one research workbench."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, sha256_file
from .data.manifest import _inside_git_worktree
from .followup_demo import embed_json
from .recorded_demo import build_recorded_page
from .reporting import viewer_html

UI = Path(__file__).with_name("demo_assets")
TEXT = {".html", ".json", ".csv", ".md"}
REPORT_FILES = TEXT | {".png", ".pdf", ".svg", ".webm"}


def _embedded_html(text: str) -> str:
    adapter = (
        '<link rel="stylesheet" href="/assets/shared.css">'
        '<script defer src="/assets/embedded.js"></script>'
    )
    if "</head>" in text:
        return text.replace("</head>", adapter + "</head>", 1)
    return text.replace("</style>", "</style>" + adapter, 1)


def _write_asset(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix in TEXT:
        data = source.read_bytes()
        if source.suffix == ".html":
            data = _embedded_html(data.decode("utf-8")).encode("utf-8")
        # ponytail: precompressed static files avoid duplicating a 1.4GB report on the GPU disk.
        destination.with_suffix(destination.suffix + ".gz").write_bytes(
            gzip.compress(data, compresslevel=6, mtime=0)
        )
    else:
        shutil.copyfile(source, destination)


def build(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output
    if output.exists() or output.is_symlink() or _inside_git_worktree(output / "index.html"):
        raise ValueError("unified demo output must be a new private directory outside Git")
    research, followup = args.research_report, args.followup_demo
    for source in (research, followup):
        if not (source / "index.html").is_file():
            raise ValueError("Both completed source demos require index.html")
    provenance = json.loads((followup / "demo-provenance.json").read_text())
    aggregate_path = followup / "assets/aggregate.json"
    aggregate = json.loads(aggregate_path.read_text())
    if (
        aggregate.get("test_split_used") is not False
        or provenance.get("test_split_used") is not False
        or provenance.get("aggregate_sha256") != sha256_file(aggregate_path)
    ):
        raise ValueError("follow-up demo must match its frozen aggregate evidence")
    output.mkdir(parents=True, mode=0o700)
    assets = output / "assets"
    assets.mkdir()
    for name in ("shared.css", "embedded.js"):
        shutil.copyfile(UI / name, assets / name)
    research_files = sorted(
        path
        for path in research.rglob("*")
        if path.is_file()
        and path.suffix in REPORT_FILES
        and (len(path.relative_to(research).parts) == 1 or path.is_relative_to(research / "images"))
    )
    for source in research_files:
        _write_asset(source, assets / "research" / source.relative_to(research))
    records_path = research / "records.json"
    if records_path.exists():
        records = json.loads(records_path.read_text())
        if any(row.get("split") == "test" for row in records):
            raise ValueError("research explorer must exclude frozen test records")
        explorer = viewer_html(
            records,
            figures=["aggregate-readouts.html"],
            columns=[
                "image_id",
                "experiment_stage",
                "true_labels",
                "predicted_labels",
                "exact_set_correct",
                "prompt_id",
                "condition",
                "inspection_page",
            ],
        )
        (assets / "research/index.html.gz").write_bytes(
            gzip.compress(_embedded_html(explorer).encode(), compresslevel=6, mtime=0)
        )
    for source in sorted(followup.rglob("*")):
        if source.is_file() and (
            source.name == "index.html" or source.is_relative_to(followup / "assets")
        ):
            _write_asset(source, assets / "followup" / source.relative_to(followup))
    replay_assets = assets / "recorded/assets"
    replay_assets.mkdir(parents=True)
    replay_html, replay_counts = build_recorded_page(
        args.steering_artifacts,
        args.restoration_artifacts,
        args.jlens_artifacts,
        args.dataset_root,
        replay_assets,
    )
    (assets / "recorded/index.html").write_text(replay_html, encoding="utf-8")
    figures = [
        {
            "name": path.stem.replace("-", " "),
            "png": "assets/research/" + path.name,
            "pdf": "assets/research/" + path.with_suffix(".pdf").name,
        }
        for path in research_files
        if path.suffix == ".png" and path.with_suffix(".pdf").is_file()
    ]
    omitted = next(
        (
            row.get("omitted_analysis")
            for row in aggregate.get("probes", {}).get("groups", [])
            if row.get("class_name") == "lamp broken"
            and row.get("prompt_id") == "closed_v1"
            and row.get("layer") == 22
            and row.get("position") == "pre_generation"
        ),
        None,
    )
    payload = {
        "aggregate": aggregate,
        "omitted_lamp": omitted,
        "figures": figures,
        "replays": replay_counts,
    }
    (output / "index.html").write_text(
        (UI / "workbench.html").read_text().replace("__DATA__", embed_json(payload)),
        encoding="utf-8",
    )
    summary = {
        "schema_version": 1,
        "private": True,
        "test_split_used": False,
        "research_index_sha256": sha256_file(research / "index.html"),
        "followup_index_sha256": sha256_file(followup / "index.html"),
        "followup_aggregate_sha256": sha256_file(aggregate_path),
        "research_files": len(research_files),
        "research_detail_pages": sum(
            path.is_relative_to(research / "images") for path in research_files
        ),
        "research_figures": len(figures),
        "research_record_count": len(records) if records_path.exists() else None,
        "recorded_replays": replay_counts,
        "navigation": [
            "overview",
            "assessment",
            "explorer",
            "readability",
            "sparse",
            "region",
            "restoration",
            "steering",
            "early-restoration",
            "text-reference",
            "presentation",
        ],
        "live_assessment": "same-origin authenticated proxy to existing single-queue7B service",
    }
    atomic_write_json(output / "unified-provenance.json", summary)
    files = sorted(path for path in output.rglob("*") if path.is_file())
    atomic_write_json(
        output / "file-sha256.json",
        {str(path.relative_to(output)): sha256_file(path) for path in files},
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "research-report",
        "followup-demo",
        "steering-artifacts",
        "restoration-artifacts",
        "jlens-artifacts",
        "dataset-root",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    summary = build(parser.parse_args())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
