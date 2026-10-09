"""Package existing private demos behind one research workbench."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, sha256_file
from .data.manifest import _inside_git_worktree
from .followup_demo import embed_json
from .presentation import build_presentation_metadata
from .recorded_demo import build_recorded_page
from .reporting import viewer_html

UI = Path(__file__).with_name("demo_assets")
TEXT = {".html", ".json", ".csv", ".md"}
REPORT_FILES = TEXT | {".png", ".pdf", ".svg", ".webm"}
PROMPTS = {
    "closed_v1": (
        "Inspect the photograph for visible vehicle damage. Return only a JSON object with "
        'one key, "labels", containing every clearly visible damage category from this list: '
        "dent, scratch, crack, glass shatter, lamp broken, tire flat. "
        'Use the exact category names. Return {"labels": []} if none is visible. '
        "Do not infer damage that is not visible."
    ),
    "closed_v2": (
        "Which damage types are visibly present in this vehicle photograph? Select all that "
        "apply from: dent, scratch, crack, glass shatter, lamp broken, tire flat. "
        'Answer exclusively as {"labels": ["exact category name", ...]}. '
        'Use {"labels": []} when no listed damage is visible. Include only visual evidence.'
    ),
}


def render_workbench(payload: dict[str, Any]) -> str:
    """Render the existing workbench as one self-contained aggregate entry page."""
    return (
        (UI / "workbench.html")
        .read_text()
        .replace("__DATA__", embed_json(payload))
        .replace("__PRESENT_STYLE__", (UI / "present.css").read_text())
        .replace("__PRESENT_SCRIPT__", (UI / "present.js").read_text())
    )


def _optional_json(directory: Path, name: str) -> dict[str, Any] | None:
    try:
        value = json.loads((directory / name).read_text())
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _presentation(aggregate: dict[str, Any], reports: Path) -> dict[str, Any]:
    return build_presentation_metadata(
        aggregate,
        omitted_comparators=_optional_json(reports, "probes-refined-omitted-lamp-comparators.json"),
        region_audit=_optional_json(reports, "region-reporting-cohort-audit.json"),
        restoration_outcomes=_optional_json(reports, "restoration-final-arm-outcomes.json"),
        prompts=PROMPTS,
    )


def _case_metadata(aggregate: dict[str, Any], text: str, assets: Path) -> dict[str, Any]:
    match = re.search(r'<script type="application/json" id="evidence">(.*?)</script>', text, re.S)
    try:
        evidence = json.loads(match[1]) if match else None
    except ValueError:
        evidence = None
    research_records = None
    for name in ("records.json.gz", "records.json"):
        path = assets.parent / "research" / name
        if not path.is_file() or not path.resolve().is_relative_to(assets.parent.resolve()):
            continue
        try:
            content = (
                gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
            )
            saved = json.loads(content)
            if isinstance(saved, list) and all(isinstance(row, dict) for row in saved):
                research_records = saved
                break
        except (OSError, ValueError):
            continue
    metadata = build_presentation_metadata(
        aggregate,
        evidence=evidence,
        prompts=PROMPTS,
        research_records=research_records,
    )
    cases = metadata["cases"]
    for case in cases.values():
        if case.get("status") == "recorded" and not all(
            (assets / reference).is_file()
            and (assets / reference).resolve().is_relative_to(assets.resolve())
            for reference in case["images"].values()
        ):
            case.clear()
            case.update(status="schematic", reason="Verified local case photos unavailable.")
    return {"cases": cases, "case_selection_rule": metadata["case_selection_rule"]}


def _catalog(output: Path) -> None:
    atomic_write_json(
        output / "file-sha256.json",
        {
            str(path.relative_to(output)): sha256_file(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "file-sha256.json"
        },
    )


def refresh_site(output: Path, reports: Path) -> dict[str, Any]:
    """Update only the presentation layer of an existing verified private bundle."""
    if output.is_symlink() or not (output / "index.html").is_file():
        raise ValueError("Select the existing consolidated site directory.")
    catalog = json.loads((output / "file-sha256.json").read_text())
    for name, expected in catalog.items():
        source = output / name
        if not source.resolve().is_relative_to(output.resolve()) or sha256_file(source) != expected:
            raise ValueError("Existing bundle differs from its catalog; preserve changes first.")
    text = (output / "index.html").read_text()
    match = re.search(
        r'<script type="application/json" id="workbench-data">(.*?)</script>', text, re.S
    )
    if not match:
        raise ValueError(
            "Existing workbench data is unavailable; saved research assets remain intact."
        )
    payload = json.loads(match[1])
    payload["presentation"] = _presentation(payload["aggregate"], reports)
    payload["prompts"] = PROMPTS
    cases_path = output / "assets/presentation-cases.json.gz"
    followup = output / "assets/followup/index.html.gz"
    if followup.is_file():
        cases = _case_metadata(
            payload["aggregate"],
            gzip.decompress(followup.read_bytes()).decode(),
            output / "assets/followup",
        )
        cases_path.write_bytes(gzip.compress(embed_json(cases).encode(), compresslevel=6, mtime=0))
    (output / "index.html").write_text(render_workbench(payload), encoding="utf-8")
    shutil.copyfile(UI / "shared.css", output / "assets/shared.css")
    provenance = json.loads((output / "unified-provenance.json").read_text())
    summary: dict[str, Any] = {
        "version": 1,
        "default_route": "#demo/read",
        "steps": ["read", "hide", "restore"],
        "saved_evidence_only": True,
        "portable_aggregate_entry": True,
    }
    provenance["presentation"] = summary
    atomic_write_json(output / "unified-provenance.json", provenance)
    _catalog(output)
    return summary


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
        "presentation": _presentation(
            aggregate, getattr(args, "presentation_reports", None) or followup.parent / "results"
        ),
        "prompts": PROMPTS,
    }
    (output / "index.html").write_text(
        render_workbench(payload),
        encoding="utf-8",
    )
    cases = _case_metadata(aggregate, (followup / "index.html").read_text(), assets / "followup")
    (assets / "presentation-cases.json.gz").write_bytes(
        gzip.compress(embed_json(cases).encode(), compresslevel=6, mtime=0)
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
    _catalog(output)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-site", type=Path, help="Update the existing bundle in place")
    parser.add_argument("--presentation-reports", type=Path)
    for name in (
        "research-report",
        "followup-demo",
        "steering-artifacts",
        "restoration-artifacts",
        "jlens-artifacts",
        "dataset-root",
        "output",
    ):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.refresh_site:
        if not args.presentation_reports:
            parser.error("--refresh-site requires the saved --presentation-reports directory")
        summary = refresh_site(args.refresh_site, args.presentation_reports)
    else:
        if any(
            getattr(args, name) is None
            for name in (
                "research_report",
                "followup_demo",
                "steering_artifacts",
                "restoration_artifacts",
                "jlens_artifacts",
                "dataset_root",
                "output",
            )
        ):
            parser.error("Specify --refresh-site, or all original bundle source directories")
        summary = build(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
