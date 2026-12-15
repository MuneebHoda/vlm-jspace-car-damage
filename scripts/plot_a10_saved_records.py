"""Reproduce two figures using only approved saved-record aggregate exports."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

PREFIXES = ("a8", "a9", "a8-on-a9-cohort", "a8-a9-matched")
CLASSES = ("lamp broken", "dent", "scratch")
METHODS = ("native", "jspace_ols_k25", "svd_k25", "ordinary_k25", "random_k25")
LABELS = ("Native", "J-Space\nOLS25", "SVD25", "Ordinary\nvocabulary25", "Random25")
COLORS = ("#3B4148", "#7D4E9E", "#1D7A73", "#B57525", "#4879AF")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(report: dict[str, Any], focal: str, condition: str, photos: int) -> dict[str, Any]:
    rows = [
        row
        for row in report["tables"]
        if row["class"] == focal and row["stratum"] == "all" and row["condition"] == condition
    ]
    if len(rows) != 1:
        raise ValueError("one exact all-case class/method aggregate is required")
    row = rows[0]
    if (
        row["photos"] != photos
        or row["pairs"] != 2 * photos
        or row["statuses"] != {"completed": 2 * photos}
        or row["invalid_or_missing_pairs"] != 0
    ):
        raise ValueError("complete frozen photo/prompt coverage is required")
    return row


def estimate(
    metric: dict[str, Any], photos: int, *, probability: bool = False
) -> tuple[float, float, float]:
    center, bounds = metric["mean"], metric["ci95"]
    if metric["photos"] != photos or bounds is None or len(bounds) != 2:
        raise ValueError("photo-level estimate and interval are incomplete")
    values = float(center), float(bounds[0]), float(bounds[1])
    if not all(math.isfinite(value) for value in values):
        raise ValueError("nonfinite plotted estimate")
    center, low, high = values
    if not 0 <= low <= center <= high or probability and high > 1:
        raise ValueError("invalid plotted mean/interval bounds")
    return center, low, high


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#AEB4BA",
            "axes.labelcolor": "#30363D",
            "xtick.color": "#41474D",
            "ytick.color": "#41474D",
            "grid.color": "#E6E8EA",
            "grid.linewidth": 0.7,
            "svg.hashsalt": "a10-saved-records-v1",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def save_figure(figure: Any, output: Path, stem: str) -> list[Path]:
    paths = []
    for extension in ("svg", "png", "pdf"):
        path = output / (stem + "." + extension)
        metadata = (
            {"Date": None}
            if extension == "svg"
            else (
                {"CreationDate": None, "ModDate": None, "Creator": "plot_a10_saved_records.py"}
                if extension == "pdf"
                else {"Software": "plot_a10_saved_records.py"}
            )
        )
        figure.savefig(path, dpi=240, metadata=metadata)
        paths.append(path)
    plt.close(figure)
    return paths


def reporting(a8: dict[str, Any], a9: dict[str, Any], output: Path) -> list[Path]:
    figure, axes = plt.subplots(2, 3, figsize=(13.2, 8), sharey=True)
    figure.subplots_adjust(
        left=0.095, right=0.985, top=0.835, bottom=0.20, hspace=0.55, wspace=0.18
    )
    figure.suptitle(
        "Focal reporting across every frozen photograph",
        x=0.095,
        ha="left",
        y=0.975,
        fontsize=18,
        fontweight="bold",
        color="#252B32",
    )
    figure.text(
        0.095,
        0.925,
        "Two prompts averaged within each photo; points and 95% photo-bootstrap intervals.",
        fontsize=11,
        color="#555D65",
    )
    for index, (report, study, sizes) in enumerate(
        ((a8, "A8", (80, 60, 60)), (a9, "A9", (20, 20, 20)))
    ):
        for column, (focal, count) in enumerate(zip(CLASSES, sizes, strict=True)):
            axis = axes[index, column]
            for method_index, (method, color) in enumerate(zip(METHODS, COLORS, strict=True)):
                condition = (
                    "original_jspace_k25"
                    if study == "A9" and method == "jspace_ols_k25"
                    else method
                )
                center, low, high = estimate(
                    table(report, focal, condition, count)["metrics"]["target_report"],
                    count,
                    probability=True,
                )
                axis.errorbar(
                    method_index,
                    center,
                    yerr=[[center - low], [high - center]],
                    fmt="o",
                    markersize=6,
                    color=color,
                    capsize=3.2,
                    linewidth=1.35,
                    zorder=4,
                )
            for condition, linestyle, color in (
                ("clean", (0, (6, 3)), "#5E6872"),
                ("masked", (0, (2, 3)), "#9098A0"),
            ):
                center, _, _ = estimate(
                    table(report, focal, condition, count)["metrics"]["target_report"],
                    count,
                    probability=True,
                )
                axis.axhline(center, linestyle=linestyle, color=color, linewidth=1.15, zorder=2)
            axis.set_title(f"{focal.capitalize()} · {count} photos", loc="left", pad=11)
            axis.set_xticks(range(5), LABELS, fontsize=9)
            axis.set_ylim(-0.035, 1.035)
            axis.set_xlim(-0.45, 4.45)
            axis.set_yticks((0, 0.25, 0.5, 0.75, 1))
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.grid(axis="y", zorder=0)
            axis.tick_params(axis="x", length=0, pad=8)
            if column == 0:
                axis.set_ylabel(
                    ("A8 · all 200 photos" if study == "A8" else "A9 · 60 reused photos")
                    + "\nFocal-report probability",
                    labelpad=12,
                )
    figure.legend(
        handles=[
            Line2D([0], [0], color="#5E6872", linestyle=(0, (6, 3)), label="Clean mean"),
            Line2D([0], [0], color="#9098A0", linestyle=(0, (2, 3)), label="Masked mean"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.918),
        ncols=2,
        frameon=False,
    )
    figure.text(
        0.095,
        0.105,
        "Reporting is not conditional recovery. Dent has no eligible omissions in either study; "
        "recovery is not estimable.",
        fontsize=10,
        color="#414950",
    )
    figure.text(
        0.095,
        0.067,
        "A9 reuses 60 A8 photographs; the rows are not independent replications. "
        "Native is a full localized oracle copy.",
        fontsize=10,
        color="#414950",
    )
    figure.text(
        0.095,
        0.029,
        "All cases are retained. Compact edits use each pair’s SVD25 BF16 norm. "
        "No remainder intervention is plotted.",
        fontsize=10,
        color="#414950",
    )
    return save_figure(figure, output, "saved-records-all-case-reporting")


def scaling(a8: dict[str, Any], output: Path) -> list[Path]:
    figure, axes = plt.subplots(
        1, 3, figsize=(13.2, 5.8), sharey=True, gridspec_kw={"width_ratios": (1.3, 1, 1)}
    )
    figure.subplots_adjust(left=0.14, right=0.985, top=0.76, bottom=0.24, wspace=0.20)
    figure.suptitle(
        "Natural magnitude, applied scaling and BF16 rounding",
        x=0.14,
        ha="left",
        y=0.965,
        fontsize=17,
        fontweight="bold",
        color="#252B32",
    )
    figure.text(
        0.14,
        0.902,
        "A8: all 200 photos; two prompt measurements averaged within each photo; "
        "95% photo-bootstrap intervals.",
        fontsize=10.4,
        color="#555D65",
    )
    for index, method in enumerate(METHODS):
        row = table(a8, "all", method, 200)
        for section, field, offset, marker, color in (
            ("natural", "unscaled_bf16_edit_norm", -0.10, "o", "#356F94"),
            ("application", "applied_bf16_edit_norm", 0.10, "s", "#BC6C3D"),
        ):
            center, low, high = estimate(row[section][field], 200)
            axes[0].errorbar(
                center,
                index + offset,
                xerr=[[center - low], [high - center]],
                fmt=marker,
                color=color,
                markersize=5,
                linewidth=1.25,
                capsize=3,
            )
        for axis, field in zip(axes[1:], ("scale", "bf16_rounding_l2"), strict=True):
            center, low, high = estimate(row["application"][field], 200)
            axis.errorbar(
                center,
                index,
                xerr=[[center - low], [high - center]],
                fmt="o",
                color="#445866",
                markersize=5.5,
                linewidth=1.25,
                capsize=3,
            )
    for axis in axes:
        axis.axhspan(-0.37, 0.37, color="#F1F3F4", zorder=0)
        axis.grid(axis="x", zorder=0)
        axis.set_ylim(4.55, -0.55)
        axis.set_yticks(range(5))
        axis.tick_params(axis="y", length=0, pad=9)
        axis.set_axisbelow(True)
    axes[0].set_yticklabels(
        (
            "Native\nfull; not norm-matched",
            "J-Space OLS25",
            "SVD25",
            "Ordinary vocabulary25",
            "Random25",
        )
    )
    axes[0].set_title("Natural vs applied norm", loc="left", pad=10)
    axes[0].set_xlabel("Actual BF16 edit Frobenius norm")
    axes[0].set_xlim(left=-16)
    axes[1].set_title("Applied scalar", loc="left", pad=10)
    axes[1].set_xlabel("Mean recorded multiplier")
    axes[1].set_xlim(left=0)
    axes[1].axvline(1, color="#9AA1A8", linewidth=0.9, linestyle=(0, (3, 3)))
    axes[2].set_title("BF16 rounding", loc="left", pad=10)
    axes[2].set_xlabel("Rounding L2 norm")
    axes[2].set_xlim(left=-0.035)
    figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="#356F94",
                marker="o",
                linestyle="",
                label="Natural: BF16 at scale 1",
            ),
            Line2D(
                [0],
                [0],
                color="#BC6C3D",
                marker="s",
                linestyle="",
                label="Applied: BF16 after scaling",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.13, 0.87),
        ncols=2,
        frameon=False,
        fontsize=9.5,
    )
    figure.text(
        0.14,
        0.13,
        "Native uses the full clean-minus-masked change. Compact applied norms are matched "
        "to the same pair’s SVD25 reference.",
        fontsize=10,
        color="#414950",
    )
    figure.text(
        0.14,
        0.08,
        "Multipliers are photo means of recorded scalars, not ratios of mean norms. "
        "Rounding L2 is not the norm-matching relative error.",
        fontsize=10,
        color="#414950",
    )
    figure.text(
        0.14,
        0.03,
        "This figure describes existing interventions; natural-magnitude J/remainder behavior "
        "has not been measured here.",
        fontsize=10,
        color="#414950",
    )
    return save_figure(figure, output, "saved-records-bf16-scaling")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/experiment-a10-remainder-v1/saved-record-analysis"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/experiment-a10-remainder-v1/figures")
    )
    args = parser.parse_args()
    allowed = [
        args.input_dir / f"{prefix}-aggregate.{extension}"
        for prefix in PREFIXES
        for extension in ("json", "svg")
    ]
    source_hashes = {path.name: sha256(path) for path in allowed}
    a8, a9 = (
        json.loads((args.input_dir / f"{name}-aggregate.json").read_text()) for name in ("a8", "a9")
    )
    for report in (a8, a9):
        if report["conditional_denominators"]["dent"] != {"pairs": 0, "photos": 0}:
            raise ValueError("the frozen zero-eligibility dent interpretation changed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure()
    outputs = [*reporting(a8, a9, args.output_dir), *scaling(a8, args.output_dir)]
    provenance = {
        "script": "scripts/plot_a10_saved_records.py",
        "script_sha256": sha256(Path(__file__)),
        "matplotlib_version": matplotlib.__version__,
        "approved_source_sha256": source_hashes,
        "plotted_data_sources": ["a8-aggregate.json", "a9-aggregate.json"],
        "outputs_sha256": {path.name: sha256(path) for path in outputs},
        "statistics": (
            "existing photo-mean estimates and 95% photo-bootstrap CIs; no new statistical fitting"
        ),
        "sample": {
            "a8_photos": 200,
            "a8_classes": [80, 60, 60],
            "a9_reused_photos": 60,
            "a9_classes": [20, 20, 20],
        },
        "native_norm_policy": "full localized oracle copy, not magnitude matched",
        "natural_norm_field": "natural.unscaled_bf16_edit_norm",
        "scale_field": "application.scale; mean recorded scalar, not ratio of mean norms",
        "raw_records_accessed": False,
        "images_accessed": False,
        "remainder_measurements_plotted": False,
    }
    (args.output_dir / "saved-records-figure-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    if source_hashes != {path.name: sha256(path) for path in allowed}:
        raise ValueError("approved source aggregate files changed during plotting")
    print(
        json.dumps({"figures": len(outputs), "provenance": "saved-records-figure-provenance.json"})
    )


if __name__ == "__main__":
    main()
