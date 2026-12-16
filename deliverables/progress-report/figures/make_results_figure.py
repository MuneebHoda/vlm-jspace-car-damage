"""Redraw selected complete arms from committed aggregate data; no model execution."""

import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPORT = Path(__file__).resolve().parents[1]
ROOT = REPORT.parent
SNAPSHOT = "43ddb6021b64306072b32f99a7fe0b0419e46d00"
SOURCES = [
    "results/experiment-a5-v1-h100/aggregate.json",
    "results/experiment-a6-jspace-v1-h100/gpu/aggregate.json",
]
data = []
sources = []
for source in SOURCES:
    raw = subprocess.check_output(["git", "show", f"{SNAPSHOT}:{source}"], cwd=ROOT)
    assert raw == (ROOT / source).read_bytes(), f"Working source differs: {source}"
    data.append(json.loads(raw))
    sources.append({"path": source, "sha256": hashlib.sha256(raw).hexdigest()})

a5, a6 = data
assert a5["cohort"]["original_images"] == 24 and a5["cohort"]["eligible_pairs"] == 40
assert a6["photographs"] == 8 and a6["eligible_pairs"] == 10
assert a6["cell_status_counts"] == {"completed": 290}
left = [
    next(r for r in a5["table"] if r["condition"] == f"P:0:{s}")
    for s in ["prefix", "image", "lamp_region", "non_lamp"]
]
right = [
    next(r for r in a6["table"] if r["method"] == m and r["k"] == k)
    for m, k in [("native", 0), ("svd", 10), ("jspace", 10), ("ordinary", 10)]
]
assert [r["restored_pairs"] for r in left] == [39, 38, 34, 3]
assert [r["recovered_pairs"] for r in right] == [9, 8, 0, 0]
assert all(r["completed_pairs"] == r["eligible_pairs"] for r in left)
assert all(r["measured_pairs"] == r["eligible_pairs"] for r in right)

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 1, figsize=(3.125, 3.5), sharey=True)
panels = [
    (
        left,
        ["Full\nprefix", "All\nimage", "Lamp\nregion", "Other\nregion"],
        "recovery_fraction",
        "restored_pairs",
        "(a) A5: spatial restoration",
        ["#536574", "#536574", "#087f8c", "#a9b4bd"],
    ),
    (
        right,
        ["Native\ncopy", "SVD\nK=10", "J-Space\nK=10", "Ordinary\nK=10"],
        "recovery",
        "recovered_pairs",
        "(b) A6: compact restoration",
        ["#536574", "#087f8c", "#bf652f", "#a9b4bd"],
    ),
]
plotted = []
for ax, (rows, labels, metric, count, title, colors) in zip(axes, panels):
    values = [100 * r[metric]["mean"] for r in rows]
    ax.bar(range(4), values, color=colors, width=0.66, zorder=3)
    ax.set_xticks(range(4), labels)
    ax.tick_params(axis="both", length=0, pad=3)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 50, 100])
    ax.set_title(title, loc="left", fontweight="bold", pad=7)
    ax.grid(axis="y", color="#dddddd", linewidth=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    for x, (r, value) in enumerate(zip(rows, values)):
        ax.text(
            x,
            value + 3,
            f"{int(r[count])}/{r['eligible_pairs']}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        if value == 0:
            ax.plot(x, 0, marker="_", color=colors[x], markersize=13, clip_on=False)
        plotted.append(
            {
                "panel": title,
                "label": labels[x].replace("\n", " "),
                "photo_mean_percent": value,
                "recovered_pairs": int(r[count]),
                "eligible_pairs": r["eligible_pairs"],
            }
        )
axes[0].set_ylabel("Photo-averaged recovery (%)", fontsize=8.5)
fig.subplots_adjust(left=0.17, right=0.99, bottom=0.12, top=0.92, hspace=0.8)
for suffix in ["pdf", "png"]:
    fig.savefig(
        REPORT / "figures" / f"restoration-progress.{suffix}",
        dpi=300,
        metadata={"Creator": "Committed aggregate data; see provenance.json"},
    )
plt.close(fig)
(REPORT / "figures" / "provenance.json").write_text(
    json.dumps(
        {
            "snapshot": SNAPSHOT,
            "sources": sources,
            "metric": "100 times mean of within-photo eligible-prompt recovery fractions",
            "counts": "Recovered/eligible prompt pairs; repeated prompts are not independent photos",
            "selection": "Four complete arms per cohort; no unavailable controls plotted as zero",
            "smoothing": False,
            "pooling_across_studies": False,
            "plotted_values": plotted,
            "layout": "Two vertical panels at 3.125-inch paper-column width",
            "label_font_points": 8.5,
        },
        indent=2,
    )
    + "\n"
)
