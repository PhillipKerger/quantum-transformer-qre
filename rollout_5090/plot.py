"""Draw sampled trajectory TV and paired book intervals from the released CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
HORIZONS = (1, 16, 64, 128, 256, 512, 1024)
MODELS = (("qwen", "Qwen3-4B-Base"), ("gemma", "Gemma 4 E4B"))
STYLES = (("linear", "Taylor", "#1659a4", "o"), ("mean", "Mean", "#af4b17", "s"))
INK, GREY = "#142b43", "#496073"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#aebdc8",
    "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
    "axes.axisbelow": True, "axes.titleweight": "bold", "axes.labelpad": 8,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.major.pad": 6, "ytick.major.pad": 5, "grid.color": "#d9e1e9", "legend.frameon": False,
}


def read(path, group):
    data = {}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            key = r["family"], int(r["n"]), int(r["horizon"]), r[group]
            triplet = [float(r[k]) for k in ("path_tv_lo", "path_tv", "path_tv_hi")]
            if (key in data or int(r["books"]) != 32 or int(r["prompts"]) != 64
                    or not np.isfinite(triplet).all() or triplet != sorted(triplet)):
                raise ValueError(f"Unexpected count, interval or duplicate for {key}")
            data[key] = np.asarray(triplet)
    return data


def panel(ax, family, n, title, summary, paired):
    ax.set_title(title, loc="left", fontsize=11.5, pad=24)
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(HORIZONS, [f"{h:,}" for h in HORIZONS], fontsize=9)
    ax.set_yticks([1e-4, 1e-3, 1e-2, .1, 1])
    ax.set_xlim(.88, 2**12.1)
    ax.set_ylim(1.5e-5, 1.1)
    ax.minorticks_off()
    ax.grid(axis="y", lw=.8)
    for law, label, color, marker in STYLES:
        lo, y, hi = np.array([summary[family, n, t, law] for t in HORIZONS]).T
        if np.any(lo <= 0) or np.any(hi > 1):
            raise ValueError("The log axis requires positive TV endpoints no greater than 1")
        ax.fill_between(HORIZONS, lo, hi, color=color, alpha=.17, linewidth=0)
        ax.plot(HORIZONS, y, color=color, marker=marker, label=label,
                lw=1.9, ms=5.5, mec="white", mew=.7)
        ax.annotate(f"{y[-1]:.4f}", (HORIZONS[-1], y[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", color=color,
                    fontsize=9.5, fontweight="bold")
    # The paired interval comes directly from book-level differences.
    t = HORIZONS[-1]
    low, delta, high = paired[family, n, t, "linear-minus-mean"]
    expected = summary[family, n, t, "linear"][1] - summary[family, n, t, "mean"][1]
    if not np.isclose(delta, expected):
        raise ValueError("Paired contrast missing or inconsistent with the plotted means")
    contrast = f"{delta:.4f}  [{low:.4f}, {high:.4f}]".replace("-", "−")
    ax.text(0, 1.055, f"Taylor − mean at {t:,} tokens   {contrast}",
            transform=ax.transAxes, color=GREY, fontsize=9.3)


@mpl.rc_context(STYLE)
def plot(path):
    summary = read(path / "summary.csv", "law")
    paired = read(path / "paired.csv", "contrast")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.5))
    fig.subplots_adjust(left=.083, right=.982, top=.800, bottom=.117, wspace=.16, hspace=.52)
    fig.text(.023, .948, "Sampled path TV from exact normalized softmax",
             weight="bold", fontsize=15)
    fig.text(.023, .903,
             "64 paths from 32 books per setting. Bands and brackets show pointwise 95% intervals from paired book resampling.",
             color=GREY, fontsize=10)
    for i, (family, name) in enumerate(MODELS):
        for j, n in enumerate((1024, 4096)):
            ax = axes[i, j]
            letter = "ABCD"[i*2+j]
            panel(ax, family, n, f"{letter}   {name}, {n:,}-token prompt", summary, paired)
            if not j:
                ax.set_ylabel("Path TV")
            if i:
                ax.set_xlabel("Generated tokens")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper right", bbox_to_anchor=(.982, .986),
               handlelength=2.2, columnspacing=1.6, fontsize=11)
    fig.savefig(path / "path_tv.png", dpi=180)
    fig.savefig(path / "path_tv.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    plot(parser.parse_args().results)
