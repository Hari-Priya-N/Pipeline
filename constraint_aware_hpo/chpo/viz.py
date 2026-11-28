"""Matplotlib figures in the app's palette (paper background, ink text)."""
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

PAPER, INK, MUTED, GRID = "#F6F1E7", "#1F2A24", "#6B7068", "#DDD4C0"
COLORS = {"baseline": "#B24A2E", "catch_prune": "#D69A2D", "constrained": "#1F5C45"}
LABELS = {"baseline": "Baseline", "catch_prune": "Catch & prune", "constrained": "Constrained"}
CMAP = LinearSegmentedColormap.from_list("paper_green", [PAPER, "#1F5C45"])

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "axes.titleweight": "bold", "axes.titlesize": 11,
})


def _annotate(ax, m, fs):
    thr = m.max() / 2 if m.max() else 1
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=fs,
                    color=PAPER if m[i, j] > thr else INK)


def fig_confusion(cm: np.ndarray, labels: List[str], title: str):
    size = 3.0 if len(labels) <= 3 else (4.0 if len(labels) <= 5 else 5.0)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap=CMAP)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    _annotate(ax, cm, 11 if len(labels) <= 5 else 8)
    fig.subplots_adjust(left=0.27, right=0.97, bottom=0.27, top=0.88)   # identical frame for every matrix
    return fig


def fig_validity(counts: Dict[str, int], title: str):
    m = np.array([[counts["TN"], counts["FN"]], [counts["FP"], counts["TP"]]])
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.imshow(m, cmap=CMAP)
    ax.set_xticks([0, 1], ["allows", "blocks"])
    ax.set_yticks([0, 1], ["works", "fails"])
    ax.set_xlabel("Schema says")
    ax.set_ylabel("Really")
    ax.set_title(title, loc="left", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    _annotate(ax, m, 13)
    for (i, j) in [(0, 1), (1, 0)]:   # the two mistakes
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="#B24A2E", lw=2.5))
    fig.tight_layout()
    return fig


def fig_bars(categories: List[str], values: Dict[str, List[float]], title: str, ylabel: str):
    """values: arm -> one number per category."""
    arms = [a for a in COLORS if a in values]
    x = np.arange(len(categories))
    w = 0.8 / len(arms)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for i, a in enumerate(arms):
        bars = ax.bar(x + (i - (len(arms) - 1) / 2) * w, values[a], w * 0.92, color=COLORS[a], label=LABELS[a])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2g}", ha="center",
                    va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(x, [c.replace(" ", "\n", 1) for c in categories], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_curves(series: Dict[str, List[np.ndarray]], x: np.ndarray, xlabel: str, title: str,
               ylabel: str = "best validation accuracy", accuracy: bool = True):
    """One faint line per seed, plus the mean (drawn only where every seed already has a score)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    finite = []
    for mode in COLORS:
        arrs = series.get(mode)
        if not arrs:
            continue
        a = np.vstack(arrs)
        for row in a:
            ax.plot(x, row, color=COLORS[mode], lw=0.9, alpha=0.3)
        gap = np.isnan(a).any(axis=0)
        with np.errstate(all="ignore"):
            mean = np.where(gap, np.nan, np.nanmean(a, axis=0))
        ax.plot(x, mean, color=COLORS[mode], lw=2.2, label=LABELS[mode])
        finite.append(a[np.isfinite(a)])
    if accuracy and finite and sum(len(f) for f in finite):
        allv = np.concatenate(finite)
        ax.set_ylim(max(allv.min() - 0.02, 0), min(allv.max() + 0.01, 1.005))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right" if accuracy else "upper left")
    fig.tight_layout()
    return fig
