"""Matplotlib helpers (kept free of Streamlit so they can be reused in notebooks)."""
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE_COLOR = "#B33A3A"   # baseline = red
CONS_COLOR = "#1E6E5C"   # constrained = green
CATCH_COLOR = "#C98A1B"  # catch-and-prune = amber
ARMS = (("baseline", BASE_COLOR, "baseline (plain Optuna)"),
        ("catch_prune", CATCH_COLOR, "catch & prune (after fit)"),
        ("constrained", CONS_COLOR, "constrained (schema first)"))


def _annotate(ax, m, fmt="{:d}"):
    thr = m.max() / 2 if m.max() else 1
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center",
                    color="white" if m[i, j] > thr else "black", fontsize=9 if m.shape[0] > 5 else 12)


def fig_confusion(cm: np.ndarray, labels: List[str], title: str):
    size = 3.2 if len(labels) <= 3 else (4.2 if len(labels) <= 5 else 5.2)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=10)
    _annotate(ax, cm)
    fig.tight_layout()
    return fig


def fig_validity(counts: Dict[str, int]):
    m = np.array([[counts["TN"], counts["FN"]], [counts["FP"], counts["TP"]]])
    # rows = what really happens, columns = what the schema says
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(m, cmap="Greens")
    ax.set_xticks([0, 1], ["Schema: ALLOW", "Schema: BLOCK"])
    ax.set_yticks([0, 1], ["Really works", "Really fails"])
    ax.set_title("Schema verdict vs real fit")
    _annotate(ax, m)
    # mark the two bad cells
    for (i, j) in [(0, 1), (1, 0)]:
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="#B45309", lw=3))
    fig.tight_layout()
    return fig


def fig_curves(series: Dict[str, List[np.ndarray]], x: np.ndarray, xlabel: str, title: str):
    """series: mode -> list of best-so-far arrays (one per seed) on common x."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for mode, color, label in ARMS:
        arrs = series.get(mode)
        if not arrs:
            continue
        a = np.vstack(arrs)
        with np.errstate(all="ignore"):
            mean = np.nanmean(a, axis=0)
            sd = np.nanstd(a, axis=0)
        ax.plot(x, mean, color=color, label=label, lw=2)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("best validation accuracy so far")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig
