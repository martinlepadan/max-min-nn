"""Figures drawn from the results store, without recomputing anything.

    python -m experiments.result_figures                      # every figure that has its data
    python -m experiments.result_figures --figures models pruning

    models    fig_results_models    the four models on the five datasets of the report
    pruning   fig_results_pruning   units, literals and score before and after pruning
    real      fig_results_real      V2-Delta against CART on the six real datasets

Each figure is written as a PDF and as a PNG (the README shows the PNG). A figure whose cells
are missing from the store is skipped.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.compared_models import MODELS
from experiments.protocol import DATASET_KEYS, REAL_BLOCK_DATASETS, DATASET_NAMES, Store, raw_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BLUE = "#257de0"         # the proposed model, and "after pruning"
ORANGE = "#f47230"       # the proposed model with ratchet pruning
GREY = "#666666"         # reference models, and "before pruning"
TEXT = "#191919"
SOFT = "#666666"         # axis labels and ticks
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 8,
    "text.color": TEXT, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def _style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)


def _seed_rows(ax, rows):
    """Draw one row per model: its scores per seed as dots, their median as a tick and as a
    number at the right edge of the panel.

    `rows` lists `(label, scores, colour)` from top to bottom."""
    for position, (label, scores, colour) in enumerate(rows):
        y = len(rows) - 1 - position
        ax.scatter(scores, [y] * len(scores), s=14, color=colour, alpha=0.55,
                   linewidths=0, zorder=3)
        median = float(np.median(scores))
        ax.plot([median, median], [y - 0.3, y + 0.3], color=colour, linewidth=1.6, zorder=4)
        ax.annotate(f"{median:.3f}", (1.0, y), xycoords=("axes fraction", "data"),
                    xytext=(3, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=6.5, color=TEXT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _, _ in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.4)


def _comparison(store, block, datasets, models, title):
    """One panel per dataset, one row per model. Return the figure, or None if a cell of
    `block` is missing."""
    cells = {(d, m): store.val(f"{block}|{d}|{m}") for d in datasets for m in models}
    if not all(cells.values()):
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(1.6 * len(datasets) + 0.9, 0.3 * len(models) + 0.95),
                             sharey=True)
    for ax, dataset in zip(axes, datasets):
        task = raw_dataset(dataset)[2]
        colours = {"v2d": BLUE, "v2d_ratchet": ORANGE}
        rows = [(MODELS[m][0], cells[dataset, m]["scores"], colours.get(m, GREY))
                for m in models]
        _seed_rows(ax, rows)
        _style(ax)
        ax.set_title(DATASET_NAMES[dataset], color=TEXT)
        ax.set_xlabel("R2" if task == "regression" else "accuracy")
        low = min(min(scores) for _, scores, _ in rows)
        ax.set_xlim(low - 0.08 * (1.0 - low) - 0.01, 1.0 + 0.04 * (1.0 - low) + 0.005)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    fig.suptitle(title, x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.3)
    return fig


def figure_models(store):
    return _comparison(store, "benchmark", DATASET_KEYS, ["v2d", "cart", "v1", "v2"],
                       "Out-of-fold score per seed (dots) and median (tick), "
                       "5-fold cross-validation, 5 seeds")


def figure_real(store):
    return _comparison(store, "real", REAL_BLOCK_DATASETS,
                       ["v2d", "v2d_ratchet", "cart", "cartcv"],
                       "Real datasets: out-of-fold accuracy per seed (dots) and median (tick)")


def _dumbbells(ax, datasets, before, after, fmt):
    """Draw one row per dataset, from its `before` value (grey) to its `after` value (blue)."""
    for position, dataset in enumerate(datasets):
        y = len(datasets) - 1 - position
        a, b = before[dataset], after[dataset]
        ax.plot([a, b], [y, y], color=GRID, linewidth=2.0, zorder=2)
        ax.scatter([a], [y], s=26, facecolors="white", edgecolors=GREY, linewidths=1.2, zorder=3)
        ax.scatter([b], [y], s=26, color=BLUE, linewidths=0, zorder=4)
        ax.annotate(fmt.format(b), (b, y), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels([DATASET_NAMES[d] for d in reversed(datasets)])
    ax.set_ylim(-0.6, len(datasets) - 0.3)
    _style(ax)


def figure_pruning(store):
    cells = {d: store.val(f"pruning|{d}") for d in DATASET_KEYS}
    if not all(cells.values()):
        return None
    mean = {key: {d: float(np.mean(cells[d][key])) for d in DATASET_KEYS}
            for key in ("u_before", "u_after", "l_before", "l_after")}
    median = {key: {d: float(np.median(cells[d][key])) for d in DATASET_KEYS}
              for key in ("before", "after")}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4), sharey=True)
    _dumbbells(axes[0], DATASET_KEYS, mean["u_before"], mean["u_after"], "{:.0f}")
    axes[0].set_title("Units in the last AND layer", color=TEXT)
    axes[0].set_xlim(0, 34)
    _dumbbells(axes[1], DATASET_KEYS, mean["l_before"], mean["l_after"], "{:.1f}")
    axes[1].set_title("Literals per clause", color=TEXT)
    axes[1].set_xlim(0, 100)
    _dumbbells(axes[2], DATASET_KEYS, median["before"], median["after"], "{:.3f}")
    axes[2].set_title("Out-of-fold score", color=TEXT)
    axes[2].set_xlim(0.86, 1.01)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=5,
                          markerfacecolor="white", markeredgecolor=GREY, label="before pruning"),
               plt.Line2D([], [], marker="o", linestyle="", markersize=5,
                          markerfacecolor=BLUE, markeredgecolor=BLUE, label="after pruning")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=7)
    fig.suptitle("Pruning, 5-fold cross-validation, 5 seeds", x=0.01, ha="left",
                 fontsize=9, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


FIGURES = {"models": ("fig_results_models", figure_models),
           "pruning": ("fig_results_pruning", figure_pruning),
           "real": ("fig_results_real", figure_real)}


def main():
    parser = argparse.ArgumentParser(description="Figures drawn from the results store.")
    parser.add_argument("--figures", nargs="+", default=list(FIGURES), choices=list(FIGURES))
    parser.add_argument("--store", default=os.path.join(ROOT, "results", "cv_benchmark.json"))
    parser.add_argument("--prefix", default="s5f5",
                        help="key prefix of the run: s<seeds>f<folds> (default: s5f5)")
    parser.add_argument("--out", default=os.path.join(ROOT, "figures"), help="output directory")
    args = parser.parse_args()

    store = Store(args.store, args.prefix)
    os.makedirs(args.out, exist_ok=True)
    for name in args.figures:
        stem, draw = FIGURES[name]
        fig = draw(store)
        if fig is None:
            print(f"{name}: cells missing from the store, skipped")
            continue
        path = os.path.join(args.out, stem)
        fig.savefig(path + ".pdf")
        fig.savefig(path + ".png", dpi=200)
        plt.close(fig)
        print(f"{name}: {path}.pdf and .png")


if __name__ == "__main__":
    main()
