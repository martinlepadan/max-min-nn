"""Five figures illustrating the training of V2-Delta (none is in the final report).

    python -m experiments.appendix_figures                  # all five, into figures/
    python -m experiments.appendix_figures --figures 1 5    # only these

    1  fig_distribution.pdf   credit distribution over the units
    2  fig_weights.pdf         collapse of the veto weights at the first meet
    3  fig_delta.pdf         overshoot E(Delta) and fixed point Delta*
    4  fig_pruning.pdf       clause length before and after pruning (BCW)
    5  fig_costs.pdf         cost matrices, first and last epoch

MONK-2 unless stated, seed 0, 50/50 split, default settings of the model. Clusters, costs and
weights are recorded through the `trace` argument of `models.v2.credit_delta._layer`.
"""
import argparse
import os
import sys
import time
import traceback

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Shared plot style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "pdf.fonttype": 42,          # embed fonts as Type 42 (TrueType), not Type 3
    "ps.fonttype": 42,
    "axes.axisbelow": True,
})
# grey levels, for black-and-white printing: light for the first epoch, black for the last,
# which is drawn last and so stays on top
GREY = ["0.78", "0.62", "0.46", "0.26", "0.05"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "figures")       # overridden by `--out`

from common.fuzzy import greatest, literals                                      # noqa: E402
from experiments.datasets import DATASETS                                            # noqa: E402
from models.v2.credit_delta import (TOL, V2Delta, _layer, activation,           # noqa: E402
                                    clause_chebyshev)


_TRACES = {}


def first_layer_trace(key="monk2"):
    """Train the first AND layer on dataset `key` (seed 0, default settings) and return its trace.

    The trace is the dictionary filled by `_layer(trace=...)`, with `sizes` (epochs, units),
    `name`, `V`, `y`, `A`, `U` and `X` added. Cached per dataset."""
    if key in _TRACES:
        return _TRACES[key]
    name, loader, _, _ = DATASETS[key]
    Xtr, ytr, Xte, yte = loader(0)
    V = literals(np.asarray(Xtr, float), signed=True)         # vocabulary of the first layer
    y = np.asarray(ytr, float).ravel()
    rng = np.random.default_rng(0)                            # same seed as V2Delta.fit(seed=0)
    t0 = time.perf_counter()
    tr = {}
    A, U = _layer(V, y, V2Delta.SIZES[0], V2Delta.EPOCHS, V2Delta.K, rng, trace=tr)
    tr["tailles"] = np.array([[len(g) for g in clusters] for clusters in tr["grappes"]])
    tr.update(name=name, V=V, y=y, A=A, U=U, X=Xtr)
    print(f"   [{name}] couche ET n°1 entraînée en {time.perf_counter() - t0:.1f}s "
          f"— {V.shape[0]} exemples, {V.shape[1]} littéraux, {len(tr['pos'])} positifs, "
          f"{V2Delta.SIZES[0]} unités")
    _TRACES[key] = tr
    return tr


def save_figure(fig, name):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"   → {path}")
    return path


# Figure 1: credit distribution
def figure_1():
    """credit distribution over the units (MONK-2, first AND layer)"""
    tr = first_layer_trace("monk2")
    T = tr["tailles"]                                          # (epochs, units)

    print("\n   Tailles de grappes par époque (unités TRIÉES par taille décroissante, "
          "l'ordre change d'une époque à l'autre) :")
    for e in range(T.shape[0]):
        row = np.sort(T[e])[::-1]
        print(f"     époque {e + 1} | " + " ".join(f"{v:3d}" for v in row)
              + f"  | total {row.sum():4d}  actives {int((row > 0).sum()):2d}"
                f"  max {row.max():3d}")
    print("   Tailles de grappes par époque (unités DANS L'ORDRE DU RÉSEAU, u0 … u31) :")
    for e in range(T.shape[0]):
        print(f"     époque {e + 1} | " + " ".join(f"{v:3d}" for v in T[e]))
    P = len(tr["pos"])
    print(f"   ({P} positifs × K={V2Delta.K} = {P * V2Delta.K} attributions par époque ; "
          f"part de la plus grosse grappe à la dernière époque : {T[-1].max() / P:.1%} des positifs)")

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    x = np.arange(1, T.shape[1] + 1)
    for e in range(T.shape[0]):
        ax.plot(x, np.sort(T[e])[::-1], marker="os^Dv"[e % 5], markersize=3.5,
                linewidth=1.1, color=GREY[e % len(GREY)], label=f"époque {e + 1}")
    ax.set_xlabel("unités, triées par taille de grappe décroissante")
    ax.set_ylabel("exemples positifs attribués")
    ax.set_xlim(0.5, T.shape[1] + 0.5)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    return save_figure(fig, "fig_distribution.pdf")


# Figure 2: collapse of the weights
def figure_2():
    """collapse of the veto weights at the first meet (MONK-2)"""
    tr = first_layer_trace("monk2")
    i = int(np.argmax(tr["tailles"][-1]))                      # unit with the largest final cluster
    d = tr["V"].shape[1]
    print(f"\n   Unité suivie : u{i} (grappe finale = {tr['tailles'][-1][i]} positifs, "
          f"{d} poids de véto).")

    zero_counts, inter, one_counts = [], [], []
    for A in tr["poids"]:                                      # poids[0] is the initialisation
        w = A[i]
        n0 = int((w <= TOL).sum())
        n1 = int((w >= 1.0 - TOL).sum())
        zero_counts.append(n0)
        one_counts.append(n1)
        inter.append(d - n0 - n1)
    for e, (a, b, c) in enumerate(zip(zero_counts, inter, one_counts)):
        tag = "initialisation" if e == 0 else f"après époque {e}"
        print(f"     {tag:>16s} | nuls {a:3d} | intermédiaires {b:3d} | pleins (=1) {c:3d}")

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    x = np.arange(len(zero_counts))
    ax.bar(x, zero_counts, color="0.88", edgecolor="black", linewidth=0.6,
           label="$A_{ij}=0$ (ignoré)")
    ax.bar(x, inter, bottom=zero_counts, color="0.58", edgecolor="black", linewidth=0.6,
           label="$0<A_{ij}<1$")
    ax.bar(x, one_counts, bottom=np.array(zero_counts) + np.array(inter), color="0.20",
           edgecolor="black", linewidth=0.6, label="$A_{ij}=1$ (véto plein)")
    ax.set_xticks(x)
    ax.set_xticklabels(["init."] + [str(e) for e in range(1, len(zero_counts))])
    ax.set_xlabel("époque (init. = poids tirés au hasard, avant le premier meet)")
    ax.set_ylabel("nombre de poids de véto")
    ax.set_ylim(0, d * 1.24)                     # headroom for the legend
    ax.grid(alpha=0.2, axis="y")
    ax.legend(frameon=False, loc="upper center", ncol=3, columnspacing=1.2,
              handlelength=1.4, borderaxespad=0.2)
    fig.tight_layout()
    return save_figure(fig, "fig_weights.pdf")


# Figure 3: overshoot E(Delta)
def _inconsistent_cluster(tr):
    """Return `(epoch, unit, cluster)` for the largest cluster whose system is inconsistent at
    Delta = 0, in the latest epoch that has one, or None."""
    V, y = tr["V"], tr["y"]
    best = None
    for e in range(len(tr["grappes"]))[::-1]:                  # last epoch first
        for i, G in enumerate(tr["grappes"][e]):
            if len(G) == 0:
                continue
            A0 = greatest(V[G], 1.0 - y[G])                    # meet at Delta = 0
            if np.maximum(activation(A0, V) - y, 0.0).max() > TOL:
                if best is None or len(G) > len(best[2]):
                    best = (e, i, G)
        if best is not None:
            return best
    return None


def figure_3():
    """overshoot E(Delta) and fixed point Delta*"""
    tr = first_layer_trace("monk2")
    found = _inconsistent_cluster(tr)
    if found is None:
        print("   Aucune grappe incohérente sur MONK-2 → repli sur BCW (jeu réel bruité).")
        tr = first_layer_trace("bcw")
        found = _inconsistent_cluster(tr)
        if found is None:
            raise RuntimeError("aucune grappe incohérente trouvée, ni sur MONK-2 ni sur BCW")
    e, i, G = found
    V, y = tr["V"], tr["y"]
    Vc, yc = V[G], y[G]
    print(f"\n   Grappe tracée : jeu {tr['nom']}, époque {e + 1}, unité u{i}, "
          f"{len(G)} positifs — système INCOHÉRENT à Δ = 0.")

    # E(Delta): largest excess over `y`, on all examples, of the meet of the cluster with its
    # targets on `mmp` relaxed to `min(1 - y + Delta, 1)`
    def E(delta):
        A = greatest(Vc, np.minimum(1.0 - yc + delta, 1.0))
        return float(np.maximum(activation(A, V) - y, 0.0).max())

    grid = np.linspace(0.0, 1.0, 501)
    curve = np.array([E(d) for d in grid])

    _, dstar = clause_chebyshev(Vc, yc, V, y, 1.0)             # bisection used by the model
    print(f"   Δ* = {dstar:.6f}   (E(0) = {curve[0]:.3f}, E(Δ*) = {E(dstar):.3f})")
    if np.allclose(curve, 1.0 - grid, atol=1e-9):
        print("   Note : sur ce jeu BINAIRE, E(Δ) vaut exactement 1 − Δ (les poids ne prennent")
        print("   que les valeurs 1 et Δ, donc l'activation sur un négatif non couvert vaut 1 − Δ),")
        print("   d'où l'intersection avec la bissectrice en Δ* = 1/2 exactement.")

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(grid, curve, color="0.05", linewidth=1.4, label=r"débordement $E(\Delta)$")
    ax.plot(grid, grid, color="0.55", linewidth=1.0, linestyle="--",
            label=r"première bissectrice $E = \Delta$")
    ax.plot([dstar], [dstar], marker="o", markersize=6, markerfacecolor="white",
            markeredgecolor="black", markeredgewidth=1.2, linestyle="none",
            label=rf"$\Delta^* = {dstar:.3f}$")
    ax.axvline(dstar, color="0.55", linewidth=0.7, linestyle=":")
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel("débordement")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(1.0, curve.max()) * 1.02)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return save_figure(fig, "fig_delta.pdf")


# Figure 4: effect of pruning
def figure_4():
    """clause length before and after pruning (BCW)"""
    import copy
    Xtr, ytr, Xte, yte = DATASETS["bcw"][1](0)                 # BCW, seed 0, 50/50 split
    t0 = time.perf_counter()
    before = V2Delta.fit(Xtr, ytr, prune=False, seed=0)         # default settings, no pruning
    n_before = np.array([int((before.A[k] > TOL).sum()) for k in range(len(before.A))])
    after = copy.deepcopy(before).prune(Xtr, ytr, criterion=V2Delta.CRITERION, quick=False)
    n_after = np.array([int((after.A[k] > TOL).sum()) for k in range(len(after.A))])
    print(f"\n   BCW, graine 0 ({time.perf_counter() - t0:.1f}s) : "
          f"{len(n_before)} clauses avant élagage ({n_before.mean():.2f} littéraux/clause, "
          f"médiane {np.median(n_before):.0f}, max {n_before.max()}) → "
          f"{len(n_after)} clauses après ({n_after.mean():.2f} littéraux/clause, "
          f"médiane {np.median(n_after):.0f}, max {n_after.max()}).")
    print(f"   Exactitude en test : {np.mean(before.predict(Xte) == yte):.3f} avant, "
          f"{np.mean(after.predict(Xte) == yte):.3f} après.")

    hi = int(max(n_before.max(), n_after.max()))
    step = max(1, int(np.ceil((hi + 1) / 24.0)))          # about 24 bins whatever `hi`
    bins = np.arange(-0.5, hi + step + 0.5, step)
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.hist(n_before, bins=bins, color="0.75", edgecolor="black", linewidth=0.7,
            hatch="//", alpha=0.85, label=f"avant ({len(n_before)} clauses)")
    ax.hist(n_after, bins=bins, color="white", edgecolor="black", linewidth=0.9,
            hatch="\\\\", alpha=0.85, label=f"après ({len(n_after)} clauses)")
    ax.set_xlabel("nombre de littéraux par clause"
                  + (f" (classes de {step})" if step > 1 else ""))
    ax.set_ylabel("nombre de clauses")
    ax.set_xlim(-0.5, hi + step - 0.5)
    ax.grid(alpha=0.2, axis="y")
    ax.legend(frameon=False)
    fig.tight_layout()
    return save_figure(fig, "fig_pruning.pdf")


# Figure 5: cost matrices
def figure_5():
    """cost matrices, first and last epoch (MONK-2)"""
    tr = first_layer_trace("monk2")
    C1, CN = tr["couts"][0], tr["couts"][-1]
    # rows of both maps are sorted on the last one: cheapest unit, then that cost
    order = np.lexsort((CN.min(axis=1), CN.argmin(axis=1)))
    C1, CN = C1[order], CN[order]
    vmin = float(min(C1.min(), CN.min()))
    vmax = float(max(C1.max(), CN.max()))
    print(f"\n   Coûts : {C1.shape[0]} positifs × {C1.shape[1]} unités, échelle commune "
          f"[{vmin:.3f}, {vmax:.3f}] ; moyenne époque 1 = {C1.mean():.3f}, "
          f"époque {len(tr['couts'])} = {CN.mean():.3f} ; "
          f"unités distinctes gagnantes : {len(np.unique(tr['couts'][0].argmin(axis=1)))} → "
          f"{len(np.unique(CN.argmin(axis=1)))}.")

    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.4), sharey=True)
    for ax, M, tag in zip(axs, (C1, CN), (1, len(tr["couts"]))):
        im = ax.imshow(M, cmap="Greys", vmin=vmin, vmax=vmax, aspect="auto",
                       interpolation="nearest")
        ax.set_xlabel(f"unités — époque {tag}")
        ax.grid(False)
    axs[0].set_ylabel("exemples positifs\n(triés par unité de coût minimal)")
    fig.tight_layout(rect=(0.0, 0.0, 0.88, 1.0))
    cax = fig.add_axes((0.90, 0.18, 0.025, 0.66))
    fig.colorbar(im, cax=cax, label=r"coût (débordement à $\Delta = 0$)")
    return save_figure(fig, "fig_costs.pdf")


# Command line
FIGURES = {1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4, 5: figure_5}


def main():
    global FIGDIR
    ap = argparse.ArgumentParser(description="Figures illustrating the training of V2-Delta.")
    ap.add_argument("--figures", nargs="+", type=int, default=sorted(FIGURES), choices=sorted(FIGURES),
                    help="numbers of the figures to produce (default: all)")
    ap.add_argument("--out", default=FIGDIR, help="output directory (default: figures/)")
    cfg = ap.parse_args()
    FIGDIR = cfg.out
    os.makedirs(FIGDIR, exist_ok=True)

    products = []
    for num in cfg.figures:
        function = FIGURES[num]
        print(f"\n=== FIGURE {num} — {function.__doc__ or function.__name__} ".ljust(90, "="))
        try:
            products.append(function())
        except Exception:                       # a failing figure does not stop the others
            print(f"   !! FIGURE {num} A ÉCHOUÉ :")
            traceback.print_exc()

    print("\n" + "=" * 90)
    print("Fichiers réellement produits :")
    for path in products:
        if os.path.exists(path):
            print(f"   {os.path.relpath(path):32s} {os.path.getsize(path) / 1024:8.1f} Kio")
        else:
            print(f"   {os.path.relpath(path):32s} MANQUANT")
    print(f"({len(products)}/{len(cfg.figures)} figures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
