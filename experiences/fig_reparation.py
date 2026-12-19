"""Solving regimes and test score per epoch, on graded values (XNOR) and 0/1 indicators (MONK-2).

    python -m experiences.fig_reparation                 # both datasets, into figures/
    python -m experiences.fig_reparation --jeux monk2    # figure 2 of the report only

Writes `figures/fig_reparation_<dataset>.pdf` and prints the plotted values. Each epoch records
the share of active neurons in each regime (direct meet, relaxed, repaired) and the score of
the model obtained by solving the head on the current clauses. Only one AND layer is trained,
so that the head can be solved after every epoch; the delivered model has two.
"""
import argparse
import os
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# the head is solved by `chebyshev(U, y)`, as in models/v2/credit_delta.py
from common.fuzzy import chebyshev as resoudre_tete, impl, mmp
from experiences.jeux import DATASETS

plt.rcParams.update({"font.family": "serif", "font.size": 9})

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, E, K = 32, 5, 2
NATURE = {"xnor": "gradué", "monk2": "indicatrices"}


def litteraux(X):
    return np.hstack([X, 1.0 - X])


def score(y, p):
    """R2 if the target has more than 10 distinct values, accuracy at threshold 0.5 otherwise."""
    if len(np.unique(np.round(y, 6))) > 10:
        return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(np.mean((p >= 0.5) == (y >= 0.5)))


def une_figure(jeu, nature, dossier, graine=0):
    _, loader, _, _ = DATASETS[jeu]
    Xtr, ytr, Xte, yte = loader(graine)
    V, Vte = litteraux(Xtr), litteraux(Xte)
    P = np.flatnonzero(ytr > 0)
    IMP = np.array([impl(V[n], 1.0 - ytr[n]) for n in P])

    def active(A, M):
        return 1.0 - np.array([mmp(A, M[m]) for m in range(len(M))])

    def resoudre(G):
        """Solve the clause of cluster `G` and return `(clause, regime)`.

        `meet`: the meet exceeds no target. `relachee`: it does, and `1 - min y > 0` over the
        cluster allows a relaxation; the meet is returned as is, the relaxation is not
        computed here. `reparee`: blockers were removed from the cluster."""
        C, ampute = list(G), False
        for _ in range(64):
            A = np.min(IMP[C], axis=0)
            if np.maximum(active(A, V) - ytr, 0).max() <= 1e-9:
                return A, ("reparee" if ampute else "meet")
            if 1.0 - ytr[P[C]].min() > 1e-9:
                return A, "relachee"
            m = int(np.argmax(active(A, V) - ytr))
            seuil = 1.0 - ytr[m]
            cand = [j for j in range(V.shape[1]) if V[m, j] >= seuil - 1e-9]
            if not cand:
                break
            bloc = {j: [c for c in C if IMP[c][j] < seuil - 1e-9] for j in cand}
            j = min(bloc, key=lambda k: len(bloc[k]))
            if not bloc[j] or len(bloc[j]) >= len(C):
                break
            C, ampute = [c for c in C if c not in bloc[j]], True
            if not C:
                break
        return (np.min(IMP[C], axis=0) if C else np.ones(V.shape[1])), "reparee"

    rng = np.random.default_rng(graine)
    A = rng.random((W, V.shape[1]))
    parts = {"meet": [], "relachee": [], "reparee": []}
    scores = []

    for e in range(E):
        cout = np.array([[np.maximum(active(np.minimum(A[i], IMP[a]), V) - ytr, 0).max()
                          for i in range(W)] for a in range(len(P))])
        choix = np.argsort(cout, axis=1)[:, :K]
        compte, actifs = {"meet": 0, "relachee": 0, "reparee": 0}, 0
        for i in range(W):
            G = np.flatnonzero((choix == i).any(axis=1))
            if not len(G):
                continue
            actifs += 1
            A[i], regime = resoudre(G)
            compte[regime] += 1
        for r in parts:
            parts[r].append(100.0 * compte[r] / max(actifs, 1))

        U = np.array([active(A[i], V) for i in range(W)]).T          # (N, W)
        Bt = resoudre_tete(U, ytr)
        Ute = np.array([active(A[i], Vte) for i in range(W)]).T
        scores.append(score(yte, np.array([mmp(Bt, Ute[m]) for m in range(len(Ute))])))

        print(f"[{jeu}] époque {e+1} : {actifs} neurones actifs — "
              + ", ".join(f"{r} {parts[r][-1]:.0f} %" for r in parts)
              + f" — score {scores[-1]:.3f}", flush=True)

    ep = np.arange(1, E + 1)
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for r, lab, mk, fc in [("meet", "MAJ direct", "o", "black"),
                           ("relachee", "Chebyshev", "s", "white"),
                           ("reparee", "Suppression", "^", "grey")]:
        ax.plot(ep, parts[r], "-", marker=mk, ms=4, color="black", markerfacecolor=fc, label=lab)
    ax.set_xlabel("epoch")
    ax.set_ylabel("part des neurones actifs (%)")
    ax.set_xticks(ep)
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.2)

    ax2 = ax.twinx()
    metrique = "$R^2$" if len(np.unique(np.round(yte, 6))) > 10 else "accuracy"
    ax2.plot(ep, scores, "--", marker="d", ms=4, color="0.35", label=metrique)
    ax2.set_ylabel(f"{metrique}")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="center right", fontsize=8)

    fig.tight_layout()
    chemin = os.path.join(dossier, f"fig_reparation_{jeu}.pdf")
    fig.savefig(chemin, bbox_inches="tight")
    plt.close(fig)
    print(f"[{jeu}] {nature} -> {chemin}\n")


def main():
    ap = argparse.ArgumentParser(
        description="Solving regimes and test score per epoch (figure 2 of the report).")
    ap.add_argument("--jeux", nargs="+", default=list(NATURE), choices=list(NATURE),
                    help="datasets to plot (default: xnor and monk2)")
    ap.add_argument("--graine", type=int, default=0, help="seed of the split and of the weights")
    ap.add_argument("--out", default=os.path.join(RACINE, "figures"),
                    help="output directory (default: figures/)")
    cfg = ap.parse_args()
    os.makedirs(cfg.out, exist_ok=True)
    for jeu in cfg.jeux:
        try:
            une_figure(jeu, NATURE[jeu], cfg.out, cfg.graine)
        except Exception:
            print(f"[{jeu}] ÉCHEC :")
            traceback.print_exc()


if __name__ == "__main__":
    main()
