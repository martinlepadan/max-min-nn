"""Quick checks of the repository.

    python -m tests.test_rapide          # no extra dependency
    pytest tests                         # if pytest is installed

Covers the Goedel identities, Sanchez and Chebyshev on small systems, V2-Delta on MONK-1
(score, rule fidelity, pruning) and one benchmark cell against the versioned results store.
"""
import json
import os

import numpy as np

from common.fuzzy import chebyshev, equ, greatest, impl, literals, mmp, mmp_batch
from experiences.jeux import DATASETS, score
from models.v2.credit_delta import V2Delta

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Algebra

def test_interrupteur():
    """`equ(u, 1) = u` and `equ(u, 0) = 1 - u`: the switch selects between OR and NOR."""
    u = np.linspace(0.0, 1.0, 11)
    assert np.allclose(equ(u, 1.0), u)
    assert np.allclose(equ(u, 0.0), 1.0 - u)


def test_implication_de_godel():
    """`impl(a, b)` is 1 if `a <= b`, else `b`; it is the residuum of `min`."""
    assert impl(0.3, 0.7) == 1.0
    assert impl(0.7, 0.3) == 0.3
    assert impl(0.5, 0.5) == 1.0
    a, b = np.random.default_rng(0).random((2, 200))
    assert np.all(np.minimum(a, impl(a, b)) <= b + 1e-12)       # min(a, impl(a, b)) <= b


def test_produit_max_min():
    """`mmp_batch` applies `mmp` to each row of the batch."""
    rng = np.random.default_rng(0)
    A, Z = rng.random((4, 6)), rng.random((10, 6))
    attendu = np.array([mmp(A, z) for z in Z])
    assert np.allclose(mmp_batch(A, Z), attendu)


def test_litteraux():
    X = np.array([[0.2, 0.9]])
    assert np.allclose(literals(X), [[0.2, 0.9, 0.8, 0.1]])


# Solving

def test_sanchez_resout_les_systemes_coherents():
    """Sanchez's theorem: if `mmp(G, b) = y` has a solution, `min_n impl(G_n, y_n)` is one,
    and it is the greatest."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        G = rng.random((20, 6))
        b_vrai = rng.random(6)
        y = mmp_batch(b_vrai[None, :], G).ravel()        # consistent by construction
        b = greatest(G, y)
        assert np.abs(mmp_batch(b[None, :], G).ravel() - y).max() <= 1e-9
        assert np.all(b >= b_vrai - 1e-12)


def test_chebyshev_exact_sur_un_systeme_coherent():
    """On a consistent system, the Chebyshev approximation relaxes nothing (Delta near 0)."""
    rng = np.random.default_rng(1)
    G = rng.random((30, 5))
    y = mmp_batch(rng.random(5)[None, :], G).ravel()
    b = chebyshev(G, y)
    assert np.abs(mmp_batch(b[None, :], G).ravel() - y).max() <= 1e-6


def test_chebyshev_ne_s_effondre_pas():
    """On an inconsistent system, the greatest solution collapses (error 1) and Chebyshev
    reaches the minimal error (0.5)."""
    G = np.array([[1.0], [1.0]])
    y = np.array([1.0, 0.0])                             # same input, two opposite targets
    erreur_sanchez = np.abs(mmp_batch(greatest(G, y)[None, :], G).ravel() - y).max()
    erreur_chebyshev = np.abs(mmp_batch(chebyshev(G, y)[None, :], G).ravel() - y).max()
    assert erreur_sanchez == 1.0
    assert abs(erreur_chebyshev - 0.5) <= 1e-6


# Model

def test_v2delta_retrouve_monk1():
    """MONK-1, seed 0, 50/50 split: test score 1.0, rule fidelity 1.0, four rules."""
    _, chargeur, tache, _ = DATASETS["monk1"]
    Xtr, ytr, Xte, yte = chargeur(0)
    modele = V2Delta.fit(Xtr, ytr, seed=0)
    assert score(tache, yte, modele.predict_proba(Xte)) == 1.0
    assert modele.fidelite_lecture(Xte) == 1.0
    assert len(modele.rules()) == 4                      # (a1 = a2) as three rules, plus (a5 = 1)


def test_elagage_ne_change_pas_les_predictions_du_train():
    """Pruning with the `exact` criterion leaves the predictions on the training set unchanged."""
    Xtr, ytr, _, _ = DATASETS["monk1"][1](0)
    modele = V2Delta.fit(Xtr, ytr, prune=False, seed=0)
    avant = modele.predict_proba(Xtr).copy()
    modele.prune(Xtr, ytr, critere="exact")
    assert np.allclose(modele.predict_proba(Xtr), avant)


# Protocol

def test_cellule_du_banc_identique_au_magasin():
    """CART on MONK-1, 5 seeds x 5 folds: the recomputed cell equals the one stored in
    `resultats/banc_cv.json` exactly. A failure means that the data, the split or the score
    computation changed, so the store no longer matches the code."""
    import argparse

    from experiences.modeles import fit_cart
    from experiences.protocole import scores_par_graine

    def ajuste(ctx):
        modele = fit_cart(ctx["Xtr"], ctx["ytr"], ctx["tache"], ctx["graine"])
        return modele.predict_proba(ctx["Xte"]), None

    cfg = argparse.Namespace(seeds=5, folds=5)
    obtenu = scores_par_graine("monk1", cfg, ajuste)
    with open(os.path.join(RACINE, "resultats", "banc_cv.json"), encoding="utf-8") as f:
        attendu = json.load(f)["cellules"]["s5f5|banc|monk1|cart"]["v"]
    assert obtenu["scores"] == attendu["scores"]
    assert obtenu["plis"] == attendu["plis"]


def main():
    tests = [(nom, f) for nom, f in sorted(globals().items())
             if nom.startswith("test_") and callable(f)]
    echecs = 0
    for nom, f in tests:
        try:
            f()
            print(f"ok      {nom}")
        except AssertionError as exc:
            echecs += 1
            print(f"ÉCHEC   {nom}  {exc}")
    print(f"\n{len(tests) - echecs}/{len(tests)} contrôles passés")
    return 1 if echecs else 0


if __name__ == "__main__":
    raise SystemExit(main())
