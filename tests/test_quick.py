"""Quick checks of the repository.

    python -m tests.test_quick          # no extra dependency
    pytest tests                         # if pytest is installed

Covers the Goedel identities, Sanchez and Chebyshev on small systems, V2-Delta on MONK-1
(score, rule fidelity, pruning) and one benchmark cell against the versioned results store.
"""
import json
import os

import numpy as np

from common.fuzzy import chebyshev, equ, greatest, impl, literals, mmp, mmp_batch
from experiments.datasets import DATASETS, score
from models.v2.credit_delta import V2Delta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Algebra

def test_switch():
    """`equ(u, 1) = u` and `equ(u, 0) = 1 - u`: the switch selects between OR and NOR."""
    u = np.linspace(0.0, 1.0, 11)
    assert np.allclose(equ(u, 1.0), u)
    assert np.allclose(equ(u, 0.0), 1.0 - u)


def test_godel_implication():
    """`impl(a, b)` is 1 if `a <= b`, else `b`; it is the residuum of `min`."""
    assert impl(0.3, 0.7) == 1.0
    assert impl(0.7, 0.3) == 0.3
    assert impl(0.5, 0.5) == 1.0
    a, b = np.random.default_rng(0).random((2, 200))
    assert np.all(np.minimum(a, impl(a, b)) <= b + 1e-12)       # min(a, impl(a, b)) <= b


def test_max_min_product():
    """`mmp_batch` applies `mmp` to each row of the batch."""
    rng = np.random.default_rng(0)
    A, Z = rng.random((4, 6)), rng.random((10, 6))
    expected = np.array([mmp(A, z) for z in Z])
    assert np.allclose(mmp_batch(A, Z), expected)


def test_literals():
    X = np.array([[0.2, 0.9]])
    assert np.allclose(literals(X), [[0.2, 0.9, 0.8, 0.1]])


# Solving

def test_sanchez_solves_consistent_systems():
    """Sanchez's theorem: if `mmp(G, b) = y` has a solution, `min_n impl(G_n, y_n)` is one,
    and it is the greatest."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        G = rng.random((20, 6))
        true_b = rng.random(6)
        y = mmp_batch(true_b[None, :], G).ravel()        # consistent by construction
        b = greatest(G, y)
        assert np.abs(mmp_batch(b[None, :], G).ravel() - y).max() <= 1e-9
        assert np.all(b >= true_b - 1e-12)


def test_chebyshev_exact_on_a_consistent_system():
    """On a consistent system, the Chebyshev approximation relaxes nothing (Delta near 0)."""
    rng = np.random.default_rng(1)
    G = rng.random((30, 5))
    y = mmp_batch(rng.random(5)[None, :], G).ravel()
    b = chebyshev(G, y)
    assert np.abs(mmp_batch(b[None, :], G).ravel() - y).max() <= 1e-6


def test_chebyshev_does_not_collapse():
    """On an inconsistent system, the greatest solution collapses (error 1) and Chebyshev
    reaches the minimal error (0.5)."""
    G = np.array([[1.0], [1.0]])
    y = np.array([1.0, 0.0])                             # same input, two opposite targets
    sanchez_error = np.abs(mmp_batch(greatest(G, y)[None, :], G).ravel() - y).max()
    chebyshev_error = np.abs(mmp_batch(chebyshev(G, y)[None, :], G).ravel() - y).max()
    assert sanchez_error == 1.0
    assert abs(chebyshev_error - 0.5) <= 1e-6


# Model

def test_v2delta_recovers_monk1():
    """MONK-1, seed 0, 50/50 split: test score 1.0, rule fidelity 1.0, four rules."""
    _, loader, task, _ = DATASETS["monk1"]
    Xtr, ytr, Xte, yte = loader(0)
    model = V2Delta.fit(Xtr, ytr, seed=0)
    assert score(task, yte, model.predict_proba(Xte)) == 1.0
    assert model.rule_fidelity(Xte) == 1.0
    assert len(model.rules()) == 4                      # (a1 = a2) as three rules, plus (a5 = 1)


def test_pruning_keeps_the_training_predictions():
    """Pruning with the `exact` criterion leaves the predictions on the training set unchanged."""
    Xtr, ytr, _, _ = DATASETS["monk1"][1](0)
    model = V2Delta.fit(Xtr, ytr, prune=False, seed=0)
    before = model.predict_proba(Xtr).copy()
    model.prune(Xtr, ytr, criterion="exact")
    assert np.allclose(model.predict_proba(Xtr), before)


# Protocol

def test_benchmark_cell_matches_the_store():
    """CART on MONK-1, 5 seeds x 5 folds: the recomputed cell equals the one stored in
    `results/cv_benchmark.json` exactly. A failure means that the data, the split or the score
    computation changed, so the store no longer matches the code."""
    import argparse

    from experiments.compared_models import fit_cart
    from experiments.protocol import scores_per_seed

    def fit_fn(ctx):
        model = fit_cart(ctx["Xtr"], ctx["ytr"], ctx["task"], ctx["seed"])
        return model.predict_proba(ctx["Xte"]), None

    cfg = argparse.Namespace(seeds=5, folds=5)
    obtained = scores_per_seed("monk1", cfg, fit_fn)
    with open(os.path.join(ROOT, "results", "cv_benchmark.json"), encoding="utf-8") as f:
        expected = json.load(f)["cells"]["s5f5|benchmark|monk1|cart"]["v"]
    assert obtained["scores"] == expected["scores"]
    assert obtained["folds"] == expected["folds"]


def main():
    tests = [(name, f) for name, f in sorted(globals().items())
             if name.startswith("test_") and callable(f)]
    failures = 0
    for name, f in tests:
        try:
            f()
            print(f"ok      {name}")
        except AssertionError as exc:
            failures += 1
            print(f"ÉCHEC   {name}  {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} contrôles passés")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
