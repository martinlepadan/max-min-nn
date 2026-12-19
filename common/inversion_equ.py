"""Inversion of the equivalence of the V2 neuron.

The neuron computes `z = equ(mmp(A, y), b)`; the backward pass turns a target `t` on `z` into
a target on `y`. `upper_bound` and `lower_bound` bound the set `{v : equ(v, b) = t}`.
`previous_target_strauss` takes the greatest solution under the upper bounds;
`previous_target_complete` also uses the lower bounds and the current activation.

Acceptance test: `python -m common.inversion_equ`.
"""
import numpy as np

from common.fuzzy import equ, impl, mip, mmp


def upper_bound(t, b):
    """Greatest v such that equ(v, b) == t: min(impl(b, t), impl(1 - b, 1 - t))."""
    t = np.asarray(t, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.minimum(impl(b, t), impl(1.0 - b, 1.0 - t))


def lower_bound(t, b):
    """Least v such that equ(v, b) == t (dual of upper_bound)."""
    t = np.asarray(t, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.maximum(np.where(t <= 1.0 - b, 0.0, t),
                      np.where(1.0 - t <= b, 0.0, 1.0 - t))


def previous_target_strauss(A, b, t):
    """Variant A: greatest solution y of mmp(A, y) <= upper_bound(t, b)."""
    return mip(np.asarray(A, dtype=float).T, upper_bound(t, b))


def previous_target_complete(A, b, t, y0, tol=1e-12):
    """Variant B: the current activation `y0` capped at the greatest solution of variant A,
    then raised, one component per row, until mmp(A, y) reaches lower_bound(t, b).
    Rows that cannot reach their lower bound are skipped."""
    A = np.asarray(A, dtype=float)
    u, l = upper_bound(t, b), lower_bound(t, b)
    ystar = mip(A.T, u)                              # greatest solution of mmp(A, y) <= u
    y = np.minimum(np.asarray(y0, dtype=float), ystar)   # move y0 no more than needed
    for i in range(len(t)):                          # raise the violated floors
        if mmp(A, y)[i] >= l[i] - tol:
            continue
        J = np.where(np.minimum(A[i], ystar) >= l[i] - tol)[0]
        if len(J) == 0:                              # unsatisfiable row: skipped
            continue
        j = J[np.argmin(np.maximum(l[i] - y[J], 0.0))]
        y[j] = max(y[j], l[i])
    return y


def previous_target_v3(A, b, t):
    """Baseline shortcut mip(A.T, equ(t, b)), kept for comparison."""
    return mip(np.asarray(A, dtype=float).T, equ(t, b))


# Acceptance test

def _forward(A, b, y):
    return equ(mmp(A, y), b)


def _test_one_layer(rng, n_trials=20000, tol=1e-9):
    """One layer: build t = _forward(A, b, y), invert it with both variants (B from a random
    y0) and count the trials where the forward pass gives t back. Return (okA, okB, n_trials)."""
    okA = okB = 0
    for _ in range(n_trials):
        m, n = rng.integers(1, 7), rng.integers(1, 7)
        A = rng.random((m, n))
        b = rng.random(m)
        t = _forward(A, b, rng.random(n))
        y0 = rng.random(n)
        if np.allclose(_forward(A, b, previous_target_strauss(A, b, t)), t, atol=tol):
            okA += 1
        if np.allclose(_forward(A, b, previous_target_complete(A, b, t, y0)), t, atol=tol):
            okB += 1
    return okA, okB, n_trials


def _test_deep(rng, depth, n_trials=4000, tol=1e-9):
    """Deep network: back-propagate a reachable target through `depth` layers, with current
    activations taken from another input than the one that produced the target, and count
    the exact reconstructions. Return (okA, okB, n_trials)."""
    okA = okB = 0
    for _ in range(n_trials):
        widths = [int(rng.integers(2, 7)) for _ in range(depth + 1)]
        A = [rng.random((widths[k + 1], widths[k])) for k in range(depth)]
        b = [rng.random(widths[k + 1]) for k in range(depth)]

        # target produced by an actual input
        z = rng.random(widths[0])
        for k in range(depth):
            z = _forward(A[k], b[k], z)
        target = z

        # current activations from another input
        acts = [rng.random(widths[0])]
        for k in range(depth):
            acts.append(_forward(A[k], b[k], acts[-1]))

        # backward pass, then forward pass from the propagated targets
        tA = tB = target
        for k in reversed(range(depth)):
            tA = previous_target_strauss(A[k], b[k], tA)
            tB = previous_target_complete(A[k], b[k], tB, acts[k])

        zA = zB = None
        za, zb = tA, tB
        for k in range(depth):
            za = _forward(A[k], b[k], za)
            zb = _forward(A[k], b[k], zb)
        if np.allclose(za, target, atol=tol):
            okA += 1
        if np.allclose(zb, target, atol=tol):
            okB += 1
    return okA, okB, n_trials


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    okA, okB, n = _test_one_layer(rng)
    print(f"1 layer       strauss {okA}/{n}   complete {okB}/{n}   (expected 20000/20000 for both)")
    for depth in (2, 3, 4):
        okA, okB, n = _test_deep(rng, depth)
        print(f"{depth} layers    strauss {okA/n:5.1%}   complete {okB/n:5.1%}   "
              f"(expected A~35/27/34%, B~79/70/69%)")
