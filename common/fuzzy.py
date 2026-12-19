"""Goedel algebra and max-min solving primitives shared by all models."""
import numpy as np
from typing import Union

Array = Union[np.ndarray, list]


def impl(a: Array, b: Array) -> np.ndarray:
    """Goedel implication: 1 if a <= b, else b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.where(a <= b, 1.0, b)


def eps(a: Array, b: Array) -> np.ndarray:
    """Epsilon product: `b` if `a < b`, else 0. Gives the least solution of a min-max system."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.where(a < b, b, 0.0)

def equ(u: Array, v: Array) -> np.ndarray:
    """Equivalence: max(min(u, v), min(1 - u, 1 - v))."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.maximum(np.minimum(u, v), np.minimum(1 - u, 1 - v))


def mmp(A: Array, x: Array) -> np.ndarray:
    """Max-min product: mmp(A, x)_i = max_j min(A_ij, x_j).

    `A` has 1, 2 or 3 dimensions; the max is taken over its last axis."""
    A = np.asarray(A, dtype=float)
    x = np.asarray(x, dtype=float)

    if A.ndim == 1:
        if A.shape[0] != x.shape[0]:
            raise ValueError("The size of A must match the size of x.")
        return np.max(np.minimum(A, x))

    elif A.ndim == 2:
        if A.shape[1] != x.shape[0]:
            raise ValueError("The number of columns in A must match the size of x.")
        return np.max(np.minimum(A, x), axis=1)
    
    elif A.ndim == 3:
        if A.shape[2] != x.shape[2]:
            raise ValueError("The number of columns in A must match the size of x.")
        return np.max(np.minimum(A, x), axis=2)

    else:
        raise ValueError("A must be either a 1D or 2D array.")


def mip(A: Array, x: Array) -> np.ndarray:
    """Min-implication product: mip(A, x)_i = min_j impl(A_ij, x_j).

    `A` has 1, 2 or 3 dimensions; the min is taken over its last axis."""
    A = np.asarray(A, dtype=float)
    x = np.asarray(x, dtype=float)

    if A.ndim == 1:
        if A.shape[0] != x.shape[0]:
            raise ValueError("The size of A must match the size of x.")
        return np.min(impl(A, x))

    elif A.ndim == 2:
        if A.shape[1] != x.shape[0]:
            raise ValueError("The number of columns in A must match the size of x.")
        return np.min(impl(A, x), axis=1)

    elif A.ndim == 3:
        if A.shape[2] != x.shape[2]:
            raise ValueError("The number of columns in A must match the size of x.")
        return np.min(impl(A, x), axis=2)
    else:
        raise ValueError("A must be either a 1D or 2D array.")

def mmp_batch(A, Z):
    """Batched max-min product: shape `(N, W)` for `A` of shape `(W, d)` and `Z` of shape `(N, d)`."""
    return np.minimum(A[None, :, :], Z[:, None, :]).max(axis=2)


# Solving primitives shared by the models, kept here to avoid circular imports.

def literals(X, signed=True):
    """Return the literals [X, 1 - X] (columns doubled). `signed=False` returns X unchanged,
    for a one-hot encoding that already holds both polarities."""
    X = np.asarray(X, dtype=float)
    return np.hstack([X, 1.0 - X]) if signed else X


def literal_names(names, n_cols, signed=True):
    """Names of the literals, aligned with the columns of `literals`. `names=None` gives
    x0, x1, ..."""
    if names is None:
        names = [f"x{j}" for j in range(n_cols)]
    return list(names) + [f"¬{c}" for c in names] if signed else list(names)


def greatest(Gamma, y):
    """Return Sanchez's greatest solution B of the max-min system mmp(Gamma, B) = y."""
    return np.min(impl(Gamma, y[:, None]), axis=0)


def chebyshev(Gamma, y, q=1.0, iters=40):
    """Chebyshev approximation of mmp(Gamma, B) = y: the solution for the smallest Delta such
    that the system with targets relaxed by Delta is consistent, found by bisection.

    For inconsistent systems, where the greatest solution collapses (one negative example
    on which the clause fires forces B <= 0). `q < 1` is the robust version: the error is
    taken at quantile q of the examples instead of the worst case."""
    low, high = 0.0, 1.0
    solution = greatest(Gamma, y)
    for _ in range(iters):
        mid = 0.5 * (low + high)
        relaxed = impl(Gamma, np.minimum(y + mid, 1.0)[:, None])
        candidate = relaxed.min(axis=0) if q >= 1.0 else np.quantile(relaxed, 1.0 - q, axis=0)
        predicted = np.max(np.minimum(candidate[None, :], Gamma), axis=1)
        residual = np.abs(predicted - y)
        error = residual.max() if q >= 1.0 else np.quantile(residual, q)
        if error <= mid + 1e-9:            # this Delta is large enough
            high = mid
            solution = candidate
        else:
            low = mid
    return solution


if __name__ == "__main__":

    # sanity check of equ at v = 1 and v = 0
    u = np.linspace(0, 1, 11)
    assert np.allclose(equ(u, 1), u), "equ(u, 1) should equal u"
    assert np.allclose(equ(u, 0), 1 - u), "equ(u, 0) should equal 1 - u"
    print("equ(u, 1) = u and equ(u, 0) = 1 - u verified.")
