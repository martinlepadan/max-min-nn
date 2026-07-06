import numpy as np
from typing import Union

Array = Union[np.ndarray, list]


def check_var(a: float) -> bool:
    """
    Checks if the variable a is within the range [0, 1].
    """
    return 0 <= a <= 1


def impl(a: Array, b: Array) -> np.ndarray:
    """
    Gödel implication: 1 if a <= b else b.
    Greatest solution of a max-min system
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.where(a <= b, 1.0, b)


def eps(a: Array, b: Array) -> np.ndarray:
    """
    Epsilon product: b if a < b else 0.
    Lowest solution of a min-max system
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.where(a < b, b, 0.0)

def equ(u: Array, v: Array) -> np.ndarray:
    """
    Biequivalence: max(min(u, v), min(1 - u, 1 - v)).
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.maximum(np.minimum(u, v), np.minimum(1 - u, 1 - v))


def mmp(A: Array, x: Array) -> np.ndarray:
    """
    Max-min product: mmp(A, x)_i = max_j min(A_ij, x_j).
    """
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
    """
    Min-implication product: mip(A, x)_i = min_j impl(A_ij, x_j).
    """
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

def is_consistent(A: Array, b: Array, tol: float = 1e-9) -> bool:
    """A max-min system A o x = b is solvable iff its greatest candidate solves it."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return bool(np.allclose(mmp(A, mip(A.T, b)), b, atol=tol))


def chebyshev_distance(A: Array, b: Array) -> float:
    """
    Delta(A, b): smallest shift of b that makes A o x = b solvable
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    term1 = np.maximum(b[:, None] - A, 0.0)                 # (i, j): coord j too weak for eq i
    P = np.maximum(b[:, None] - b[None, :], 0.0) / 2.0      # (i, k): P_ik
    Q = np.maximum(A - b[:, None], 0.0)                     # (k, j): Q_kj
    term2 = np.minimum(P[:, :, None], Q[None, :, :]).max(axis=1)   # max_k min(P_ik, Q_kj)
    delta = np.maximum(term1, term2).min(axis=1)           # min_j, per equation
    return float(delta.max())                              # max_i


def greatest_approx_solution(A: Array, b: Array):
    """
    For an inconsistent system, repair b by Delta and return the greatest
    approximate solution.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    D = chebyshev_distance(A, b)
    b_up = np.minimum(b + D, 1.0)
    eta = mip(A.T, b_up)
    c_rep = mmp(A, eta)
    return eta, c_rep, D


if __name__ == "__main__":

    # Just to check that the equ function behaves as showed in the article
    u = np.linspace(0, 1, 11)
    assert np.allclose(equ(u, 1), u), "equ(u, 1) should equal u"
    assert np.allclose(equ(u, 0), 1 - u), "equ(u, 0) should equal 1 - u"
    print("equ(u, 1) = u and equ(u, 0) = 1 - u verified.")
