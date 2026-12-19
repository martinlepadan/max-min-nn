"""V2-Delta with a free switch `b` per unit instead of `b = (0, 0, 1)` fixed by position.

Used only by experiments (blocks `switch` and `litteraux` of `banc_cv.py`). The two-sided system
of a unit uses `common/inversion_equ.py`: floor `mmp(A_i, v_n) <= borne_haute(t_n, b_i)` on its
cluster, ceiling `mmp(A_i, v_n) >= borne_basse(y_n, b_i)` on every example. At `b = 0` both
bounds are `1 - t`, as in V2-Delta. `equ(s, b)` increases in `s` when `b > 1/2`, so such a
unit cannot hold a floor.
"""
import numpy as np

from common.base import FuzzyModel
from common.fuzzy import chebyshev, equ, greatest, impl, literal_names, literals, mmp_batch
from common.inversion_equ import borne_basse, borne_haute

TOL = 1e-9
# default grid searched for `b` in `appris` mode
GRILLE_B = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


def _act(A, V, b):
    """Activation of one unit on every row of `V`: `equ(mmp(A, v), b)`."""
    return equ(np.minimum(A[None, :], V).max(axis=1), b)


def _cheb_b(Vc, tc, V, y, b, dmax, iters=25):
    """Bisect for the smallest `Delta <= dmax` such that the clause of the cluster `(Vc, tc)`,
    with its targets relaxed to `tc - Delta`, exceeds no `y` by more than `Delta`.

    Returns `(clause, Delta)`; the clause is None if no `Delta <= dmax` works."""
    lo, hi, best = 0.0, dmax, None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        A = greatest(Vc, borne_haute(np.maximum(tc - mid, 0.0), b))
        if np.maximum(_act(A, V, b) - y, 0.0).max() <= mid + TOL:
            hi, best = mid, A
        else:
            lo = mid
    return best, hi


def clause_b(Vc, tc, V, y, b, max_iter=64):
    """Relax-or-repair rule for any `b`.

    Same as `credit_delta.clause_reparation` with `1 - y` replaced by `borne_haute` (floor) and
    `borne_basse` (ceiling). Returns `(clause, Delta, number of cluster examples kept)`."""
    C = np.arange(len(tc))
    for _ in range(max_iter):
        A = greatest(Vc[C], borne_haute(tc[C], b))
        exces = _act(A, V, b) - y
        if exces.max() > TOL and len(C):
            dmax = float(1.0 - tc[C].min())          # same bound on Delta as at b = 0
            if dmax > TOL:
                a, d = _cheb_b(Vc[C], tc[C], V, y, b, dmax)
                if a is not None:
                    return a, d, len(C)
        if exces.max() <= TOL:
            return A, 0.0, len(C)
        n = int(np.argmax(exces))
        besoin = float(borne_basse(np.asarray(y[n]), np.asarray(b)))
        cand = np.where(V[n] >= besoin - TOL)[0]
        if len(cand) == 0:
            break
        bloc = impl(Vc[np.ix_(C, cand)], borne_haute(tc[C], b)[:, None]) < besoin - TOL
        nb = bloc.sum(axis=0)
        j = int(np.argmin(nb))
        if nb[j] == 0 or nb[j] >= len(C):
            break
        C = C[~bloc[:, j]]
        if len(C) == 0:
            break
    if len(C) == 0:
        return np.ones(V.shape[1]), 1.0, 0
    a, d = _cheb_b(Vc[C], tc[C], V, y, b, 1.0)
    return (a if a is not None else np.ones(V.shape[1])), d, len(C)


def _couche(V, y, W, E, K, b_mode, rng, bloc=64, b_tie="ecart", grille_b=None):
    """One AND layer trained by Delta credit against the target `y` on the vocabulary `V`.

    `b_mode`: `position` (b = 0), `aleatoire` (drawn, then frozen) or `appris` (chosen in
    `grille_b` by minimising the same Delta). In `appris` mode `b_tie` breaks ties at equal
    Delta: `ecart` takes the largest activation standard deviation, any other value the
    largest cluster, then the smallest `b`. Returns `(A, bv, U)`."""
    grille_b = GRILLE_B if grille_b is None else grille_b
    N, d = V.shape
    A = rng.random((W, d))
    bv = np.zeros(W) if b_mode == "position" else rng.random(W)
    pos = np.where(y > TOL)[0]
    P = len(pos)

    for _ in range(E):
        # Delta credit: excess at Delta = 0 of the clause unit `i` would get by absorbing `n`
        cout = np.empty((P, W))
        for i in range(W):
            IMP = impl(V[pos], borne_haute(y[pos], bv[i])[:, None])       # (P, d)
            for s in range(0, P, bloc):
                e = min(s + bloc, P)
                cand = np.minimum(A[i][None, :], IMP[s:e])
                u = equ(np.minimum(cand[:, None, :], V[None, :, :]).max(axis=2), bv[i])
                cout[s:e, i] = np.maximum(u - y[None, :], 0.0).max(axis=1)
        gagnants = np.argsort(cout, axis=1)[:, :K]

        for i in range(W):
            mine = pos[(gagnants == i).any(axis=1)]
            if len(mine) == 0:
                continue
            if b_mode == "appris":       # search `b` on the grid, same Delta objective
                # default tie-break is the activation standard deviation: breaking ties by
                # cluster size favours an inert unit, which is trivially consistent
                # (Delta = 0) and keeps its whole cluster.
                meilleur = None
                for bb in grille_b:
                    a, dd, taille = clause_b(V[mine], y[mine], V, y, float(bb))
                    cle = ((round(dd, 9), -float(_act(a, V, float(bb)).std()))
                           if b_tie == "ecart" else (dd, -taille, float(bb)))
                    if meilleur is None or cle < meilleur[0]:
                        meilleur = (cle, a, float(bb))
                A[i], bv[i] = meilleur[1], meilleur[2]
            else:
                A[i], _, _ = clause_b(V[mine], y[mine], V, y, float(bv[i]))
    U = equ(mmp_batch(A, V), bv[None, :])
    return A, bv, U


class V2Profond(FuzzyModel):
    """V2-Delta with one switch per unit. `couches` is a list of `(A, b)` pairs, one per layer."""

    version = "V2P"

    WIDTH, DEPTH, EPOCHS, K, B_MODE = 32, 1, 5, 2, "position"
    SIGNED, STACK, B_TIE = True, "skip", "ecart"     # STACK: "skip" | "pure" (U only, no literals)

    def __init__(self, couches, B, names=None, signed=True, stack="skip"):
        self.couches, self.B, self.names = couches, B, names
        self.signed, self.stack = signed, stack

    def _activations(self, X):
        L = literals(np.asarray(X, float), signed=self.signed)
        V = L
        for A, bv in self.couches:
            U = equ(mmp_batch(A, V), bv[None, :])
            V = np.hstack([L, U, 1.0 - U]) if self.stack == "skip" else U
        return U

    def predict_proba(self, X):
        return equ(mmp_batch(self.B[None, :], self._activations(X)), 1.0).ravel()

    @classmethod
    def fit(cls, X, y, width=None, depth=None, epochs=None, k=None, b_mode=None, sizes=None,
            signed=None, stack=None, b_tie=None, grille_b=None, names=None, seed=0):
        E = cls.EPOCHS if epochs is None else epochs
        K = cls.K if k is None else k
        b_mode = cls.B_MODE if b_mode is None else b_mode
        signed = cls.SIGNED if signed is None else signed
        stack = cls.STACK if stack is None else stack
        b_tie = cls.B_TIE if b_tie is None else b_tie
        # `sizes`: one width per AND layer; overrides `width` and `depth`
        tailles = list(sizes) if sizes is not None else \
            [cls.WIDTH if width is None else width] * (cls.DEPTH if depth is None else depth)

        L = literals(np.asarray(X, float), signed=signed)
        y = np.asarray(y, float).ravel()
        rng = np.random.default_rng(seed)
        couches, V, U = [], L, None
        for W in tailles:
            A, bv, U = _couche(V, y, W, E, K, b_mode, rng, b_tie=b_tie, grille_b=grille_b)
            couches.append((A, bv))
            V = np.hstack([L, U, 1.0 - U]) if stack == "skip" else U
        B = chebyshev(U, y)
        return cls(couches, B, names=literal_names(names, np.shape(X)[1], signed),
                   signed=signed, stack=stack)
