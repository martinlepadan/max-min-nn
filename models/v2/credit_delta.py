"""V2-Delta: the network of the IPMU article with gradient-free training, pruning and rule
extraction.

Inverting the head `max_i min(B_i, u_i) = y` gives each unit a floor on the examples of its
cluster and a ceiling on all examples. The greatest solution meets the floors; if it breaks a
ceiling, the unit relaxes its targets by Delta when `Delta <= 1 - min y` allows it, otherwise
it drops the blocking examples. An example goes to the units whose Delta it raises least.
Details and proofs in md/RESEAU_FINAL.md.
"""
import numpy as np

from common.base import FuzzyModel
from common.fuzzy import (chebyshev, equ, greatest, impl, literal_names, literals,
                          mmp_batch)

TOL = 1e-9


def activation(A, V, b=0.0):
    """The article's neuron for one unit: `equ(mmp(A, v), b)` for each row `v` of `V`."""
    return equ(np.minimum(A[None, :], V).max(axis=1), b)


def clause_chebyshev(Vc, yc, V, y, dmax, iters=30):
    """Return `(clause, Delta)` for the smallest `Delta <= dmax` that makes the unit's system
    consistent, by bisection. The clause is None if no tested Delta works.

    Relaxing by Delta lowers the floors to `y - Delta`, so the bound on `mmp` rises to
    `1 - y + Delta` and the weights can grow. The activation decreases with Delta, which
    makes the bisection valid."""
    lo, hi, best = 0.0, dmax, None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        A = greatest(Vc, np.minimum(1.0 - yc + mid, 1.0))
        if np.maximum(activation(A, V) - y, 0.0).max() <= mid + TOL:
            hi, best = mid, A
        else:
            lo = mid
    return best, hi


def clause_reparation(Vc, yc, V, y, max_iter=64):
    """Fit the clause of one unit on its cluster `(Vc, yc)` against all examples `(V, y)`.
    Return `(clause, Delta)`.

    Start from the greatest solution of the floors. If it exceeds a target, relax by Delta
    when some `Delta <= 1 - min yc` works; otherwise remove from the cluster the blockers of
    the worst violation and try again."""
    C = np.arange(len(yc))
    for _ in range(max_iter):
        A = greatest(Vc[C], 1.0 - yc[C])
        exces = activation(A, V) - y
        if exces.max() > TOL and len(C):
            dmax = float(1.0 - yc[C].min())          # relaxing by Delta caps the unit at 1 - Delta
            if dmax > TOL:
                a, d = clause_chebyshev(Vc[C], yc[C], V, y, dmax)
                if a is not None:
                    return a, d
        if exces.max() <= TOL:
            return A, 0.0
        n = int(np.argmax(exces))
        besoin = 1.0 - y[n]
        cand = np.where(V[n] >= besoin - TOL)[0]     # literals that can lower the unit to y[n] at n
        if len(cand) == 0:
            break
        # blockers of j: cluster members that bring the upper bound of A_j below `besoin`
        bloc = impl(Vc[np.ix_(C, cand)], (1.0 - yc[C])[:, None]) < besoin - TOL
        nb = bloc.sum(axis=0)
        j = int(np.argmin(nb))
        if nb[j] == 0 or nb[j] >= len(C):
            break
        C = C[~bloc[:, j]]
        if len(C) == 0:
            break
    if len(C) == 0:
        return np.ones(V.shape[1]), 1.0
    a, d = clause_chebyshev(Vc[C], yc[C], V, y, 1.0)
    return (a if a is not None else np.ones(V.shape[1])), d


def _couche(V, y, W, epochs, K, rng, bloc=64, trace=None):
    """One AND layer of `W` units trained by Delta credit against the target `y`, on the
    vocabulary `V`. Return `(A, U)`: the weights and the activations of the layer on `V`.

    `trace` is for figures only. If a dict is given, it receives the indices of the positive
    examples (`pos`) and, for each epoch, the cost matrix (`couts`), the clusters (`grappes`)
    and the weights (`poids`, preceded by the initial ones). The computation is unchanged."""
    A = rng.random((W, V.shape[1]))
    pos = np.where(y > TOL)[0]
    P = len(pos)
    IMP = impl(V[pos], (1.0 - y[pos])[:, None])              # (P, d)
    if trace is not None:
        trace.update(pos=pos, poids=[A.copy()], couts=[], grappes=[])

    for _ in range(epochs):
        cout = np.empty((P, W))                              # excess at Delta = 0, ranks units in place of Delta
        for i in range(W):
            for s in range(0, P, bloc):
                e = min(s + bloc, P)
                cand = np.minimum(A[i][None, :], IMP[s:e])
                u = 1.0 - np.minimum(cand[:, None, :], V[None, :, :]).max(axis=2)
                cout[s:e, i] = np.maximum(u - y[None, :], 0.0).max(axis=1)
        gagnants = np.argsort(cout, axis=1)[:, :K]
        grappes = []
        for i in range(W):
            mine = pos[(gagnants == i).any(axis=1)]
            grappes.append(mine)
            if len(mine):
                A[i], _ = clause_reparation(V[mine], y[mine], V, y)
        if trace is not None:
            trace["couts"].append(cout.copy())
            trace["grappes"].append(grappes)
            trace["poids"].append(A.copy())
    return A, equ(mmp_batch(A, V), 0.0)


class V2Delta(FuzzyModel):
    """V2 network `[2n, 32, 32, 1]` with switches `b = (0, 0, 1)`: two AND layers and a
    max-min head `B`, trained by Delta credit."""

    version = "V2D"

    SIZES = (32, 32)     # width of each AND layer, fixed in advance
    EPOCHS = 5
    K = 2                # number of units that receive the floor of each positive example
    PRUNE = True         # prune after fitting
    CRITERE = "score"    # pruning criterion: "score" (md/ELAGAGE_ET_REGLES.md section 2.4) or "exact"

    def __init__(self, couches, B, names=None):
        self.couches, self.B, self.names = list(couches), B, names

    @property
    def A(self):
        """Clauses of the last AND layer, one row per rule."""
        return self.couches[-1]

    def _activations(self, X):
        L = literals(np.asarray(X, float), signed=True)
        V, U = L, None
        for A in self.couches:
            U = equ(mmp_batch(A, V), 0.0)                    # AND layer: equ(s, 0) = 1 - s
            V = np.hstack([L, U, 1.0 - U])                   # vocabulary of the next layer
        return U

    def predict_proba(self, X):
        return equ(mmp_batch(self.B[None, :], self._activations(X)), 1.0).ravel()

    @classmethod
    def fit(cls, X, y, sizes=None, epochs=None, k=None, prune=None, names=None, seed=0):
        sizes = list(cls.SIZES if sizes is None else sizes)
        prune = cls.PRUNE if prune is None else prune
        E = cls.EPOCHS if epochs is None else epochs
        K = cls.K if k is None else k

        L = literals(np.asarray(X, float), signed=True)
        y = np.asarray(y, float).ravel()
        rng = np.random.default_rng(seed)
        couches, V, U = [], L, None
        for W in sizes:
            A, U = _couche(V, y, W, E, K, rng)
            couches.append(A)
            V = np.hstack([L, U, 1.0 - U])
        m = cls(couches, chebyshev(U, y), names=literal_names(names, np.shape(X)[1], True))
        return m.prune(X, y, critere=cls.CRITERE, rapide=False) if prune else m

    def prune(self, X, y=None, eps=1e-9, critere="score", support_min=0, rapide=False):
        """Prune the network in place and return it. `(X, y)` must be training data.

        Four passes: drop the units whose `B` is zero, zero the weights (vetoes) whose removal
        is acceptable, merge identical clauses, drop the units whose removal is acceptable.
        With `support_min`, a fifth pass drops the rules that hold on fewer than `support_min`
        rows of `X`.

        `critere="exact"`, or `y=None`: a removal is acceptable if the prediction on `X` moves
        by at most `eps`. `critere="score"`: if the quality on `(X, y)` (accuracy, or R2 for a
        continuous target) does not drop. `rapide=True` first removes, without a forward
        pass, the vetoes that never attain the max of their unit; their number is stored in
        `n_gratuit`."""
        L = literals(np.asarray(X, float))
        ref = self._sortie(L)
        yv = None if y is None else np.asarray(y, float).ravel()

        # R2 for a continuous target, accuracy otherwise: thresholding a continuous target at
        # 0.5 would measure the wrong objective.
        continu = yv is not None and len(np.unique(np.round(yv, 6))) > 2

        def qualite(p):
            if continu:
                return 1.0 - np.sum((yv - p) ** 2) / max(np.sum((yv - yv.mean()) ** 2), 1e-12)
            return float(np.mean((p >= 0.5) == (yv >= 0.5)))

        def acceptable():
            """With "exact", the prediction stays within `eps` of the reference. With "score",
            the quality on `(X, y)` does not drop; needs `y`."""
            p = self._sortie(L)
            if critere == "exact" or yv is None:
                return np.abs(p - ref).max() <= eps
            return qualite(p) >= qualite(ref) - eps

        vivantes = np.where(self.B > TOL)[0]
        self.couches[-1], self.B = self.couches[-1][vivantes], self.B[vivantes]

        # 2a. vetoes that never attain the max of their unit, removed without a forward pass.
        # `u_i` depends only on `max_j min(A_ij, v_j)`: a veto that stays strictly below that
        # max on every example cannot change it, even when all such vetoes are removed at
        # once, because the max is still attained by a veto that is kept.
        # The test is "attains", not "strictly wins": two vetoes tied at the max are both
        # kept, since removing both would lower the max.
        n_gratuit = 0
        V = L
        for A in self.couches if rapide else []:
            for i in range(len(A)):
                S = np.minimum(A[i][None, :], V)
                liant = (S >= S.max(axis=1, keepdims=True) - eps).any(axis=0)
                mort = (A[i] > TOL) & ~liant
                n_gratuit += int(mort.sum())
                A[i, mort] = 0.0
            U = equ(mmp_batch(A, V), 0.0)
            V = np.hstack([L, U, 1.0 - U])
        self.n_gratuit = n_gratuit

        for A in self.couches:                              # 2b. remaining vetoes, one at a time
            for i in range(len(A)):
                for j in np.argsort(-A[i]):
                    if A[i, j] <= TOL:
                        break
                    sauve, A[i, j] = A[i, j], 0.0
                    if not acceptable():
                        A[i, j] = sauve

        vus, garde = {}, []                                 # 3. identical clauses: keep one, with the max B
        for i, ligne in enumerate(self.couches[-1]):
            cle = tuple(np.round(ligne, 9))
            if cle in vus:
                self.B[vus[cle]] = max(self.B[vus[cle]], self.B[i])
            else:
                vus[cle] = len(garde)
                garde.append(i)
        self.couches[-1], self.B = self.couches[-1][garde], self.B[garde]

        ref = self._sortie(L)                               # 4. units no longer needed, smallest B first
        garde = list(range(len(self.B)))
        for i in sorted(range(len(self.B)), key=lambda t: self.B[t]):
            essai = [t for t in garde if t != i]
            if not essai:
                break
            sauve_c, sauve_b = self.couches[-1], self.B
            self.couches[-1], self.B = sauve_c[essai], sauve_b[essai]
            if acceptable():
                garde = essai
            self.couches[-1], self.B = sauve_c, sauve_b
        self.couches[-1], self.B = self.couches[-1][garde], self.B[garde]

        if support_min and yv is not None:              # 5. rules that hold on fewer than support_min rows
            L2 = literals(np.asarray(X, float))
            couv = [int(self._eval(a, L2, 0.5).sum()) for _, a in self.lecture(0.5)]
            ordre = np.argsort(-self.B)[:len(couv)]
            garde = sorted(int(ordre[t]) for t, n in enumerate(couv) if n >= support_min)
            if garde:
                self.couches[-1], self.B = self.couches[-1][garde], self.B[garde]
        return self

    def _sortie(self, L):
        V, U = L, None
        for A in self.couches:
            U = equ(mmp_batch(A, V), 0.0)
            V = np.hstack([L, U, 1.0 - U])
        return equ(mmp_batch(self.B[None, :], U), 1.0).ravel()

    def _haut(self, k, m, a):
        """Condition `u_m >= a` of layer `k`, as an AND/OR tree over the input literals.

            u_m >= a  <=>  for all j with A_mj > 1 - a:  v_j <= 1 - a

        A conjunction. Depending on the column, `v_j <= 1 - a` is a test on an input literal
        (`("bas", j)`), on `u_p <= 1 - a` (`_bas`), or on `1 - u_p <= 1 - a`, that is
        `u_p >= a` (`_haut`). Return `("ET", [...])`."""
        if k < 0 or m >= len(self.couches[k]):
            return ("ET", [])
        base, A, W = self.couches[0].shape[1], self.couches[k][m], self.W(k)
        fils = []
        for j in np.where(A > 1.0 - a)[0]:
            if j < base:
                fils.append(("bas", int(j)))
            elif (j - base) >= W:                       # column of 1 - u_p: requires u_p >= a
                fils.append(self._haut(k - 1, (j - base) - W, a))
            else:                                       # column of u_p: requires u_p <= 1 - a
                fils.append(self._bas(k - 1, j - base, a))
        return ("ET", fils)

    def _bas(self, k, m, a):
        """Condition `u_m <= 1 - a` of layer `k`, dual of `_haut`.

            u_m <= 1 - a  <=>  there is j with A_mj >= a and v_j >= a

        A disjunction, with the comparison on `v_j` reversed. The thresholds `a` and `1 - a`
        coincide only at `a = 1/2`. Return `("OU", [...])`."""
        if k < 0 or m >= len(self.couches[k]):
            return ("OU", [])
        base, A, W = self.couches[0].shape[1], self.couches[k][m], self.W(k)
        fils = []
        for j in np.where(A >= a)[0]:
            if j < base:
                fils.append(("haut", int(j)))
            elif (j - base) >= W:                       # 1 - u_p >= a, that is u_p <= 1 - a
                fils.append(self._bas(k - 1, (j - base) - W, a))
            else:                                       # u_p >= a
                fils.append(self._haut(k - 1, j - base, a))
        return ("OU", fils)

    def lecture(self, alpha=0.5):
        """Alpha-cut: return `(B, tree)` for each rule of weight `B >= alpha`, by decreasing `B`.

        The prediction is `>= alpha` if and only if some unit with `B_i >= alpha` satisfies
        `u_i >= alpha`. That condition is an AND/OR tree over the input literals; it is exact,
        not an approximation."""
        return [(float(self.B[i]), self._haut(len(self.couches) - 1, i, alpha))
                for i in np.argsort(-self.B) if self.B[i] >= alpha]

    @staticmethod
    def _eval(noeud, L, a):
        op = noeud[0]
        if op == "bas":
            return L[:, noeud[1]] <= 1.0 - a
        if op == "haut":
            return L[:, noeud[1]] >= a
        fils = [V2Delta._eval(f, L, a) for f in noeud[1]]
        if not fils:
            return np.ones(len(L), bool) if op == "ET" else np.zeros(len(L), bool)
        out = fils[0]
        for f in fils[1:]:
            out = (out & f) if op == "ET" else (out | f)
        return out

    def evaluer_lecture(self, X, alpha=0.5):
        """Evaluate the extracted rules in crisp logic at level `alpha`: for each row of X, the
        largest `B` among the rules that hold, 0 if none holds."""
        L = literals(np.asarray(X, float))
        p = np.zeros(len(L))
        for b, arbre in self.lecture(alpha):
            p = np.maximum(p, np.where(self._eval(arbre, L, alpha), b, 0.0))
        return p

    def fidelite_lecture(self, X, alpha=0.5):
        """Fidelity of the rule extraction: fraction of rows of X on which the extracted rules
        give the model's decision at level `alpha`. Must be 1.0, since the extraction is exact."""
        lu = self.evaluer_lecture(X, alpha) >= alpha
        return float(np.mean(lu == (self.predict_proba(X) >= alpha)))

    def couverture(self, X, y, alpha=0.5):
        """Return `(B, coverage, precision, text)` for each rule, by decreasing coverage.
        Coverage is the number of rows of X on which the rule holds, precision the mean of `y`
        on those rows."""
        L = literals(np.asarray(X, float))
        y = np.asarray(y, float).ravel()
        out = []
        for b, arbre in self.lecture(alpha):
            tient = self._eval(arbre, L, alpha)
            n = int(tient.sum())
            out.append((b, n, float(y[tient].mean()) if n else 0.0, self._texte(arbre)))
        return sorted(out, key=lambda t: -t[1])

    def _nom(self, j, sens):
        n = self.names[j] if self.names and j < len(self.names) else f"x{j}"
        if sens == "bas":                               # the literal must be low: name its negation
            return n[1:] if n.startswith("¬") else f"¬{n}"
        return n

    def _texte(self, noeud):
        op = noeud[0]
        if op in ("bas", "haut"):
            return self._nom(noeud[1], op)
        fils = [self._texte(f) for f in noeud[1] if f[0] in ("bas", "haut") or f[1]]
        if not fils:
            return "(toujours vrai)" if op == "ET" else "(jamais)"
        if len(fils) == 1:
            return fils[0]
        lien = " ET " if op == "ET" else " OU "
        return lien.join(f if " " not in f else f"({f})" for f in sorted(fils))

    def W(self, k):
        """Width of the layer that feeds layer `k` (0 for the first layer)."""
        return (self.couches[k].shape[1] - self.couches[0].shape[1]) // 2

    def rules(self, top=None, alpha=0.5):
        """Return the learned rules as `(B, text)`, written on the input literals, by decreasing
        `B`; only the first `top` if given.

        `alpha` selects the alpha-cut: at that level the model is a crisp formula that keeps
        the rules with `B >= alpha` and, in each, the vetoes with `A_ij > 1 - alpha`. The cuts
        are nested: a higher `alpha` gives fewer and stricter rules."""
        out = [(b, self._texte(a)) for b, a in self.lecture(alpha)]
        return out[:top] if top else out
