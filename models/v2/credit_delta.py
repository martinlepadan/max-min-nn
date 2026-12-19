"""V2-Delta: the network of the IPMU article with gradient-free training, pruning and rule
extraction.

Inverting the head `max_i min(B_i, u_i) = y` gives each unit a floor on the examples of its
cluster and a ceiling on all examples. The greatest solution meets the floors; if it breaks a
ceiling, the unit relaxes its targets by Delta when `Delta <= 1 - min y` allows it, otherwise
it drops the blocking examples. An example goes to the units whose Delta it raises least.
Details and proofs in md/FINAL_NETWORK.md.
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


def clause_repair(Vc, yc, V, y, max_iter=64):
    """Fit the clause of one unit on its cluster `(Vc, yc)` against all examples `(V, y)`.
    Return `(clause, Delta)`.

    Start from the greatest solution of the floors. If it exceeds a target, relax by Delta
    when some `Delta <= 1 - min yc` works; otherwise remove from the cluster the blockers of
    the worst violation and try again."""
    C = np.arange(len(yc))
    for _ in range(max_iter):
        A = greatest(Vc[C], 1.0 - yc[C])
        excess = activation(A, V) - y
        if excess.max() > TOL and len(C):
            dmax = float(1.0 - yc[C].min())          # relaxing by Delta caps the unit at 1 - Delta
            if dmax > TOL:
                a, d = clause_chebyshev(Vc[C], yc[C], V, y, dmax)
                if a is not None:
                    return a, d
        if excess.max() <= TOL:
            return A, 0.0
        n = int(np.argmax(excess))
        needed = 1.0 - y[n]
        cand = np.where(V[n] >= needed - TOL)[0]     # literals that can lower the unit to y[n] at n
        if len(cand) == 0:
            break
        # blockers of j: cluster members that bring the upper bound of A_j below `needed`
        block = impl(Vc[np.ix_(C, cand)], (1.0 - yc[C])[:, None]) < needed - TOL
        nb = block.sum(axis=0)
        j = int(np.argmin(nb))
        if nb[j] == 0 or nb[j] >= len(C):
            break
        C = C[~block[:, j]]
        if len(C) == 0:
            break
    if len(C) == 0:
        return np.ones(V.shape[1]), 1.0
    a, d = clause_chebyshev(Vc[C], yc[C], V, y, 1.0)
    return (a if a is not None else np.ones(V.shape[1])), d


def _layer(V, y, W, epochs, K, rng, block=64, trace=None):
    """One AND layer of `W` units trained by Delta credit against the target `y`, on the
    vocabulary `V`. Return `(A, U)`: the weights and the activations of the layer on `V`.

    `trace` is for figures only. If a dict is given, it receives the indices of the positive
    examples (`pos`) and, for each epoch, the cost matrix (`costs`), the clusters (`clusters`)
    and the weights (`weights`, preceded by the initial ones). The computation is unchanged."""
    A = rng.random((W, V.shape[1]))
    pos = np.where(y > TOL)[0]
    P = len(pos)
    IMP = impl(V[pos], (1.0 - y[pos])[:, None])              # (P, d)
    if trace is not None:
        trace.update(pos=pos, weights=[A.copy()], costs=[], clusters=[])

    for _ in range(epochs):
        cost = np.empty((P, W))                              # excess at Delta = 0, ranks units in place of Delta
        for i in range(W):
            for s in range(0, P, block):
                e = min(s + block, P)
                cand = np.minimum(A[i][None, :], IMP[s:e])
                u = 1.0 - np.minimum(cand[:, None, :], V[None, :, :]).max(axis=2)
                cost[s:e, i] = np.maximum(u - y[None, :], 0.0).max(axis=1)
        winners = np.argsort(cost, axis=1)[:, :K]
        clusters = []
        for i in range(W):
            mine = pos[(winners == i).any(axis=1)]
            clusters.append(mine)
            if len(mine):
                A[i], _ = clause_repair(V[mine], y[mine], V, y)
        if trace is not None:
            trace["costs"].append(cost.copy())
            trace["clusters"].append(clusters)
            trace["weights"].append(A.copy())
    return A, equ(mmp_batch(A, V), 0.0)


class V2Delta(FuzzyModel):
    """V2 network `[2n, 32, 32, 1]` with switches `b = (0, 0, 1)`: two AND layers and a
    max-min head `B`, trained by Delta credit."""

    version = "V2D"

    SIZES = (32, 32)     # width of each AND layer, fixed in advance
    EPOCHS = 5
    K = 2                # number of units that receive the floor of each positive example
    PRUNE = True         # prune after fitting
    CRITERION = "score"  # pruning criterion: "score" (md/PRUNING_AND_RULES.md section 2.4),
                         # "ratchet" or "exact"; see `prune`

    def __init__(self, layers, B, names=None):
        self.layers, self.B, self.names = list(layers), B, names

    @property
    def A(self):
        """Clauses of the last AND layer, one row per rule."""
        return self.layers[-1]

    def _activations(self, X):
        L = literals(np.asarray(X, float), signed=True)
        V, U = L, None
        for A in self.layers:
            U = equ(mmp_batch(A, V), 0.0)                    # AND layer: equ(s, 0) = 1 - s
            V = np.hstack([L, U, 1.0 - U])                   # vocabulary of the next layer
        return U

    def predict_proba(self, X):
        return equ(mmp_batch(self.B[None, :], self._activations(X)), 1.0).ravel()

    @classmethod
    def fit(cls, X, y, sizes=None, epochs=None, k=None, prune=None, criterion=None, names=None,
            seed=0):
        sizes = list(cls.SIZES if sizes is None else sizes)
        prune = cls.PRUNE if prune is None else prune
        criterion = cls.CRITERION if criterion is None else criterion
        E = cls.EPOCHS if epochs is None else epochs
        K = cls.K if k is None else k

        L = literals(np.asarray(X, float), signed=True)
        y = np.asarray(y, float).ravel()
        rng = np.random.default_rng(seed)
        layers, V, U = [], L, None
        for W in sizes:
            A, U = _layer(V, y, W, E, K, rng)
            layers.append(A)
            V = np.hstack([L, U, 1.0 - U])
        m = cls(layers, chebyshev(U, y), names=literal_names(names, np.shape(X)[1], True))
        return m.prune(X, y, criterion=criterion, quick=False) if prune else m

    def prune(self, X, y=None, eps=1e-9, criterion="score", support_min=0, quick=False):
        """Prune the network in place and return it. `(X, y)` must be training data.

        Four passes: drop the units whose `B` is zero, zero the weights (vetoes) whose removal
        is acceptable, merge identical clauses, drop the units whose removal is acceptable.
        With `support_min`, a fifth pass drops the rules that hold on fewer than `support_min`
        rows of `X`.

        `criterion="exact"`, or `y=None`: a removal is acceptable if the prediction on `X` moves
        by at most `eps`. `criterion="score"`: if the quality on `(X, y)` (accuracy, or R2 for a
        continuous target) does not drop below the quality before pruning.
        `criterion="ratchet"`: if it does not drop below the best quality reached so far, so
        the quality on `(X, y)` can only go up. `quick=True` first removes, without a forward
        pass, the vetoes that never attain the max of their unit; their number is stored in
        `n_free`."""
        if criterion not in ("exact", "score", "ratchet"):
            raise ValueError(f"unknown pruning criterion: {criterion}")
        L = literals(np.asarray(X, float))
        ref = self._output(L)
        yv = None if y is None else np.asarray(y, float).ravel()

        # R2 for a continuous target, accuracy otherwise: thresholding a continuous target at
        # 0.5 would measure the wrong objective.
        continuous = yv is not None and len(np.unique(np.round(yv, 6))) > 2

        def quality(p):
            if continuous:
                return 1.0 - np.sum((yv - p) ** 2) / max(np.sum((yv - yv.mean()) ** 2), 1e-12)
            return float(np.mean((p >= 0.5) == (yv >= 0.5)))

        bar = [quality(ref)] if yv is not None else None     # best quality so far ("ratchet")

        def acceptable():
            """With "exact", the prediction stays within `eps` of the reference. With "score",
            the quality on `(X, y)` does not drop below that of the reference. With "ratchet",
            it does not drop below `bar`, which is then raised. "score" and "ratchet" need
            `y`."""
            p = self._output(L)
            if criterion == "exact" or yv is None:
                return np.abs(p - ref).max() <= eps
            q = quality(p)
            if criterion == "score":
                return q >= quality(ref) - eps
            if q < bar[0] - eps:
                return False
            bar[0] = max(bar[0], q)
            return True

        alive = np.where(self.B > TOL)[0]
        self.layers[-1], self.B = self.layers[-1][alive], self.B[alive]

        # 2a. vetoes that never attain the max of their unit, removed without a forward pass.
        # `u_i` depends only on `max_j min(A_ij, v_j)`: a veto that stays strictly below that
        # max on every example cannot change it, even when all such vetoes are removed at
        # once, because the max is still attained by a veto that is kept.
        # The test is "attains", not "strictly wins": two vetoes tied at the max are both
        # kept, since removing both would lower the max.
        n_free = 0
        V = L
        for A in self.layers if quick else []:
            for i in range(len(A)):
                S = np.minimum(A[i][None, :], V)
                binding = (S >= S.max(axis=1, keepdims=True) - eps).any(axis=0)
                dead = (A[i] > TOL) & ~binding
                n_free += int(dead.sum())
                A[i, dead] = 0.0
            U = equ(mmp_batch(A, V), 0.0)
            V = np.hstack([L, U, 1.0 - U])
        self.n_free = n_free

        for A in self.layers:                              # 2b. remaining vetoes, one at a time
            for i in range(len(A)):
                for j in np.argsort(-A[i]):
                    if A[i, j] <= TOL:
                        break
                    save, A[i, j] = A[i, j], 0.0
                    if not acceptable():
                        A[i, j] = save

        seen, kept = {}, []                                 # 3. identical clauses: keep one, with the max B
        for i, row in enumerate(self.layers[-1]):
            key = tuple(np.round(row, 9))
            if key in seen:
                self.B[seen[key]] = max(self.B[seen[key]], self.B[i])
            else:
                seen[key] = len(kept)
                kept.append(i)
        self.layers[-1], self.B = self.layers[-1][kept], self.B[kept]

        ref = self._output(L)                               # 4. units no longer needed, smallest B first
        if bar is not None:
            bar[0] = max(bar[0], quality(ref))
        kept = list(range(len(self.B)))
        for i in sorted(range(len(self.B)), key=lambda t: self.B[t]):
            trial = [t for t in kept if t != i]
            if not trial:
                break
            saved_c, saved_b = self.layers[-1], self.B
            self.layers[-1], self.B = saved_c[trial], saved_b[trial]
            if acceptable():
                kept = trial
            self.layers[-1], self.B = saved_c, saved_b
        self.layers[-1], self.B = self.layers[-1][kept], self.B[kept]

        if support_min and yv is not None:              # 5. rules that hold on fewer than support_min rows
            L2 = literals(np.asarray(X, float))
            cov = [int(self._eval(a, L2, 0.5).sum()) for _, a in self.read_rules(0.5)]
            order = np.argsort(-self.B)[:len(cov)]
            kept = sorted(int(order[t]) for t, n in enumerate(cov) if n >= support_min)
            if kept:
                self.layers[-1], self.B = self.layers[-1][kept], self.B[kept]
        return self

    def _output(self, L):
        V, U = L, None
        for A in self.layers:
            U = equ(mmp_batch(A, V), 0.0)
            V = np.hstack([L, U, 1.0 - U])
        return equ(mmp_batch(self.B[None, :], U), 1.0).ravel()

    def _upper(self, k, m, a):
        """Condition `u_m >= a` of layer `k`, as an AND/OR tree over the input literals.

            u_m >= a  <=>  for all j with A_mj > 1 - a:  v_j <= 1 - a

        A conjunction. Depending on the column, `v_j <= 1 - a` is a test on an input literal
        (`("low", j)`), on `u_p <= 1 - a` (`_lower`), or on `1 - u_p <= 1 - a`, that is
        `u_p >= a` (`_upper`). Return `("AND", [...])`."""
        if k < 0 or m >= len(self.layers[k]):
            return ("AND", [])
        base, A, W = self.layers[0].shape[1], self.layers[k][m], self.W(k)
        children = []
        for j in np.where(A > 1.0 - a)[0]:
            if j < base:
                children.append(("low", int(j)))
            elif (j - base) >= W:                       # column of 1 - u_p: requires u_p >= a
                children.append(self._upper(k - 1, (j - base) - W, a))
            else:                                       # column of u_p: requires u_p <= 1 - a
                children.append(self._lower(k - 1, j - base, a))
        return ("AND", children)

    def _lower(self, k, m, a):
        """Condition `u_m <= 1 - a` of layer `k`, dual of `_upper`.

            u_m <= 1 - a  <=>  there is j with A_mj >= a and v_j >= a

        A disjunction, with the comparison on `v_j` reversed. The thresholds `a` and `1 - a`
        coincide only at `a = 1/2`. Return `("OR", [...])`."""
        if k < 0 or m >= len(self.layers[k]):
            return ("OR", [])
        base, A, W = self.layers[0].shape[1], self.layers[k][m], self.W(k)
        children = []
        for j in np.where(A >= a)[0]:
            if j < base:
                children.append(("high", int(j)))
            elif (j - base) >= W:                       # 1 - u_p >= a, that is u_p <= 1 - a
                children.append(self._lower(k - 1, (j - base) - W, a))
            else:                                       # u_p >= a
                children.append(self._upper(k - 1, j - base, a))
        return ("OR", children)

    def read_rules(self, alpha=0.5):
        """Alpha-cut: return `(B, tree)` for each rule of weight `B >= alpha`, by decreasing `B`.

        The prediction is `>= alpha` if and only if some unit with `B_i >= alpha` satisfies
        `u_i >= alpha`. That condition is an AND/OR tree over the input literals; it is exact,
        not an approximation."""
        return [(float(self.B[i]), self._upper(len(self.layers) - 1, i, alpha))
                for i in np.argsort(-self.B) if self.B[i] >= alpha]

    @staticmethod
    def _eval(node, L, a):
        op = node[0]
        if op == "low":
            return L[:, node[1]] <= 1.0 - a
        if op == "high":
            return L[:, node[1]] >= a
        children = [V2Delta._eval(f, L, a) for f in node[1]]
        if not children:
            return np.ones(len(L), bool) if op == "AND" else np.zeros(len(L), bool)
        out = children[0]
        for f in children[1:]:
            out = (out & f) if op == "AND" else (out | f)
        return out

    def evaluate_rules(self, X, alpha=0.5):
        """Evaluate the extracted rules in crisp logic at level `alpha`: for each row of X, the
        largest `B` among the rules that hold, 0 if none holds."""
        L = literals(np.asarray(X, float))
        p = np.zeros(len(L))
        for b, tree in self.read_rules(alpha):
            p = np.maximum(p, np.where(self._eval(tree, L, alpha), b, 0.0))
        return p

    def rule_fidelity(self, X, alpha=0.5):
        """Fidelity of the rule extraction: fraction of rows of X on which the extracted rules
        give the model's decision at level `alpha`. Must be 1.0, since the extraction is exact."""
        read_out = self.evaluate_rules(X, alpha) >= alpha
        return float(np.mean(read_out == (self.predict_proba(X) >= alpha)))

    def coverage(self, X, y, alpha=0.5):
        """Return `(B, coverage, precision, text)` for each rule, by decreasing coverage.
        Coverage is the number of rows of X on which the rule holds, precision the mean of `y`
        on those rows."""
        L = literals(np.asarray(X, float))
        y = np.asarray(y, float).ravel()
        out = []
        for b, tree in self.read_rules(alpha):
            holds = self._eval(tree, L, alpha)
            n = int(holds.sum())
            out.append((b, n, float(y[holds].mean()) if n else 0.0, self._text(tree)))
        return sorted(out, key=lambda t: -t[1])

    def _name(self, j, side):
        n = self.names[j] if self.names and j < len(self.names) else f"x{j}"
        if side == "low":                               # the literal must be low: name its negation
            return n[1:] if n.startswith("¬") else f"¬{n}"
        return n

    def _text(self, node):
        op = node[0]
        if op in ("low", "high"):
            return self._name(node[1], op)
        children = [self._text(f) for f in node[1] if f[0] in ("low", "high") or f[1]]
        if not children:
            return "(always true)" if op == "AND" else "(never)"
        if len(children) == 1:
            return children[0]
        joiner = " AND " if op == "AND" else " OR "
        return joiner.join(f if " " not in f else f"({f})" for f in sorted(children))

    def W(self, k):
        """Width of the layer that feeds layer `k` (0 for the first layer)."""
        return (self.layers[k].shape[1] - self.layers[0].shape[1]) // 2

    def rules(self, top=None, alpha=0.5):
        """Return the learned rules as `(B, text)`, written on the input literals, by decreasing
        `B`; only the first `top` if given.

        `alpha` selects the alpha-cut: at that level the model is a crisp formula that keeps
        the rules with `B >= alpha` and, in each, the vetoes with `A_ij > 1 - alpha`. The cuts
        are nested: a higher `alpha` gives fewer and stricter rules."""
        out = [(b, self._text(a)) for b, a in self.read_rules(alpha)]
        return out[:top] if top else out
