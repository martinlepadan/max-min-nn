"""Comparison trainings for the ablation blocks of `banc_cv.py`; not part of the delivered model.

Each keeps the `[2n, 32, 32, 1]` architecture and changes one component:

    fit_demandes, fit_exceptions                 other targets for the hidden layers
    fit_aleatoire, fit_credit, fit_perceptron    other credit or learning rules
    fit_switch                                   other regimes of the switch `b`
    degres, brutes_normalisees                   other encodings of BCW
    part_non_isolables, exemples_a_retirer       consistency diagnostics

Rebuilt from their description: scores may differ from the appendix tables of the report.
"""
import numpy as np

from common.fuzzy import chebyshev, equ, greatest, impl, literal_names, literals, mmp_batch
from common.inversion_equ import borne_haute
from experiences.interrupteur import V2Profond, clause_b
from models.v2.credit_delta import V2Delta, _couche, clause_reparation

TOL = 1e-9

def _grappes(V, y, A, K, bloc=64):
    """Return the `(N, W)` mask of which units answer for which example.

    Same cost matrix as `credit_delta._couche`. `masque[n, i]` is true if unit `i` is one of the
    `K` cheapest units for positive `n`."""
    pos = np.where(y > TOL)[0]
    masque = np.zeros((len(y), len(A)), bool)
    if not len(pos):
        return masque
    IMP = impl(V[pos], (1.0 - y[pos])[:, None])
    cout = np.empty((len(pos), len(A)))
    for i in range(len(A)):
        for s in range(0, len(pos), bloc):
            e = min(s + bloc, len(pos))
            cand = np.minimum(A[i][None, :], IMP[s:e])
            u = 1.0 - np.minimum(cand[:, None, :], V[None, :, :]).max(axis=2)
            cout[s:e, i] = np.maximum(u - y[None, :], 0.0).max(axis=1)
    gagnants = np.argsort(cout, axis=1)[:, :K]
    for t, n in enumerate(pos):
        masque[n, gagnants[t]] = True
    return masque

def _couche_cibles(V, T):
    """One AND layer where each unit has its own target, a column of `T`.

    Each unit is solved by `clause_reparation` on the examples where its target is positive.
    A unit with no positive target keeps `A = 1` (`u = 1 - max_j v_j`). Returns `(A, U)`."""
    W = T.shape[1]
    A = np.ones((W, V.shape[1]))
    for m in range(W):
        t = T[:, m]
        mine = np.where(t > TOL)[0]
        if len(mine):
            A[m], _ = clause_reparation(V[mine], t[mine], V, t)
    return A, equ(mmp_batch(A, V), 0.0)

def _demandes(A2, masque, y, base, W1):
    """Return the `(N, W1)` floors that layer 2 requests from layer 1.

    Unit `i` of layer 2 requests `u_m >= y_n` when its weight on the column `1 - u_m` exceeds
    `1 - y_n` and `n` is in its cluster (`masque[n, i]`). `base` is the number of input
    literals; the requests of all units are merged by max."""
    T = np.zeros((len(y), W1))
    seuil = 1.0 - y
    for m in range(W1):
        col = base + W1 + m
        for i in range(len(A2)):
            mord = (A2[i, col] > seuil + TOL) & masque[:, i]
            T[:, m] = np.maximum(T[:, m], np.where(mord, y, 0.0))
    return T

def fit_demandes(X, y, sizes=(32, 32), epochs=5, K=2, tours=3, seed=0, names=None):
    """Train with layer 1 targeting the requests of layer 2 (`sizes` must hold two widths).

    Layer 1 is first fitted against `y`. Then, `tours` times, layer 2 is fitted against `y` and
    layer 1 against the requests of layer 2. Layer 2 is fitted once more against the final
    layer 1. Returns an unpruned `V2Delta`."""
    L = literals(np.asarray(X, float), signed=True)
    y = np.asarray(y, float).ravel()
    rng = np.random.default_rng(seed)
    base, (W1, W2) = L.shape[1], sizes
    A1, U1 = _couche(L, y, W1, epochs, K, rng)                 # initial fit against y
    A2 = U2 = None
    for _ in range(tours):
        V = np.hstack([L, U1, 1.0 - U1])
        A2, U2 = _couche(V, y, W2, epochs, K, rng)             # layer 2 against y
        T = _demandes(A2, _grappes(V, y, A2, K), y, base, W1)
        A1, U1 = _couche_cibles(L, T)                          # layer 1 against the requests
    V = np.hstack([L, U1, 1.0 - U1])
    A2, U2 = _couche(V, y, W2, epochs, K, rng)
    return V2Delta([A1, A2], chebyshev(U2, y),
                   names=literal_names(names, np.shape(X)[1], True))

def fit_exceptions(X, y, sizes=(32, 32), epochs=5, K=2, seed=0, names=None):
    """Train with the hidden layer targeting the error of a flat rule.

    Steps: (1) fit a flat rule, one AND layer and a head, against `y`; (2) take its false
    positives `max(yhat - y, 0)`; (3) fit the hidden layer against that error, not against `y`;
    (4) fit the last layer against `y` on `[L, U, 1 - U]`. Returns an unpruned `V2Delta`."""
    L = literals(np.asarray(X, float), signed=True)
    y = np.asarray(y, float).ravel()
    rng = np.random.default_rng(seed)
    A0, U0 = _couche(L, y, sizes[0], epochs, K, rng)                        # step 1
    yhat = equ(mmp_batch(chebyshev(U0, y)[None, :], U0), 1.0).ravel()
    err = np.clip(yhat - y, 0.0, 1.0)                                       # step 2
    if err.max() <= TOL:                    # flat rule already exact: no error to learn
        A1 = np.ones((sizes[0], L.shape[1]))
        U1 = equ(mmp_batch(A1, L), 0.0)
    else:
        A1, U1 = _couche(L, err, sizes[0], epochs, K, rng)                   # step 3
    V = np.hstack([L, U1, 1.0 - U1])
    A2, U2 = _couche(V, y, sizes[1], epochs, K, rng)                         # step 4
    return V2Delta([A1, A2], chebyshev(U2, y),
                   names=literal_names(names, np.shape(X)[1], True))

def fit_aleatoire(X, y, sizes=(32, 32), seed=0, names=None):
    """Control: the AND layers keep their random weights; only the head is solved (Chebyshev)."""
    L = literals(np.asarray(X, float), signed=True)
    y = np.asarray(y, float).ravel()
    rng = np.random.default_rng(seed)
    couches, V, U = [], L, None
    for W in sizes:
        A = rng.random((W, V.shape[1]))
        U = equ(mmp_batch(A, V), 0.0)
        couches.append(A)
        V = np.hstack([L, U, 1.0 - U])
    return V2Delta(couches, chebyshev(U, y),
                   names=literal_names(names, np.shape(X)[1], True))

def _couche_credit(V, y, W, epochs, K, rng, mode):
    """One AND layer that differs from `credit_delta._couche` only by its credit rule.

    `hasard`     each positive goes to `K` units drawn at random, redrawn every epoch;
    `geometrie`  (or any other value) each unit gets an anchor drawn among the positives, and
                 each positive goes to the `K` units whose anchor is nearest in Chebyshev
                 distance."""
    A = rng.random((W, V.shape[1]))
    pos = np.where(y > TOL)[0]
    if not len(pos):
        return A, equ(mmp_batch(A, V), 0.0)
    ancres = rng.choice(pos, size=W, replace=len(pos) < W)
    for _ in range(epochs):
        if mode == "hasard":
            gagnants = np.stack([rng.permutation(W)[:K] for _ in pos])
        else:
            dist = np.abs(V[pos][:, None, :] - V[ancres][None, :, :]).max(axis=2)
            gagnants = np.argsort(dist, axis=1)[:, :K]
        for i in range(W):
            mine = pos[(gagnants == i).any(axis=1)]
            if len(mine):
                A[i], _ = clause_reparation(V[mine], y[mine], V, y)
    return A, equ(mmp_batch(A, V), 0.0)

def fit_credit(X, y, mode, sizes=(32, 32), epochs=5, K=2, seed=0, names=None):
    """Train the same network with another credit rule: `mode` is `hasard` or `geometrie`."""
    L = literals(np.asarray(X, float), signed=True)
    y = np.asarray(y, float).ravel()
    rng = np.random.default_rng(seed)
    couches, V, U = [], L, None
    for W in sizes:
        A, U = _couche_credit(V, y, W, epochs, K, rng, mode)
        couches.append(A)
        V = np.hstack([L, U, 1.0 - U])
    return V2Delta(couches, chebyshev(U, y),
                   names=literal_names(names, np.shape(X)[1], True))

def _couche_perceptron(V, y, W, epochs, rng):
    """One AND layer trained online, one example at a time, with no learning rate.

    Two corrections per example:
      open   if no unit reaches `y_n`, the unit with the highest activation gets the meet
             `A_i = min(A_i, impl(v_n, 1 - y_n))`, which raises it to `u_i >= y_n`;
      close  every unit with `u_i > y_n` gets its weight on the highest literal of `v_n` raised
             to at least `1 - y_n`, which gives `u_i <= y_n` when that literal is `>= 1 - y_n`.
    """
    A = rng.random((W, V.shape[1]))
    for _ in range(epochs):
        for n in range(len(y)):
            v = V[n]
            u = 1.0 - np.minimum(A, v[None, :]).max(axis=1)
            if y[n] > TOL and u.max() < y[n] - TOL:                          # open
                i = int(np.argmax(u))
                A[i] = np.minimum(A[i], impl(v, 1.0 - y[n]))
                u[i] = 1.0 - np.minimum(A[i], v).max()
            trop = np.where(u > y[n] + TOL)[0]                               # close
            if len(trop):
                j = int(np.argmax(v))
                A[trop, j] = np.maximum(A[trop, j], 1.0 - y[n])
    return A, equ(mmp_batch(A, V), 0.0)

def fit_perceptron(X, y, sizes=(32, 32), epochs=5, seed=0, names=None):
    """Train a max-min perceptron: online open/close corrections, no learning rate."""
    L = literals(np.asarray(X, float), signed=True)
    y = np.asarray(y, float).ravel()
    rng = np.random.default_rng(seed)
    couches, V, U = [], L, None
    for W in sizes:
        A, U = _couche_perceptron(V, y, W, epochs, rng)
        couches.append(A)
        V = np.hstack([L, U, 1.0 - U])
    return V2Delta(couches, chebyshev(U, y),
                   names=literal_names(names, np.shape(X)[1], True))

# Switch regimes

def _b_initial(regime, W, rng):
    if regime == "position":
        return np.zeros(W)
    if regime == "binaire":
        return rng.integers(0, 2, size=W).astype(float)
    if regime == "uniforme":
        return rng.random(W)
    if regime == "demi":
        return np.full(W, 0.5)
    if regime == "article":
        return rng.integers(0, 2, size=W).astype(float)
    raise ValueError(regime)

def _regle_article(bv, i, V, y, mine, lam_b=0.05):
    """Update `bv[i]` with the rule of the paper (`common/network_v2.py`, `_step1_weights`) on the
    examples `mine` of unit `i`.

    The target is 1 or 0 when exactly one of the families `T(2)`/`T(4)` is feasible; when both
    are, it is the nearest of 0 and 1, which leaves a binary `b` unchanged. With signed literals
    `xmax >= 1/2`, so both are feasible on almost every example."""
    for n in mine:
        t = float(y[n])
        xmax = float(V[n].max())
        t2, t4 = t <= xmax, (1.0 - t) <= xmax
        if not t2 and not t4:
            cible = 1.0 - t
        elif t2 and t4:
            cible = 1.0 if bv[i] >= 0.5 else 0.0
        else:
            cible = 1.0 if t2 else 0.0
        bv[i] = (1.0 - lam_b) * bv[i] + lam_b * cible
    return bv

def _couche_b(V, y, W, epochs, K, bv, rng, article=False, bloc=64):
    """The layer of `experiences/interrupteur.py` with `b` given as `bv`: frozen, or updated by
    `_regle_article` when `article` is true. Returns `(A, bv, U)`."""
    A = rng.random((W, V.shape[1]))
    pos = np.where(y > TOL)[0]
    if not len(pos):
        return A, bv, equ(mmp_batch(A, V), bv[None, :])
    for _ in range(epochs):
        cout = np.empty((len(pos), W))
        for i in range(W):
            IMP = impl(V[pos], borne_haute(y[pos], bv[i])[:, None])
            for s in range(0, len(pos), bloc):
                e = min(s + bloc, len(pos))
                cand = np.minimum(A[i][None, :], IMP[s:e])
                u = equ(np.minimum(cand[:, None, :], V[None, :, :]).max(axis=2), bv[i])
                cout[s:e, i] = np.maximum(u - y[None, :], 0.0).max(axis=1)
        gagnants = np.argsort(cout, axis=1)[:, :K]
        for i in range(W):
            mine = pos[(gagnants == i).any(axis=1)]
            if not len(mine):
                continue
            if article:
                bv = _regle_article(bv, i, V, y, mine)
            A[i], _, _ = clause_b(V[mine], y[mine], V, y, float(bv[i]))
    return A, bv, equ(mmp_batch(A, V), bv[None, :])

def fit_switch(X, y, regime, sizes=(32, 32), epochs=5, K=2, seed=0, names=None):
    """Train the `[2n, 32, 32, 1]` network under a switch regime.

    `position`, `binaire`, `uniforme`, `demi`: `b` is set by `_b_initial` and frozen. `article`:
    binary start, then updated by the rule of the paper. `appris01`, `appris6`:
    `V2Profond.fit(b_mode="appris")` picks `b` on a grid of 2 or 6 levels by minimising the same
    Delta. Returns `(model, b of all AND units)`; the model is a `V2Profond`."""
    if regime.startswith("appris"):
        if regime == "appris01":
            grille = np.array([0.0, 1.0])
        else:
            grille = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        m = V2Profond.fit(X, y, sizes=list(sizes), b_mode="appris", grille_b=grille,
                          names=names, seed=seed)
        return m, np.concatenate([bv for _, bv in m.couches])
    L = literals(np.asarray(X, float), signed=True)
    y = np.asarray(y, float).ravel()
    rng = np.random.default_rng(seed)
    couches, V, U, tous = [], L, None, []
    for W in sizes:
        bv = _b_initial(regime, W, rng)
        A, bv, U = _couche_b(V, y, W, epochs, K, bv, rng, article=(regime == "article"))
        couches.append((A, bv))
        tous.append(bv)
        V = np.hstack([L, U, 1.0 - U])
    m = V2Profond(couches, chebyshev(U, y),
                  names=literal_names(names, np.shape(X)[1], True), signed=True, stack="skip")
    return m, np.concatenate(tous)

# BCW encodings and consistency diagnostics

def degres(Xtr, Xte, noms, n_sets, pcts=None):
    """Encode each feature as `n_sets` membership degrees (Ruspini partition, saturated shoulders).

    Generalises `common.data.fuzzify_train_test`. Centres are the percentiles `pcts` of the
    training set (default `linspace(0, 100, n_sets)`); test values are clipped to the training
    `[min, max]` and go through the same functions. With `n_sets = 3` and `pcts = (20, 50, 80)`
    the output is bit-identical to `fuzzify_train_test`. Returns `(train, test, column names)`."""
    pcts = np.linspace(0.0, 100.0, n_sets) if pcts is None else np.asarray(pcts, float)
    cols_tr, cols_te, sorties = [], [], []
    for j, nom in enumerate(noms):
        lo, hi = Xtr[:, j].min(), Xtr[:, j].max()
        c = np.maximum.accumulate(np.percentile(Xtr[:, j], pcts))
        for source, cols in ((Xtr[:, j], cols_tr), (Xte[:, j], cols_te)):
            x = np.clip(source, lo, hi)
            for k in range(n_sets):
                # rising ramp from the previous centre, falling ramp to the next one; both ends
                # are saturated shoulders. The ramps are written `(x - c) / gap`, not
                # `(x - c) / gap + 1`: when two percentiles are equal (frequent on BCW) the gap
                # is clamped to 1e-12 and the two forms no longer agree.
                monte = np.ones_like(x) if k == 0 else \
                    np.clip((x - c[k - 1]) / max(c[k] - c[k - 1], 1e-12), 0.0, 1.0)
                descend = np.ones_like(x) if k == n_sets - 1 else \
                    np.clip((c[k + 1] - x) / max(c[k + 1] - c[k], 1e-12), 0.0, 1.0)
                cols.append(np.minimum(monte, descend))
        sorties.extend(f"{nom}=d{k}" for k in range(n_sets))
    return np.stack(cols_tr, axis=1), np.stack(cols_te, axis=1), sorties

def brutes_normalisees(Xtr, Xte, noms):
    """Scale the raw features to [0, 1] with the training min/max, without fuzzification.

    Returns `(train, test, names)`; test values are clipped to [0, 1]."""
    lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
    d = np.maximum(hi - lo, 1e-12)
    return np.clip((Xtr - lo) / d, 0.0, 1.0), np.clip((Xte - lo) / d, 0.0, 1.0), list(noms)

def part_non_isolables(F, y):
    """Return the share of positives that no exact clause isolates.

    The greatest clause that keeps a unit fully on at positive `n` vetoes every literal equal to
    0 at `n`. It turns the unit off at a negative `m` iff some literal is 0 at `n` and 1 at `m`.
    Positive `n` is isolable iff this holds for every negative; every other clause is included
    in that one. Positives are `y > 0.5`."""
    L = literals(np.asarray(F, float), signed=True)
    y = np.asarray(y, float).ravel()
    pos, neg = y > 0.5, y <= 0.5
    if not pos.any() or not neg.any():
        return 0.0
    zeros = (L[pos] <= TOL).astype(np.float32)
    uns = (L[neg] >= 1.0 - TOL).astype(np.float32)
    isolable = ((zeros @ uns.T) > 0).all(axis=1)
    return float(1.0 - isolable.mean())

def exemples_a_retirer(U, y, plafond=0.25):
    """Measure how many examples must be removed for the head system `mmp(B, U) = y` to become
    consistent.

    Repeatedly removes the example whose equation is most violated by the greatest solution, up
    to a share `plafond` of the examples. Returns `(share removed, consistency reached)`."""
    vivants = np.ones(len(y), bool)
    limite = int(plafond * len(y))
    for retires in range(limite + 1):
        Bs = greatest(U[vivants], y[vivants])
        res = np.abs(mmp_batch(Bs[None, :], U[vivants]).ravel() - y[vivants])
        if res.max() <= 1e-9:
            return retires / len(y), True
        idx = np.where(vivants)[0]
        vivants[idx[int(np.argmax(res))]] = False
    return limite / len(y), False
