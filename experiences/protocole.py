"""Cross-validation protocol shared by all benchmark blocks.

Full datasets (`brut`), per-fold feature construction (`prepare`), folds (`decoupe`), parallel
runs of (seed, fold) units (`en_parallele`, `scores_par_graine`, `par_unite`), the resumable
JSON store (`Magasin`) and table helpers (`med`, `m1`, `tableau`, `wilcoxon`).
"""
import argparse
import contextlib
import json
import os

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from common.data import fetch_uci, fuzzify_train_test, load_dataset, make_xnor_dataset
from common.metrics import balanced_acc
from experiences.jeux import bcw_split, score
from experiences.real_datasets import REAL_DATASETS, REAL_NAMES, encode_real, load_real

TOL = 1e-9

JEUX = ["xnor", "monk1", "monk2", "ttt", "bcw"]
NOMS = {"xnor": "XNOR", "monk1": "MONK-1", "monk2": "MONK-2", "ttt": "TTT", "bcw": "BCW",
        **REAL_NAMES}
JEUX_REELS = ["bcw"] + REAL_DATASETS          # datasets of block `real`
LOGIQUES = ["monk1", "monk2", "ttt"]          # datasets with a binary target and a known formula

# Reduced grids used by `--rapide`.
PROFONDEURS = (1, 2, 3, 4, 5)
PROFONDEURS_RAPIDE = (1, 2, 3)
GRAINES_RAPIDE = 2

def profondeurs(cfg):
    """Return the depths of block `profondeur`: 1 to 3 with `--rapide`, 1 to 5 otherwise."""
    return PROFONDEURS_RAPIDE if getattr(cfg, "rapide", False) else PROFONDEURS

def valeurs_axe(cfg, valeurs, defaut):
    """Return the values swept on one axis of block `reglages`.

    With `--rapide`: only the smallest value, the default and the largest."""
    if not getattr(cfg, "rapide", False):
        return list(valeurs)
    return sorted({min(valeurs), defaut, max(valeurs)})

def cfg_graines(cfg, n):
    """Return a copy of `cfg` with `seeds` set to `n`."""
    autre = argparse.Namespace(**vars(cfg))
    autre.seeds = n
    return autre

def suffixe_graines(cfg):
    """Return the key suffix of reduced-seed cells: `|g2` with `--rapide`, empty otherwise.

    It keeps the cells of a `--rapide` run apart from those of a full run in the same store."""
    return f"|g{GRAINES_RAPIDE}" if getattr(cfg, "rapide", False) else ""

# Datasets

# Cache of loaded datasets. The only mutable module state; worker processes each get a copy.
_BRUT = {}

def _concat(decoupage):
    """Join the `(Xtr, ytr, Xte, yte)` of a repository loader back into the full `(X, y)`."""
    Xtr, ytr, Xte, yte = decoupage[:4]
    return np.vstack([np.asarray(Xtr, float), np.asarray(Xte, float)]), \
        np.concatenate([np.asarray(ytr, float).ravel(), np.asarray(yte, float).ravel()])

def brut(cle):
    """Return `(X_raw, y, tache, noms)`: the full dataset, unsplit and not fuzzified. Cached.

    XNOR is generated once (seed 0, 1000 points). MONK and TicTacToe come one-hot encoded from
    `load_dataset`, BCW from `bcw_split` (incomplete rows removed). `tache` is "regression" when
    `y` has more than 10 distinct values, "classification" otherwise."""
    if cle in _BRUT:
        return _BRUT[cle]
    if cle == "xnor":
        X, y = _concat(make_xnor_dataset(n_samples=1000, seed=0))
        noms = ["x0", "x1"]
    elif cle in ("monk1", "monk2", "ttt"):
        source = {"monk1": "MONKS", "monk2": "MONKS2", "ttt": "TICTACTOE"}[cle]
        paquet = load_dataset(source, 0, return_names=True)
        X, y = _concat(paquet)
        noms = list(paquet[4])
    elif cle == "bcw":
        X, y = _concat(bcw_split(0))
        noms = list(fetch_uci(15).data.features.columns)
    elif cle in REAL_DATASETS:
        X, y, noms = load_real(cle)
    else:
        raise ValueError(f"jeu inconnu : {cle}")
    # more than 10 distinct values: continuous target, scored by R2; otherwise accuracy
    tache = "regression" if len(np.unique(np.round(y, 6))) > 10 else "classification"
    _BRUT[cle] = (X, y, tache, noms)
    return _BRUT[cle]

def prepare(cle, Xa, Xb, noms):
    """Build the model features, fitted on `Xa` (the training fold) only.

    Returns `(Fa, Fb, names)`. Only BCW has a data-dependent encoding (`fuzzify_train_test`,
    estimated on `Xa` and applied to `Xb`); the other datasets are returned unchanged."""
    if cle == "bcw":
        return fuzzify_train_test(Xa, Xb, noms)
    if cle in REAL_DATASETS:
        return encode_real(cle, Xa, Xb, noms)
    return Xa, Xb, list(noms)

def decoupe(tache, y, graine, n_plis):
    """Return the `n_plis` pairs `(train indices, test indices)`, stratified for classification."""
    faux_X = np.zeros((len(y), 1))
    if tache == "regression":
        return list(KFold(n_splits=n_plis, shuffle=True, random_state=graine).split(faux_X))
    strates = (np.asarray(y) >= 0.5).astype(int)
    return list(StratifiedKFold(n_splits=n_plis, shuffle=True,
                                random_state=graine).split(faux_X, strates))

# Parallelism

_JOBS = 1        # worker processes, set by `regle_jobs`; 1 means sequential

def regle_jobs(n):
    """Set the number of worker processes of `en_parallele` (`-1`: all cores)."""
    global _JOBS
    _JOBS = n

@contextlib.contextmanager
def sequentiel():
    """Context manager that forces sequential execution, whatever `--jobs`.

    Used by block `chrono`, so that fit times are not measured under parallel load."""
    global _JOBS
    avant, _JOBS = _JOBS, 1
    try:
        yield
    finally:
        _JOBS = avant

def _appelle(thunk):
    return thunk()

def en_parallele(taches):
    """Run independent thunks and return their results in list order.

    Same result as `[t() for t in taches]`. Uses processes, not threads, so the module-level
    cache `_BRUT` is copied rather than shared. Runs on joblib if installed; otherwise on a
    `ProcessPoolExecutor`, with a fallback to the loop if it fails."""
    taches = list(taches)
    if _JOBS == 1 or len(taches) < 2:
        return [t() for t in taches]
    try:
        from joblib import Parallel, delayed
    except ImportError:
        pass
    else:
        return list(Parallel(n_jobs=_JOBS, prefer="processes")(
            delayed(_appelle)(t) for t in taches))
    try:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=None if _JOBS < 1 else _JOBS) as ex:
            return list(ex.map(_appelle, taches))
    except Exception as exc:
        print(f"!! parallélisme indisponible ({exc}) : cellule calculée en séquentiel", flush=True)
        return [t() for t in taches]

def _un_pli(cle, X, y, tache, noms, graine, tr, te, ajuste, prep):
    """Compute one (seed, fold) unit: build the features, call `ajuste` on the context dict
    and return its `(test predictions, extra)`."""
    Fa, Fb, nm = prep(cle, X[tr], X[te], noms)
    p, extra = ajuste(dict(cle=cle, Ftr=Fa, Fte=Fb, noms=nm, Xtr=X[tr], Xte=X[te],
                           ytr=y[tr], yte=y[te], tache=tache, graine=graine,
                           idx_tr=tr, idx_te=te))
    return np.asarray(p, float).ravel(), extra

def scores_par_graine(cle, cfg, ajuste, prep=None, avec_bal=False):
    """Return one out-of-fold score per seed, with the per-fold scores for paired tests.

    `ajuste(ctx)` fits on one training fold and returns `(test predictions, extra)`; `ctx` is
    the dict built in `_un_pli`. `prep` replaces `prepare` if given. Returns a dict with
    `scores` (one per seed), `bal` (balanced accuracy per seed, when `avec_bal` and the task is
    classification), `plis` (one score per (seed, fold)) and `extras` (one per (seed, fold)).
    All `seeds x folds` units are submitted to `en_parallele` in a single batch."""
    X, y, tache, noms = brut(cle)
    prep = prep or prepare
    plis = [decoupe(tache, y, g, cfg.folds) for g in range(cfg.seeds)]
    unites = [(g, tr, te) for g in range(cfg.seeds) for tr, te in plis[g]]
    sorties = en_parallele([
        lambda g=g, tr=tr, te=te: _un_pli(cle, X, y, tache, noms, g, tr, te, ajuste, prep)
        for g, tr, te in unites])
    preds, extras = np.zeros((cfg.seeds, len(y))), []
    for (g, _, te), (p, extra) in zip(unites, sorties):
        preds[g, te] = p
        extras.append(extra)
    scores = [score(tache, y, preds[g]) for g in range(cfg.seeds)]
    bals = [float(balanced_acc(y, (preds[g] >= 0.5).astype(float)))
            for g in range(cfg.seeds)] if avec_bal and tache != "regression" else []
    par_pli = [score(tache, y[te], preds[g][te]) for g in range(cfg.seeds) for _, te in plis[g]]
    return dict(scores=[float(v) for v in scores], bal=[float(v) for v in bals],
                plis=[float(v) for v in par_pli], extras=extras)

def par_unite(cfg, cle, unite, n_plis=None):
    """Run `unite(graine, tr, te)` on every (seed, fold) of dataset `cle`, in parallel.

    For cells that do not go through `scores_par_graine`. Returns `(units, outputs)`, where
    `units` lists the `(graine, tr, te)` triples in seed-major, fold-minor order and `outputs`
    follows the same order. `n_plis` overrides `cfg.folds`."""
    _, y, tache, _ = brut(cle)
    unites = [(g, tr, te) for g in range(cfg.seeds)
              for tr, te in decoupe(tache, y, g, n_plis or cfg.folds)]
    return unites, en_parallele([lambda g=g, tr=tr, te=te: unite(g, tr, te)
                                 for g, tr, te in unites])

# Store and rendering

class Magasin:
    """Resumable JSON store. One cell per (block, row, column); the file is rewritten atomically
    after each cell. Keys are prefixed with `prefixe`."""

    def __init__(self, chemin, prefixe):
        self.chemin, self.prefixe, self.cellules = chemin, prefixe, {}
        if chemin and os.path.exists(chemin):
            try:
                with open(chemin, encoding="utf-8") as f:
                    self.cellules = json.load(f).get("cellules", {})
            except Exception as exc:
                print(f"!! store illisible ({exc}) : on repart de zéro", flush=True)

    def _cle(self, c):
        return f"{self.prefixe}|{c}"

    def a(self, c):
        return self._cle(c) in self.cellules

    def lire(self, c):
        entree = self.cellules.get(self._cle(c))
        return entree if entree and entree.get("ok") else None

    def erreur(self, c):
        entree = self.cellules.get(self._cle(c))
        return None if entree is None or entree.get("ok") else entree.get("err", "?")

    def val(self, c):
        entree = self.lire(c)
        return entree["v"] if entree else None

    def ecrire(self, c, ok, charge):
        self.cellules[self._cle(c)] = {"ok": True, "v": charge} if ok \
            else {"ok": False, "err": charge}
        self.sauve()

    def sauve(self):
        if not self.chemin:
            return
        tmp = self.chemin + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"cellules": self.cellules}, f, ensure_ascii=False, default=_json_defaut)
        os.replace(tmp, self.chemin)

def _json_defaut(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

def med(valeurs, prec=3, signe=False):
    """Format a list of scores as "median +-std", or a dash if the list is empty."""
    v = [x for x in (valeurs or []) if x is not None and np.isfinite(x)]
    if not v:
        return "—"
    f = "+" if signe else ""
    return f"{np.median(v):{f}.{prec}f} ±{np.std(v):.{prec}f}"

def m1(valeurs, prec=3, signe=False):
    """Format the median of a list of scores."""
    v = [x for x in (valeurs or []) if x is not None and np.isfinite(x)]
    f = "+" if signe else ""
    return f"{np.median(v):{f}.{prec}f}" if v else "…"

def moyenne_jeux(mag, gabarit, jeux=None):
    """Format the mean over datasets of the per-dataset medians (column `moy` of the tables).

    `gabarit` is a cell key with a `{jeu}` placeholder."""
    vals = []
    for k in (jeux or JEUX):
        v = mag.val(gabarit.format(jeu=k))
        if not v or not v.get("scores"):
            return "…"
        vals.append(float(np.median(v["scores"])))
    return f"**{np.mean(vals):.3f}**"

def tableau(entetes, lignes):
    return ["| " + " | ".join(entetes) + " |", "|" + "---|" * len(entetes)] + \
           ["| " + " | ".join(str(c) for c in l) + " |" for l in lignes]

def wilcoxon(a, b):
    """Wilcoxon signed-rank test on the paired differences `a - b`. Returns `(stat, p)`.

    Returns `(0.0, 1.0)` when all differences are zero."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if not len(d) or np.allclose(d, 0.0):
        return 0.0, 1.0
    try:
        from scipy.stats import wilcoxon as _w
        s, p = _w(d, zero_method="wilcox", alternative="two-sided")
        return float(s), float(p)
    except Exception:
        return float("nan"), float("nan")

def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"
