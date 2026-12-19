"""Cross-validation protocol shared by all benchmark blocks.

Full datasets (`raw_dataset`), per-fold feature construction (`prepare`), folds (`make_folds`), parallel
runs of (seed, fold) units (`run_parallel`, `scores_per_seed`, `per_unit`), the resumable
JSON store (`Store`) and table helpers (`med`, `m1`, `table`, `wilcoxon`).
"""
import argparse
import contextlib
import json
import os

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from common.data import fetch_uci, fuzzify_train_test, load_dataset, make_xnor_dataset
from common.metrics import balanced_acc
from experiments.datasets import bcw_split, score
from experiments.real_datasets import REAL_DATASETS, REAL_NAMES, encode_real, load_real

TOL = 1e-9

DATASET_KEYS = ["xnor", "monk1", "monk2", "ttt", "bcw"]
DATASET_NAMES = {"xnor": "XNOR", "monk1": "MONK-1", "monk2": "MONK-2", "ttt": "TTT", "bcw": "BCW",
        **REAL_NAMES}
REAL_BLOCK_DATASETS = ["bcw"] + REAL_DATASETS          # datasets of block `real`
LOGIC_DATASETS = ["monk1", "monk2", "ttt"]          # datasets with a binary target and a known formula

# Reduced grids used by `--quick`.
DEPTHS = (1, 2, 3, 4, 5)
QUICK_DEPTHS = (1, 2, 3)
QUICK_SEEDS = 2

def depths(cfg):
    """Return the depths of block `profondeur`: 1 to 3 with `--quick`, 1 to 5 otherwise."""
    return QUICK_DEPTHS if getattr(cfg, "rapide", False) else DEPTHS

def axis_values(cfg, values, default):
    """Return the values swept on one axis of block `settings`.

    With `--quick`: only the smallest value, the default and the largest."""
    if not getattr(cfg, "rapide", False):
        return list(values)
    return sorted({min(values), default, max(values)})

def cfg_seeds(cfg, n):
    """Return a copy of `cfg` with `seeds` set to `n`."""
    other = argparse.Namespace(**vars(cfg))
    other.seeds = n
    return other

def seeds_suffix(cfg):
    """Return the key suffix of reduced-seed cells: `|g2` with `--quick`, empty otherwise.

    It keeps the cells of a `--quick` run apart from those of a full run in the same store."""
    return f"|g{QUICK_SEEDS}" if getattr(cfg, "rapide", False) else ""

# Datasets

# Cache of loaded datasets. The only mutable module state; worker processes each get a copy.
_RAW = {}

def _concat(split):
    """Join the `(Xtr, ytr, Xte, yte)` of a repository loader back into the full `(X, y)`."""
    Xtr, ytr, Xte, yte = split[:4]
    return np.vstack([np.asarray(Xtr, float), np.asarray(Xte, float)]), \
        np.concatenate([np.asarray(ytr, float).ravel(), np.asarray(yte, float).ravel()])

def raw_dataset(key):
    """Return `(X_raw, y, task, names)`: the full dataset, unsplit and not fuzzified. Cached.

    XNOR is generated once (seed 0, 1000 points). MONK and TicTacToe come one-hot encoded from
    `load_dataset`, BCW from `bcw_split` (incomplete rows removed). `task` is "regression" when
    `y` has more than 10 distinct values, "classification" otherwise."""
    if key in _RAW:
        return _RAW[key]
    if key == "xnor":
        X, y = _concat(make_xnor_dataset(n_samples=1000, seed=0))
        names = ["x0", "x1"]
    elif key in ("monk1", "monk2", "ttt"):
        source = {"monk1": "MONKS", "monk2": "MONKS2", "ttt": "TICTACTOE"}[key]
        loaded = load_dataset(source, 0, return_names=True)
        X, y = _concat(loaded)
        names = list(loaded[4])
    elif key == "bcw":
        X, y = _concat(bcw_split(0))
        names = list(fetch_uci(15).data.features.columns)
    elif key in REAL_DATASETS:
        X, y, names = load_real(key)
    else:
        raise ValueError(f"jeu inconnu : {key}")
    # more than 10 distinct values: continuous target, scored by R2; otherwise accuracy
    task = "regression" if len(np.unique(np.round(y, 6))) > 10 else "classification"
    _RAW[key] = (X, y, task, names)
    return _RAW[key]

def prepare(key, Xa, Xb, names):
    """Build the model features, fitted on `Xa` (the training fold) only.

    Returns `(Fa, Fb, names)`. Only BCW has a data-dependent encoding (`fuzzify_train_test`,
    estimated on `Xa` and applied to `Xb`); the other datasets are returned unchanged."""
    if key == "bcw":
        return fuzzify_train_test(Xa, Xb, names)
    if key in REAL_DATASETS:
        return encode_real(key, Xa, Xb, names)
    return Xa, Xb, list(names)

def make_folds(task, y, seed, n_folds):
    """Return the `n_folds` pairs `(train indices, test indices)`, stratified for classification."""
    fake_X = np.zeros((len(y), 1))
    if task == "regression":
        return list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(fake_X))
    strata = (np.asarray(y) >= 0.5).astype(int)
    return list(StratifiedKFold(n_splits=n_folds, shuffle=True,
                                random_state=seed).split(fake_X, strata))

# Parallelism

_JOBS = 1        # worker processes, set by `set_jobs`; 1 means sequential

def set_jobs(n):
    """Set the number of worker processes of `run_parallel` (`-1`: all cores)."""
    global _JOBS
    _JOBS = n

@contextlib.contextmanager
def sequential():
    """Context manager that forces sequential execution, whatever `--jobs`.

    Used by block `timing`, so that fit times are not measured under parallel load."""
    global _JOBS
    before, _JOBS = _JOBS, 1
    try:
        yield
    finally:
        _JOBS = before

def _call(thunk):
    return thunk()

def run_parallel(tasks):
    """Run independent thunks and return their results in list order.

    Same result as `[t() for t in tasks]`. Uses processes, not threads, so the module-level
    cache `_RAW` is copied rather than shared. Runs on joblib if installed; otherwise on a
    `ProcessPoolExecutor`, with a fallback to the loop if it fails."""
    tasks = list(tasks)
    if _JOBS == 1 or len(tasks) < 2:
        return [t() for t in tasks]
    try:
        from joblib import Parallel, delayed
    except ImportError:
        pass
    else:
        return list(Parallel(n_jobs=_JOBS, prefer="processes")(
            delayed(_call)(t) for t in tasks))
    try:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=None if _JOBS < 1 else _JOBS) as ex:
            return list(ex.map(_call, tasks))
    except Exception as exc:
        print(f"!! parallélisme indisponible ({exc}) : cellule calculée en séquentiel", flush=True)
        return [t() for t in tasks]

def _one_fold(key, X, y, task, names, seed, tr, te, fit_fn, prep):
    """Compute one (seed, fold) unit: build the features, call `fit_fn` on the context dict
    and return its `(test predictions, extra)`."""
    Fa, Fb, nm = prep(key, X[tr], X[te], names)
    p, extra = fit_fn(dict(key=key, Ftr=Fa, Fte=Fb, names=nm, Xtr=X[tr], Xte=X[te],
                           ytr=y[tr], yte=y[te], task=task, seed=seed,
                           idx_tr=tr, idx_te=te))
    return np.asarray(p, float).ravel(), extra

def scores_per_seed(key, cfg, fit_fn, prep=None, with_balanced=False):
    """Return one out-of-fold score per seed, with the per-fold scores for paired tests.

    `fit_fn(ctx)` fits on one training fold and returns `(test predictions, extra)`; `ctx` is
    the dict built in `_one_fold`. `prep` replaces `prepare` if given. Returns a dict with
    `scores` (one per seed), `bal` (balanced accuracy per seed, when `with_balanced` and the task is
    classification), `folds` (one score per (seed, fold)) and `extras` (one per (seed, fold)).
    All `seeds x folds` units are submitted to `run_parallel` in a single batch."""
    X, y, task, names = raw_dataset(key)
    prep = prep or prepare
    folds = [make_folds(task, y, g, cfg.folds) for g in range(cfg.seeds)]
    units = [(g, tr, te) for g in range(cfg.seeds) for tr, te in folds[g]]
    outputs = run_parallel([
        lambda g=g, tr=tr, te=te: _one_fold(key, X, y, task, names, g, tr, te, fit_fn, prep)
        for g, tr, te in units])
    preds, extras = np.zeros((cfg.seeds, len(y))), []
    for (g, _, te), (p, extra) in zip(units, outputs):
        preds[g, te] = p
        extras.append(extra)
    scores = [score(task, y, preds[g]) for g in range(cfg.seeds)]
    bals = [float(balanced_acc(y, (preds[g] >= 0.5).astype(float)))
            for g in range(cfg.seeds)] if with_balanced and task != "regression" else []
    per_fold = [score(task, y[te], preds[g][te]) for g in range(cfg.seeds) for _, te in folds[g]]
    return dict(scores=[float(v) for v in scores], bal=[float(v) for v in bals],
                folds=[float(v) for v in per_fold], extras=extras)

def per_unit(cfg, key, unit, n_folds=None):
    """Run `unit(seed, tr, te)` on every (seed, fold) of dataset `key`, in parallel.

    For cells that do not go through `scores_per_seed`. Returns `(units, outputs)`, where
    `units` lists the `(seed, tr, te)` triples in seed-major, fold-minor order and `outputs`
    follows the same order. `n_folds` overrides `cfg.folds`."""
    _, y, task, _ = raw_dataset(key)
    units = [(g, tr, te) for g in range(cfg.seeds)
              for tr, te in make_folds(task, y, g, n_folds or cfg.folds)]
    return units, run_parallel([lambda g=g, tr=tr, te=te: unit(g, tr, te)
                                 for g, tr, te in units])

# Store and rendering

class Store:
    """Resumable JSON store. One cell per (block, row, column); the file is rewritten atomically
    after each cell. Keys are prefixed with `prefix`."""

    def __init__(self, path, prefix):
        self.path, self.prefix, self.cells = path, prefix, {}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self.cells = json.load(f).get("cells", {})
            except Exception as exc:
                print(f"!! store illisible ({exc}) : on repart de zéro", flush=True)

    def _key(self, c):
        return f"{self.prefix}|{c}"

    def has(self, c):
        return self._key(c) in self.cells

    def read(self, c):
        entry = self.cells.get(self._key(c))
        return entry if entry and entry.get("ok") else None

    def error(self, c):
        entry = self.cells.get(self._key(c))
        return None if entry is None or entry.get("ok") else entry.get("err", "?")

    def val(self, c):
        entry = self.read(c)
        return entry["v"] if entry else None

    def write(self, c, ok, payload):
        self.cells[self._key(c)] = {"ok": True, "v": payload} if ok \
            else {"ok": False, "err": payload}
        self.save()

    def save(self):
        if not self.path:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"cells": self.cells}, f, ensure_ascii=False, default=_json_default)
        os.replace(tmp, self.path)

def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

def med(values, prec=3, show_sign=False):
    """Format a list of scores as "median +-std", or a dash if the list is empty."""
    v = [x for x in (values or []) if x is not None and np.isfinite(x)]
    if not v:
        return "—"
    f = "+" if show_sign else ""
    return f"{np.median(v):{f}.{prec}f} ±{np.std(v):.{prec}f}"

def m1(values, prec=3, show_sign=False):
    """Format the median of a list of scores."""
    v = [x for x in (values or []) if x is not None and np.isfinite(x)]
    f = "+" if show_sign else ""
    return f"{np.median(v):{f}.{prec}f}" if v else "…"

def dataset_mean(store, template, datasets=None):
    """Format the mean over datasets of the per-dataset medians (column `mid_b` of the tables).

    `template` is a cell key with a `{dataset}` placeholder."""
    vals = []
    for k in (datasets or DATASET_KEYS):
        v = store.val(template.format(dataset=k))
        if not v or not v.get("scores"):
            return "…"
        vals.append(float(np.median(v["scores"])))
    return f"**{np.mean(vals):.3f}**"

def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + \
           ["| " + " | ".join(str(c) for c in l) + " |" for l in rows]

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
