import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "uci_cache"


@lru_cache(maxsize=None)
def fetch_uci(uci_id):
    """`fetch_ucirepo` with a disk cache in `data/uci_cache/`.

    The benchmark runs offline once each dataset has been downloaded. The pickle files read
    here are only those this function wrote. Delete the cache directory to download again."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _CACHE_DIR / f"uci_{uci_id}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    from ucimlrepo import fetch_ucirepo
    data = fetch_ucirepo(id=uci_id)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data


def _split(X, Y, frac_train=0.5):
    """Return (Xtrain, Ytrain, Xtest, Ytest): the first `frac_train` of the rows, then the
    rest. Does not shuffle."""
    n_train = int(len(X) * frac_train)
    return X[:n_train], Y[:n_train], X[n_train:], Y[n_train:]


def train_val_split(X, Y, frac_val=0.2):
    """Hold out the first `frac_val` of the rows; return (Xtrain, Ytrain, Xval, Yval)."""
    n_val = int(len(X) * frac_val)
    return X[n_val:], Y[n_val:], X[:n_val], Y[:n_val]


def make_xnor_dataset(n_samples=1000, noise=0.01, seed=0):
    """Fuzzy XNOR dataset: `y = equ(x1, x2)` for x uniform in the unit square, plus Gaussian
    noise, clipped to [0, 1]. Return a 50/50 split (Xtrain, ytrain, Xtest, ytest).

    The function is not monotone, so neither V1 nor a single V2 neuron can represent it; a
    small network of switch neurons represents it exactly.
    """
    rng = np.random.default_rng(seed)
    X = rng.random((n_samples, 2))
    Y = np.maximum(np.minimum(X[:, 0], X[:, 1]), np.minimum(1 - X[:, 0], 1 - X[:, 1]))
    Y = np.clip(Y + rng.normal(0.0, noise, size=Y.shape), 0.0, 1.0)
    return _split(X, Y)


def load_dataset(name="MONKS", seed=0, return_names=False):
    """Load a UCI dataset (cached), one-hot encode it, shuffle it with `seed` and return a
    50/50 split `(Xtrain, ytrain, Xtest, ytest)`, plus the column names if `return_names`.

    `name` is "MONKS", "MONKS2" or "TICTACTOE"."""
    if name == "MONKS":
        monk = fetch_uci(70)
        Xdf = pd.get_dummies(monk.data.features.astype(str))
        y = monk.data.targets.to_numpy().astype(float).ravel()
    elif name == "MONKS2":
        monk = fetch_uci(70)
        F = monk.data.features.astype(int).to_numpy()
        Xdf = pd.get_dummies(monk.data.features.astype(str))
        y = ((F == 1).sum(axis=1) == 2).astype(float)   # "exactly two attributes equal 1" (MONK-2)
    elif name == "TICTACTOE":
        ttt = fetch_uci(101)
        Xdf = pd.get_dummies(ttt.data.features.astype(str))
        y = (ttt.data.targets.to_numpy().astype(str).ravel() == "positive").astype(float)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    X = Xdf.to_numpy().astype(float)
    names = list(Xdf.columns)
    perm = np.random.default_rng(seed).permutation(len(X))
    Xtr, Ytr, Xte, Yte = _split(X[perm], y[perm])
    if return_names:
        return Xtr, Ytr, Xte, Yte, names
    return Xtr, Ytr, Xte, Yte


LABELS = ["low", "medium", "high"]


def fuzzify_train_test(Xtr, Xte, feature_names):
    """Fuzzify each feature into three membership degrees (low, medium, high), without test
    leakage. Return (F_train, F_test, column names).

    The parameters (percentiles 20/50/80, min, max) come from the training set only; test
    values are clipped to the training [min, max]. Medium is the triangle (p20, p50, p80);
    low and high are saturated shoulders (Ruspini partition: low + medium = 1 on [p20, p50],
    medium + high = 1 on [p50, p80])."""
    def one(X, lo, hi, p20, p50, p80):
        x = np.clip(X, lo, hi)
        left = max(p50 - p20, 1e-12)
        right = max(p80 - p50, 1e-12)
        low = np.clip((p50 - x) / left, 0.0, 1.0)
        medium = np.maximum(0.0, np.minimum((x - p20) / left, (p80 - x) / right))
        high = np.clip((x - p50) / right, 0.0, 1.0)
        return low, medium, high

    cols_tr, cols_te, names = [], [], []
    for j, fname in enumerate(feature_names):
        lo, hi = Xtr[:, j].min(), Xtr[:, j].max()
        p20, p50, p80 = np.percentile(Xtr[:, j], [20, 50, 80])
        for split, cols in ((Xtr[:, j], cols_tr), (Xte[:, j], cols_te)):
            cols.extend(one(split, lo, hi, p20, p50, p80))
        names.extend(f"{fname}={lab}" for lab in LABELS)
    return np.stack(cols_tr, axis=1), np.stack(cols_te, axis=1), names
