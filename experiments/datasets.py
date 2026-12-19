"""The five benchmark datasets, in the 50/50 split of the repository.

Each loader takes a seed and returns `(Xtrain, ytrain, Xtest, ytest)`. The seed permutes the rows
before the split; for XNOR, the only simulated dataset, it also draws the points.
The cross-validation benchmark (`experiments/cv_benchmark.py`) reuses these loaders and joins the two
halves back into the full dataset.
"""
import numpy as np

from common.data import _split, fetch_uci, fuzzify_train_test, load_dataset, make_xnor_dataset


def ds_xnor(seed):
    """Fuzzy XNOR: noisy `y = equ(x1, x2)`, 1000 points in [0,1]^2. The only regression dataset."""
    return make_xnor_dataset(seed=seed)


def ds_monk1(seed):
    """MONK-1: target (a1=a2) OR (a5=1), 17 one-hot columns."""
    return load_dataset("MONKS", seed)


def ds_monk2(seed):
    """MONK-2: target "exactly two of the six attributes take their first value"."""
    return load_dataset("MONKS2", seed)


def ds_ttt(seed):
    """TicTacToe: target "x wins", a DNF of the 8 winning lines (3 literals each)."""
    return load_dataset("TICTACTOE", seed)


def bcw_split(seed):
    """Raw 50/50 split of BCW, shared by `ds_bcw` and `ds_bcw_raw`.

    The 16 rows with a missing value (column `Bare_nuclei`) are dropped here, before the
    permutation and the split, so every model sees the same rows and the same split."""
    data = fetch_uci(15)
    X = data.data.features.to_numpy(float)
    y = (data.data.targets.to_numpy().astype(str).ravel() == "4").astype(float)
    keep = ~np.isnan(X).any(axis=1)
    X, y = X[keep], y[keep]
    perm = np.random.default_rng(seed).permutation(len(X))
    return _split(X[perm], y[perm])


def ds_bcw(seed):
    """Breast Cancer Wisconsin, fuzzified into low/medium/high degrees.

    The fuzzification is estimated on the training half only. The classes are imbalanced
    (about 65 % negatives), so balanced accuracy is reported as well."""
    Xtr, ytr, Xte, yte = bcw_split(seed)
    Ftr, Fte, _ = fuzzify_train_test(Xtr, Xte, [f"f{j}" for j in range(Xtr.shape[1])])
    return Ftr, ytr, Fte, yte


def ds_bcw_raw(seed):
    """BCW without fuzzification: the 9 original numeric features, for the CART baseline.

    Same rows, permutation and split as `ds_bcw`."""
    return bcw_split(seed)


# key: (name, loader, task, balanced)
DATASETS = {
    "xnor":   ("XNOR",      ds_xnor,   "regression",     False),
    "monk1":  ("MONK-1",    ds_monk1,  "classification", False),
    "monk2":  ("MONK-2",    ds_monk2,  "classification", False),
    "ttt":    ("TTT",       ds_ttt,    "classification", False),
    "bcw":    ("BCW",       ds_bcw,    "classification", True),
}
ORDER = ["xnor", "monk1", "monk2", "ttt", "bcw"]

# BCW is the only dataset the max-min models receive fuzzified; CART takes the raw features.
RAW_LOADERS = {"bcw": ds_bcw_raw}


def raw_feature_names(key, n_features):
    """Return the names of the raw columns, used to print CART rules.

    Nominal datasets return their one-hot names (`a5_1`, `middle-middle-square_x`, ...)."""
    source = {"monk1": "MONKS", "monk2": "MONKS2", "ttt": "TICTACTOE"}.get(key)
    if source:
        return load_dataset(source, 0, return_names=True)[4]
    if key == "bcw":
        return list(fetch_uci(15).data.features.columns)
    return [f"x{j}" for j in range(n_features)]


def score(task, y, p):
    """Return R2 for regression, accuracy at threshold 0.5 for classification."""
    from common.metrics import r2_score
    y, p = np.asarray(y, float).ravel(), np.asarray(p, float).ravel()
    if task == "regression":
        return r2_score(y, p)
    return float(np.mean((p >= 0.5) == (y >= 0.5)))
