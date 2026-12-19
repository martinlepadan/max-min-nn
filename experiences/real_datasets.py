"""Five real datasets added to the benchmark next to BCW, all with a binary target.

    heart        Heart Disease (Cleveland), UCI 45     disease present (num > 0)
    german       Statlog German Credit, UCI 144        bad credit risk (class = 2)
    ionosphere   Ionosphere, UCI 52                    good radar return ('g')
    blood        Blood Transfusion, UCI 176            donated blood
    wine         Wine Quality, red wines, UCI 186      quality >= 6

Rows with a missing value are dropped. Numeric columns come first, raw; categorical columns
follow, one-hot encoded. The files are read from `data/uci_cache/`.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from common.data import fetch_uci, fuzzify_train_test

REAL_DATASETS = ["heart", "german", "ionosphere", "blood", "wine"]
REAL_NAMES = {"heart": "Heart", "german": "German", "ionosphere": "Ionosphere",
              "blood": "Blood", "wine": "Wine"}

_HEART_CATEGORICAL = ["cp", "restecg", "slope", "thal"]


def _assemble(features, positive, categorical):
    """Return `(X, y, names, number of numeric columns)`, numeric columns first."""
    complete = ~features.isna().any(axis=1)
    features = features[complete]
    y = np.asarray(positive)[complete.to_numpy()].astype(float)
    numeric = [c for c in features.columns if c not in categorical]
    X, names = features[numeric].to_numpy(float), list(numeric)
    if categorical:
        dummies = pd.get_dummies(features[categorical].astype(str))
        X = np.hstack([X, dummies.to_numpy(float)])
        names += list(dummies.columns)
    return X, y, names, len(numeric)


@lru_cache(maxsize=None)
def _load(key):
    if key == "heart":
        data = fetch_uci(45).data
        return _assemble(data.features, data.targets.to_numpy().ravel() > 0,
                         _HEART_CATEGORICAL)
    if key == "german":
        data = fetch_uci(144).data
        categorical = [c for c in data.features.columns
                       if not pd.api.types.is_numeric_dtype(data.features[c])]
        return _assemble(data.features, data.targets.to_numpy().ravel() == 2, categorical)
    if key == "ionosphere":
        data = fetch_uci(52).data
        return _assemble(data.features,
                         data.targets.to_numpy().astype(str).ravel() == "g", [])
    if key == "blood":
        data = fetch_uci(176).data
        return _assemble(data.features, data.targets.to_numpy().ravel() == 1, [])
    if key == "wine":
        data = fetch_uci(186).data
        red = (data.original["color"] == "red").to_numpy()
        return _assemble(data.features[red],
                         data.targets.to_numpy().ravel()[red] >= 6, [])
    raise ValueError(f"Unknown dataset: {key}")


def load_real(key):
    """Return `(X, y, names)` for one of `REAL_DATASETS`: the full dataset, unsplit."""
    X, y, names, _ = _load(key)
    return X, y, names


def encode_real(key, Xa, Xb, names):
    """Fuzzify the numeric columns, with parameters from `Xa` only; keep the one-hot columns.

    Return `(Fa, Fb, names)`."""
    n = _load(key)[3]
    Fa, Fb, fuzzy_names = fuzzify_train_test(Xa[:, :n], Xb[:, :n], names[:n])
    return (np.hstack([Fa, Xa[:, n:]]), np.hstack([Fb, Xb[:, n:]]),
            list(fuzzy_names) + list(names[n:]))
