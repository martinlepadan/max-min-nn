"""The models compared in the report, behind a common fitting signature.

    fit(Xtrain, ytrain, task, seed)  ->  a model with `predict_proba`

Models: V2-Delta (the proposed model), the two networks of the papers (V1, V2) and CART.
CART receives the raw features; the others receive the fuzzified features (they differ only
on BCW).
"""
from common.network import NetBench
from common.network_v1 import V1Net
from common.network_v2 import V2Net
from models.cart.model import CARTBaseline
from models.v2.credit_delta import V2Delta

V2_INVERSION = "complete"     # inversion formula used to train V2, set by `split_benchmark.py --inversion`


def fit_v2d(Xtr, ytr, task, seed):
    """V2-Delta (`models/v2/credit_delta.py`) with its default settings, pruning included.

    `task` is unused: fitting is the same for regression and classification."""
    return V2Delta.fit(Xtr, ytr, seed=seed)


def fit_v2d_ratchet(Xtr, ytr, task, seed):
    """V2-Delta pruned with the "ratchet" criterion (see `V2Delta.prune`)."""
    return V2Delta.fit(Xtr, ytr, criterion="ratchet", seed=seed)


def fit_v1(Xtr, ytr, task, seed):
    """V1 (FuzzIEEE 2025): max-min neuron `mmp(A, z)`, trained by Sanchez inversion."""
    return NetBench.fit(V1Net, Xtr, ytr, seed=seed)


def fit_v2(Xtr, ytr, task, seed):
    """V2 (IPMU): neuron `equ(mmp(A, z), b)`, trained with the `V2_INVERSION` formula."""
    return NetBench.fit(V2Net, Xtr, ytr, seed=seed, net_kwargs={"inversion": V2_INVERSION})


def fit_cart(Xtr, ytr, task, seed):
    """CART with the scikit-learn defaults."""
    return CARTBaseline.fit(Xtr, ytr, task=task, seed=seed)


def fit_cartcv(Xtr, ytr, task, seed):
    """CART with `max_depth` chosen by cross-validation on the training set."""
    return CARTBaseline.auto_fit(Xtr, ytr, task=task, seed=seed)


# key: (column label, fitting function, takes the raw features)
MODELS = {
    "v2d":      ("V2-Δ",              fit_v2d,      False),
    "v2d_ratchet": ("V2-Δ (ratchet)", fit_v2d_ratchet, False),
    "v1":       ("V1 (as published)", fit_v1,       False),
    "v2":       ("V2 (as published)", fit_v2,       False),
    "cart":     ("CART (default)",    fit_cart,     True),
    "cartcv":   ("CART (CV depth)",   fit_cartcv,   True),
}
# Default order. `v2d_ratchet` and `cartcv` are available through `--models`.
MODEL_ORDER = ["v2d", "v1", "v2", "cart"]
MODEL_CHOICES = MODEL_ORDER + ["v2d_ratchet", "cartcv"]
