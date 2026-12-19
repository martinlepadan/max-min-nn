"""Base classes for the models: a subclass implements predict_proba and inherits
predict, r2 and score."""
import numpy as np

from common.metrics import r2_score


class FuzzyModel:
    """Binary classifier or regressor with outputs in [0, 1]. Subclasses implement
    predict_proba."""

    threshold = 0.5

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X, threshold=None):
        thr = self.threshold if threshold is None else threshold
        return (self.predict_proba(X) >= thr).astype(float)

    def r2(self, X, y):
        return r2_score(np.asarray(y, float), self.predict_proba(X))


class MultiClassModel:
    """One-vs-rest classifier: binary sub-models in self.models, predicted class is the
    argmax of their outputs."""

    models: list
    classes: list

    def predict_proba(self, X):
        return np.stack([m.predict_proba(X) for m in self.models], axis=1)   # (N, C)

    def predict(self, X):
        return np.array(self.classes)[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
