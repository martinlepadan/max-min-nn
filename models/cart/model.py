"""CART (scikit-learn decision tree), the baseline of the benchmark.

`fit` uses the scikit-learn defaults; `auto_fit` selects `max_depth` by cross-validation on
the training set only. A rule is a root-to-leaf path.
"""
import numpy as np
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from common.base import FuzzyModel

# `max_depth` grid searched by `auto_fit`. `None` = unbounded tree (the scikit-learn default),
# kept in the grid so that cross-validation can select no depth limit.
DEPTH_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, None]


class CARTBaseline(FuzzyModel):
    """Wrapper giving a scikit-learn tree the benchmark interface (`predict`, `r2`, structure
    statistics)."""

    def __init__(self, tree, task, chosen_depth=None):
        self.tree = tree
        self.task = task
        self.chosen_depth = chosen_depth       # max_depth of the tree; None = unbounded

    # Training
    @classmethod
    def fit(cls, X, y, task="regression", seed=0, max_depth=None):
        """Fit a tree with the scikit-learn defaults, and `max_depth` if given. `seed` only
        breaks ties between splits, which makes the run reproducible."""
        est = (DecisionTreeRegressor if task == "regression" else DecisionTreeClassifier)
        model = est(random_state=seed, max_depth=max_depth)
        model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return cls(model, task, chosen_depth=max_depth)

    @classmethod
    def auto_fit(cls, X, y, task="regression", seed=0, cv=5):
        """Fit a tree whose `max_depth` is selected in `DEPTH_GRID` by `cv`-fold
        cross-validation on `(X, y)`, the training data. Folds are stratified in
        classification."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if task == "regression":
            est, scoring = DecisionTreeRegressor(random_state=seed), "r2"
            splitter = KFold(n_splits=cv, shuffle=True, random_state=seed)
        else:
            est, scoring = DecisionTreeClassifier(random_state=seed), "accuracy"
            splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        search = GridSearchCV(est, {"max_depth": DEPTH_GRID}, scoring=scoring, cv=splitter)
        search.fit(X, y)
        return cls(search.best_estimator_, task, chosen_depth=search.best_params_["max_depth"])

    # Prediction
    def predict_proba(self, X):
        """Continuous output: the leaf mean in regression, the fraction of positives in the
        leaf in classification. Piecewise constant, with at most one value per leaf; not a
        membership degree."""
        X = np.asarray(X, dtype=float)
        if self.task == "regression":
            return self.tree.predict(X).astype(float)
        proba = self.tree.predict_proba(X)
        classes = list(self.tree.classes_)
        return proba[:, classes.index(1.0)] if 1.0 in classes else np.zeros(len(X))

    def predict(self, X, threshold=None):
        return self.tree.predict(np.asarray(X, dtype=float)).astype(float)

    # Interpretability
    def structure(self):
        """Return dict(leaves, depth, tests): number of leaves, depth of the tree, mean number
        of tests per rule (mean leaf depth)."""
        t = self.tree.tree_
        depths = np.zeros(t.node_count, dtype=int)
        leaf_depths = []
        for node in range(t.node_count):                 # children always have a larger index
            left, right = t.children_left[node], t.children_right[node]
            if left == -1:
                leaf_depths.append(depths[node])
                continue
            depths[left] = depths[right] = depths[node] + 1
        return dict(leaves=int(self.tree.get_n_leaves()),
                    depth=int(self.tree.get_depth()),
                    tests=float(np.mean(leaf_depths)))

    def rules(self, feature_names=None, top=3):
        """Return the `top` rules (root-to-leaf paths) that cover the most training examples,
        as (text, leaf value, number of examples). The text is a conjunction of tests
        `name<=threshold` or `name>threshold`."""
        t = self.tree.tree_
        names = feature_names or [f"x{j}" for j in range(self.tree.n_features_in_)]
        out = []

        def walk(node, conds):
            left, right = t.children_left[node], t.children_right[node]
            if left == -1:
                value = t.value[node].ravel()
                score = float(value[-1]) if self.task != "regression" else float(value[0])
                out.append((" AND ".join(conds) or "(true)", score, int(t.n_node_samples[node])))
                return
            name, thr = names[t.feature[node]], t.threshold[node]
            walk(left, conds + [f"{name}<={thr:.3g}"])
            walk(right, conds + [f"{name}>{thr:.3g}"])

        walk(0, [])
        return sorted(out, key=lambda r: -r[2])[:top]
