import copy
import numpy as np

from common.base import FuzzyModel
from common.fuzzy import impl
from common.metrics import r2_score


def layer_sizes(n_inputs: int, hidden: list | None = None) -> list:
    """Layer sizes, input included, with one output unit. Default hidden sizes: 2n, 4n, 2n, n."""
    if hidden is None:
        hidden = [2 * n_inputs, 4 * n_inputs, 2 * n_inputs, n_inputs]
    return [n_inputs, *hidden, 1]


class BaseMaxMinNet:
    """Base class of the max-min networks of the articles. A version overrides `neuron` and
    `backward_layer`."""

    version = "BASE"

    def __init__(self, sizes: list, seed: int = 0, use_gradient_step: bool = False):
        self.sizes = list(sizes)
        self.use_gradient_step = use_gradient_step
        rng = np.random.default_rng(seed)
        self.A = [rng.random((sizes[k + 1], sizes[k])) for k in range(len(sizes) - 1)]
        self.b = None
        self._init_extra(rng)

    def _init_extra(self, rng):
        """Hook for version-specific parameters (overridden by V2Net)."""
        pass

    def _on_epoch_start(self):
        pass

    def _on_epoch_end(self, epoch):
        pass

    def neuron(self, k: int, z: np.ndarray) -> np.ndarray:
        """Return the output of layer `k` for input `z`."""
        raise NotImplementedError

    def backward_layer(self, k, z_prev, t, lam_a, lam_b, beta):
        """Backward pass of layer `k`: update its weights and return the target of the
        previous layer. `lam_a` and `lam_b` are the update rates of the weights and of the
        switches, `beta` the gradient step."""
        raise NotImplementedError


    @staticmethod
    def greatest_solution(z_prev, t):
        """Greatest solution `a` of `mmp(a, z_prev) = t`, of shape (len(t), len(z_prev))."""
        z_prev = np.asarray(z_prev, dtype=float)
        t = np.asarray(t, dtype=float)
        return impl(z_prev[None, :], t[:, None])


    @property
    def n_layers(self) -> int:
        return len(self.A)

    @property
    def n_inputs(self) -> int:
        return self.sizes[0]

    def forward(self, x):
        """Forward pass: return the list of activations, input included."""

        z = np.asarray(x, dtype=float)
        activations = [z]
        for k in range(self.n_layers):
            z = self.neuron(k, z)
            activations.append(z)
        return activations

    def predict(self, X):
        """Return one prediction per row of X."""
        X = np.asarray(X, dtype=float)
        return np.array([self.forward(x)[-1][0] for x in X])

    def _snapshot(self):
        return (copy.deepcopy(self.A), copy.deepcopy(self.b))

    def _restore(self, snap):
        self.A, self.b = copy.deepcopy(snap[0]), copy.deepcopy(snap[1])

    def fit(self, X, Y, X_eval, Y_eval, lam=1e-9, lam_b=0.05, beta=1e-2,
            epochs=300, patience=20, delta=1e-3, verbose=False, X_test=None, Y_test=None,
            seed=0):
        """Train one example at a time (forward pass, then backward pass through every layer).

        Stops early when the R2 on `(X_eval, Y_eval)` has not gained `delta` for `patience`
        epochs, then restores the best weights. Returns that R2 for each epoch."""
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)

        history = []
        self.r2_train_hist, self.r2_test_hist = [], []
        best_r2 = -np.inf
        best_snapshot = self._snapshot()
        best_patience_r2 = -np.inf
        wait = 0

        for epoch in range(epochs):
            self._on_epoch_start()
            for x, y in zip(X, Y):
                acts = self.forward(x)
                t = np.array([y], dtype=float)
                for k in reversed(range(self.n_layers)):
                    t = self.backward_layer(k, acts[k], t, lam, lam_b, beta)

            r2 = r2_score(Y_eval, self.predict(X_eval))
            history.append(r2)
            self.r2_train_hist.append(r2_score(Y, self.predict(X)))
            self.r2_test_hist.append(
                r2_score(Y_test, self.predict(X_test)) if X_test is not None else r2)
            self._on_epoch_end(epoch)
            if verbose:
                print(f"epoch {epoch:3d}  R2={r2:.4f}")

            if r2 > best_r2:
                best_r2 = r2
                best_snapshot = self._snapshot()

            if r2 > best_patience_r2 + delta:
                best_patience_r2 = r2
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    if verbose:
                        print(f"early stop at epoch {epoch} (no +{delta} R2 over {patience} epochs)")
                    break

        self._restore(best_snapshot)
        return history


class NetBench(FuzzyModel):
    """Adapter giving V1Net and V2Net the benchmark interface: a class-level `fit`, which
    holds out 20% of the rows for early stopping, and a continuous `predict_proba`."""

    def __init__(self, net):
        self.net = net

    @classmethod
    def fit(cls, net_class, X, y, seed=0, net_kwargs=None):
        from common.data import train_val_split
        Xt, yt, Xv, yv = train_val_split(np.asarray(X, float), np.asarray(y, float))
        net = net_class(layer_sizes(X.shape[1]), seed=seed, **(net_kwargs or {}))
        net.fit(Xt, yt, Xv, yv)
        return cls(net)

    def predict_proba(self, X):
        return self.net.predict(X)
