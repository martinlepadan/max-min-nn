import numpy as np

from fuzzy import equ, mip
from common.metrics import r2_score
from versions.network_direct import DirectSolveNet


class HybridNet(DirectSolveNet):
    """
    Two-phase training:
      phase 1 (warm-start): DirectSolveNet's analytic target propagation, no gradient
                            -> lands the weights in a good basin.
      phase 2 (refine):     per-sample SGD (target propagation + winner gradient, like V1),
                            a much stronger optimizer than one batch step/epoch.

    Comes from the experiment where an analytic warm-start followed by V1's per-sample
    SGD reached R2 ~ 0.96 on V1 (random-init SGD plateaus at ~0.58).

    Each phase-2 step, per layer and per sample: nudge the winning weight toward the
    target, then propagate a *dense* target to the previous layer via mip (this dense
    signal is what a plain winner sub-gradient lacks).

    learn_b : also learn the switch b in phase 2 (per-sample gradient). Helps a lot on
    V1 (0.88 -> 0.93) and MONKS, but hurts data with genuine hard switches like V2
    (continuous drift blurs the {0,1} poles), which prefer learn_b=False.

    lr_decay : per-epoch multiplicative decay of the phase-2 step (beta_epoch = beta *
    lr_decay**epoch). Default 1.0 (off) keeps V1/V2 at their peak; a mild decay flattens
    and extends the plateau instead of the SGD diverging after it, and helps MONKS
    (variance halved).
    """

    version = "HYBRID"

    def _init_extra(self, rng):
        super()._init_extra(rng)
        self.learn_b = True # learn the switch b in phase 2 (per-sample gradient)
        self.beta_b = 0.1 # learning rate for b
        self.lr_decay = 1.0 # phase-2 per-epoch multiplicative decay on beta (1 = none)

    def _sgd_sample(self, x, y, beta):
        """One per-sample step: target propagation + winner gradient (V1-style)."""
        zs = [np.asarray(x, dtype=float)]
        for k in range(self.n_layers):
            zs.append(self.neuron(k, zs[-1])) # equ(mmp(A, z), b)

        t = np.atleast_1d(np.asarray(y, dtype=float)) # target for the output
        for k in reversed(range(self.n_layers)):
            A, b, z_prev = self.A[k], self.b[k], zs[k]
            mins = np.minimum(A, z_prev[None, :])
            s = mins.max(axis=1)
            j = mins.argmax(axis=1)
            rows = np.arange(A.shape[0])
            err = t - equ(s, b)

            # gradient step on the weight
            sigma = np.where(s + b >= 1.0, 1.0, -1.0)
            A[rows, j] = np.clip(A[rows, j] + beta * sigma * err, 0.0, 1.0)

            # gradient step on b
            if self.learn_b:
                active_c1 = np.minimum(s, b) >= np.minimum(1.0 - s, 1.0 - b)
                gb = np.where(active_c1, (b < s).astype(float), -(b > s).astype(float))
                self.b[k] = b = np.clip(b + self.beta_b * gb * err, 0.0, 1.0)

            # dense target for the previous layer
            t = mip(A.T, equ(t, b))

    def fit(self, X, Y, X_eval, Y_eval, lam=None, lam_b=0.3, beta=0.1,
            warmup=15, epochs=200, patience=20, delta=1e-3, verbose=False,
            X_test=None, Y_test=None, seed=0):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)

        # First phase : analytic warm-start (no gradient, full solve)
        self.grad, self.lam_a = False, 1.0
        super().fit(X, Y, X_eval, Y_eval, lam_b=lam_b, epochs=warmup,
                    patience=warmup, delta=delta, X_test=X_test, Y_test=Y_test)
        r2_tr, r2_te = list(self.r2_train_hist), list(self.r2_test_hist)
        self.phase_boundary = len(r2_tr)   # for the learning-curve plot

        # Second phase : per-sample SGD refinement
        rng = np.random.default_rng(seed)
        best_r2 = r2_score(Y_eval, self.predict(X_eval))
        best_snapshot = self._snapshot()
        best_patience_r2, wait = best_r2, 0

        for epoch in range(epochs):
            beta_epoch = beta * (self.lr_decay ** epoch)   # learning-rate decay
            for i in rng.permutation(len(X)):
                self._sgd_sample(X[i], Y[i], beta_epoch)

            r2 = r2_score(Y_eval, self.predict(X_eval))
            r2_tr.append(r2_score(Y, self.predict(X)))
            r2_te.append(r2_score(Y_test, self.predict(X_test)) if X_test is not None else r2)
            if verbose:
                print(f"[sgd] epoch {epoch:3d}  R2={r2:.4f}")

            if r2 > best_r2:
                best_r2, best_snapshot = r2, self._snapshot()
            if r2 > best_patience_r2 + delta:
                best_patience_r2, wait = r2, 0
            else:
                wait += 1
                if wait >= patience:
                    break

        self._restore(best_snapshot)
        self.r2_train_hist, self.r2_test_hist = r2_tr, r2_te
        return r2_te
