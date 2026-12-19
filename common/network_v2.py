import numpy as np

from common.fuzzy import equ, mmp, impl
from common.inversion_equ import (cible_precedente_complete, cible_precedente_strauss,
                                  cible_precedente_v3)
from common.network import BaseMaxMinNet


class V2Net(BaseMaxMinNet):
    """V2 (IPMU article): each neuron has a switch `b`, `z = equ(mmp(A, x), b)`. b = 1 keeps
    the max-min value, b = 0 negates it, so the network can represent non-monotone functions.

    `inversion` selects the formula that propagates the target (see common.inversion_equ):
      "v3"        mip(A.T, equ(t, b)), the baseline
      "strauss"   greatest solution under the upper bounds (variant A)
      "complete"  upper and lower bounds, starting from the current activation (variant B,
                  default)
    """

    version = "V2"

    def __init__(self, sizes, seed=0, inversion="complete", decouple=False,
                 fanin=None, target_lr=1.0, adaptive=False, adapt_base=0.3, **kw):
        self.inversion = inversion
        self.decouple = decouple
        self.fanin = fanin              # inputs read by each neuron (sparse, may overlap); None = dense
        self.target_lr = target_lr      # step on the propagated target: t = x + lr * (inverted - x); 1 = full
        self.adaptive = adaptive        # lr = rho + (1 - rho) * adapt_base, rho = fraction of neurons reproduced
        self.adapt_base = adapt_base    #   full step when the inversion is exact, damped when it fails
        super().__init__(sizes, seed=seed, **kw)

    def _init_extra(self, rng):
        self.b = [rng.random(self.sizes[k + 1]) for k in range(len(self.sizes) - 1)]
        self.feasibility_history = []
        self._epoch_counts = {}
        self._total_counts = {}
        # Sparse connections: each neuron reads a subset of the inputs. A zero weight gives
        # impl(0, .) = 1, so the mip inversion does not constrain the inputs that are not read.
        #   fanin=f   f random inputs per neuron (neurons may share inputs)
        #   decouple  disjoint blocks (no sharing)
        self.masks = None
        if self.fanin is not None:
            self.masks = [self._fanin_mask(self.sizes[k + 1], self.sizes[k], self.fanin, rng)
                          for k in range(len(self.sizes) - 1)]
        elif self.decouple:
            self.masks = [self._bloc_mask(self.sizes[k + 1], self.sizes[k], rng)
                          for k in range(len(self.sizes) - 1)]
        if self.masks is not None:
            self.A = [A * m for A, m in zip(self.A, self.masks)]

    @staticmethod
    def _fanin_mask(n_out, n_in, fanin, rng):
        """Mask where each neuron reads `fanin` inputs drawn at random; neurons may share inputs."""
        f = min(fanin, n_in)
        mask = np.zeros((n_out, n_in))
        for i in range(n_out):
            mask[i, rng.choice(n_in, size=f, replace=False)] = 1.0
        return mask

    @staticmethod
    def _bloc_mask(n_out, n_in, rng):
        """Mask with disjoint blocks of inputs when n_out <= n_in, else one input per neuron,
        assigned in rotation."""
        mask = np.zeros((n_out, n_in))
        if n_out <= n_in:
            for i, cols in enumerate(np.array_split(rng.permutation(n_in), n_out)):
                mask[i, cols] = 1.0
        else:
            cols = rng.permutation(n_in)
            for i in range(n_out):
                mask[i, cols[i % n_in]] = 1.0
        return mask

    def neuron(self, k, z):
        return equ(mmp(self.A[k], z), self.b[k])

    def _invert(self, k, t, y0):
        """Return the target of the previous layer, by the formula selected by `inversion`."""
        A, b = self.A[k], self.b[k]
        if self.inversion == "v3":
            return cible_precedente_v3(A, b, t)
        if self.inversion == "strauss":
            return cible_precedente_strauss(A, b, t)
        return cible_precedente_complete(A, b, t, y0)

    def _step1_weights(self, k, x, t, lam_a, lam_b):
        """Step 1: solve `equ(mmp(a, x), b) = t` for fixed `x` and `t`, then move `A` and `b`
        towards that solution at rates `lam_a` and `lam_b`.

        The solution has a Boolean `b` when one exists: b = 1 with mmp(a, x) = t if
        `t <= max(x)`, b = 0 with mmp(a, x) = 1 - t if `1 - t <= max(x)`. If both hold, the
        one nearest the current `b` is taken; if neither holds, `a = 0` and `b = 1 - t`."""
        A, b = self.A[k], self.b[k]
        xmax = x.max()
        is_t2 = t <= xmax
        is_t4 = (1.0 - t) <= xmax
        both = is_t2 & is_t4
        is_t3 = (~is_t2) & (~is_t4)

        go_direct = np.where(both, b >= 0.5, is_t2)

        level = np.where(go_direct, t, 1.0 - t)
        b_target = np.where(go_direct, 1.0, 0.0)
        a_new = impl(x[None, :], level[:, None])

        a_new[is_t3] = 0.0
        b_target = np.where(is_t3, 1.0 - t, b_target)

        self.A[k] = (1.0 - lam_a) * A + lam_a * a_new
        self.b[k] = (1.0 - lam_b) * b + lam_b * b_target

    # optional gradient step, not specified in the article
    def _step2_gradient(self, k, x, t, beta):
        A, b = self.A[k], self.b[k]
        s = mmp(A, x)
        yhat = equ(s, b)
        err = t - yhat

        # sign of the slope of equ(s, b) in s
        sigma = np.where(s + b >= 1.0, 1.0, -1.0)
        mins = np.minimum(A, x[None, :])
        j_star = mins.argmax(axis=1)
        rows = np.arange(A.shape[0])
        A[rows, j_star] = np.clip(A[rows, j_star] + beta * sigma * err, 0.0, 1.0)

    def backward_layer(self, k, z_prev, t, lam_a, lam_b, beta):
        x = np.asarray(z_prev, dtype=float)
        t = np.asarray(t, dtype=float)

        self._step1_weights(k, x, t, lam_a, lam_b)
        if self.use_gradient_step:
            self._step2_gradient(k, x, t, beta)
        if self.masks is not None:
            self.A[k] = self.A[k] * self.masks[k]   # the updates fill the masked zeros: mask again
        t_prev = self._invert(k, t, x)
        # per neuron: does the forward pass from the inverted target give the target back?
        ok = np.isclose(equ(mmp(self.A[k], t_prev), self.b[k]), t, atol=1e-8)
        self._record(k, "exact" if ok.all() else "approx")
        # Step on the target: move from the current activation towards the inverted target
        # instead of replacing it.
        #   adaptive   full step when every neuron is reproduced (rho = 1), damped otherwise
        #   target_lr  fixed step
        if self.adaptive:
            rho = float(ok.mean())
            t_prev = x + (rho + (1.0 - rho) * self.adapt_base) * (t_prev - x)
        elif self.target_lr != 1.0:
            t_prev = x + self.target_lr * (t_prev - x)
        return t_prev

    def _record(self, layer, mode):
        self._epoch_counts.setdefault(layer, {"exact": 0, "approx": 0})
        self._epoch_counts[layer][mode] += 1

    def _on_epoch_start(self):
        self._epoch_counts = {}

    def _on_epoch_end(self, epoch):
        rates = {}
        for layer, c in self._epoch_counts.items():
            tot = c["exact"] + c["approx"]
            rates[layer] = c["exact"] / tot if tot else 0.0

            acc = self._total_counts.setdefault(layer, {"exact": 0, "approx": 0})
            acc["exact"] += c["exact"]
            acc["approx"] += c["approx"]
        self.feasibility_history.append(rates)

    def feasibility_rate(self):
        """Fraction of backward steps whose inversion reproduced every target of the layer,
        over the whole training: {"per_layer": {layer: rate}, "global": rate}."""
        per_layer = {}
        total_exact = total = 0
        for layer in sorted(self._total_counts):
            c = self._total_counts[layer]
            n = c["exact"] + c["approx"]
            per_layer[layer] = c["exact"] / n if n else 0.0
            total_exact += c["exact"]
            total += n
        return {
            "per_layer": per_layer,
            "global": total_exact / total if total else 0.0,
        }
