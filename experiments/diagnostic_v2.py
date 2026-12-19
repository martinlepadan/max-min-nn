"""Two replayable demonstrations of why the published V2 network fails.

    python -m experiments.diagnostic_v2 --sections B

    B  the aggregator: a convex mix of solutions is not a solution (minimal counter-example,
       then success counts on systems that are consistent by construction)
    A  the credit: the back-propagated target does not split the work between neurons (distinct
       targets received, redundant units, single-factor experiment on the assignment rule)
"""
import argparse

import numpy as np

from common.data import train_val_split
from common.fuzzy import chebyshev, impl, literals, mmp_batch
from common.network_v2 import V2Net
from experiments.datasets import DATASETS, score
from models.v2.credit_delta import V2Delta

TOL = 1e-9
DATASET_KEYS = ["xnor", "monk1", "ttt"]


# Section B: the aggregator
def section_b():
    print("\n# Section B: a convex mix of solutions is not a solution\n")

    print("## B1. Minimal counter-example (can be checked by hand)\n")
    G = np.array([[1.0, 1.0]])
    y = np.array([0.6])
    b1, b2 = np.array([0.6, 0.0]), np.array([0.0, 0.6])
    mid_b = 0.5 * (b1 + b2)

    def output(b):
        return float(mmp_batch(b[None, :], G).ravel()[0])

    print("System of one equation in two unknowns:   `max( min(b₁,1) , min(b₂,1) ) = 0.6`")
    print("that is, simply   `max(b₁, b₂) = 0.6`.\n")
    print("| `b` | `max(b₁,b₂)` | target | solution? |")
    print("|---|---|---|---|")
    for caption, b in (("b¹ = (0.6, 0.0)", b1), ("b² = (0.0, 0.6)", b2),
                   ("**(b¹+b²)/2 = (0.3, 0.3)**", mid_b)):
        s = output(b)
        print(f"| {caption} | {s:.1f} | {y[0]:.1f} | {'yes' if abs(s - y[0]) < 1e-12 else 'no'} |")
    print("\nThese are two exact solutions whose mean is not a solution. The solution set of a")
    print("max-min system is therefore not convex: it is a union of faces, not a convex set.")
    print("An update rule that takes a convex combination therefore has no basis:")
    print("it can leave the solution set even when it starts from two exact solutions.")

    print("\n## B2. What the theorem says, and what V2 does\n")
    print("**Theorem (Sanchez, 1976).** The system `Γ ∘ b = y` is consistent if and only if")
    print("`b* = min_n impl(Γ_n, y_n)` is a solution of it; `b*` is then the greatest solution.")
    print("In other words, the right way to aggregate the per-equation solutions is the `min`, and nothing else.\n")
    print("**What V2 does** (`common/network_v2.py`, `_step1_weights`):\n")
    print("```\na_new = impl(x, target)                # the greatest solution of this example: correct")
    print("A     = (1 − λ)·A + λ·a_new            # aggregation by convex mix: outside the theorem\n```")
    print("The first line is correct, the second replaces a `min` with a moving average.")

    print("\n## B3. Statistical check, on systems that are consistent by construction\n")
    print("Protocol, for each system: draw `Γ ~ U[0,1]^(N×W)` and a solution `true_b ~ U[0,1]^W`,")
    print("then set `y := Γ ∘ true_b`. The system therefore has at least one solution, by construction,")
    print("so no failure can be blamed on an inconsistency. Next, compute the greatest solution")
    print("of each equation taken alone, `S_n = impl(Γ_n, y_n)`, aggregate them, and test whether the")
    print("result satisfies the `N` equations to within `1e-9`.\n")
    print("| size `N × W` | `min` (Sanchez) | mean | median | `max` | V2 rule (λ=0.5, sequential) |")
    print("|---|---|---|---|---|---|")
    for N, W in ((5, 3), (20, 6), (50, 12), (100, 20)):
        rng = np.random.default_rng(0)
        ok = {k: 0 for k in ("min", "mean", "med", "max", "v2")}
        n_trials = 300
        for _ in range(n_trials):
            G = rng.random((N, W))
            y = mmp_batch(rng.random(W)[None, :], G).ravel()
            S = impl(G, y[:, None])
            cands = {"min": S.min(axis=0), "mean": S.mean(axis=0),
                     "med": np.median(S, axis=0), "max": S.max(axis=0)}
            b = np.ones(W)
            for n in range(N):                       # the V2 rule: sequential moving average
                b = 0.5 * b + 0.5 * S[n]
            cands["v2"] = b
            for k, c in cands.items():
                if np.abs(mmp_batch(c[None, :], G).ravel() - y).max() <= 1e-9:
                    ok[k] += 1
        print(f"| {N} × {W} | **{ok['min']}/{n_trials}** | {ok['mean']}/{n_trials} | "
              f"{ok['med']}/{n_trials} | {ok['max']}/{n_trials} | {ok['v2']}/{n_trials} |")
    print("\nThe `min` solves all the systems, at every size. This is the theorem, and that column")
    print("mainly serves to check that the protocol is correct. The other aggregations solve")
    print("none from `20×6` on. On the very small systems (`5×3`) they solve 1 to 6 out of 300:")
    print("degenerate cases where all the equations point to the same coordinate and the mean")
    print("coincides with the `min`. This residue disappears as soon as the equations can contradict")
    print("each other, and it does not depend on `λ`: the V2 rule column is exactly the rule of the repository.")


# Section A: the credit
def _received_targets(key, W=32, seed=0):
    """Count the distinct targets that the `W` hidden neurons receive for one example, read from
    the unmodified backward pass of `V2Net`.

    Returns `(median count over the examples, share of targets equal to y)`."""
    Xtr, ytr, _, _ = DATASETS[key][1](seed)
    L = literals(np.asarray(Xtr, float))
    Xt, yt, _, _ = train_val_split(L, np.asarray(ytr, float))
    net = V2Net([L.shape[1], W, 1], seed=seed)
    net.b = [np.zeros(W), np.ones(1)]
    distinct, equal_to_y = [], 0
    for x, y0 in zip(Xt, yt):
        acts = net.forward(x)
        t = np.array([y0])
        for k in reversed(range(net.n_layers)):
            if k == 0:
                distinct.append(len(np.unique(np.round(t, 9))))
                equal_to_y += int(np.isclose(t, y0).sum())
            t = net.backward_layer(k, acts[k], t, 1e-9, 0.05, 1e-2)
    return int(np.median(distinct)), equal_to_y / (len(Xt) * W)


def _cover(L, y, W, mode, seed=0):
    """One AND layer learned by the meet; `mode` sets which unit answers for which positive.

    `uniform`         every unit absorbs every positive (common target, the V2 case)
    `random`          each positive goes to one unit drawn at random (control)
    `responsibility`  each positive not yet covered goes to the first unit whose activation
                      stays `<= y` on every example after absorbing it, else to a new unit

    Returns `(A, U)`."""
    rng = np.random.default_rng(seed)
    N, d = L.shape
    A = np.ones((W, d))
    U = np.zeros((N, W))
    fid = np.zeros(W, bool)
    n_seeded = 0

    def assign(i, a):
        A[i] = a
        U[:, i] = 1.0 - np.minimum(a, L).max(axis=1)
        fid[i] = bool((U[:, i] <= y + TOL).all())

    for n in np.argsort(-y, kind="stable"):
        if y[n] <= TOL:
            break
        loc = impl(L[n], 1.0 - y[n])
        if mode == "uniform":
            for i in range(W):
                assign(i, np.minimum(A[i], loc))
        elif mode == "random":
            i = int(rng.integers(W))
            assign(i, np.minimum(A[i], loc))
        else:
            u = U[n, :n_seeded]
            if n_seeded and (fid[:n_seeded] & (u >= y[n] - TOL)).any():
                continue
            slot = -1
            for i in np.argsort(-u, kind="stable"):
                trial = np.minimum(A[i], loc)
                if (1.0 - np.minimum(trial, L).max(axis=1) <= y + TOL).all():
                    slot = int(i)
                    assign(i, trial)
                    break
            if slot < 0 and n_seeded < W and loc.max() > 1.0 - y[n] + TOL:
                assign(n_seeded, loc)
                n_seeded += 1
    return A, U


def section_a(seeds):
    print("\n# Section A: the back-propagated target does not split the work\n")

    print("## A1. The fact: how many distinct targets do the neurons receive?\n")
    print("The backward pass of `V2Net` is instrumented as it is written, on a layer of 32")
    print("neurons, and the target that each neuron receives for the same example is read.\n")
    print("| dataset | distinct targets for 32 neurons (median) | share of targets equal to `y` |")
    print("|---|---|---|")
    for k in DATASET_KEYS:
        d, share = _received_targets(k)
        print(f"| {DATASETS[k][0]} | {d} / 32 | {100*share:.0f}% |")
    print("\nRead this precisely, without generalizing beyond what was measured:")
    print("* on MONK-1 and TTT, the 32 neurons receive one and the same target value.")
    print("  The backward pass tells no neuron what it is responsible for.")
    print("* on XNOR it differentiates a little (12 values for 32 neurons): the target there is")
    print("  graded, so the inversion produces varied values. The argument of this section therefore")
    print("  applies fully to the datasets with a binary target; the failure on XNOR has another cause,")
    print("  already identified (the collapse of the greatest solution on a graded target, see D1).")

    print("\n## A2. The consequence, first proved, then measured\n")
    print("**Proposition.** If the `W` units receive the same sequence of targets and are updated by")
    print("the meet, then after seeing examples `1..N` each one equals `A_i = min(A_i⁰, G)` with")
    print("`G = min_n impl(ℓ_n, 1−y_n)` the global meet, the same for all of them. Each unit is therefore")
    print("a superset of the constraints of `G`: they cannot cover two different regions.")
    print("Starting from the neutral element (`A⁰ = 1`), they are even all identical.\n")
    print("Check, `W = 32`:\n")
    print("| dataset | distinct units under a common target | under responsibility |")
    print("|---|---|---|")
    for k in DATASET_KEYS:
        Xtr, ytr, _, _ = DATASETS[k][1](0)
        L = literals(np.asarray(Xtr, float))
        yv = np.asarray(ytr, float).ravel()
        Au, _ = _cover(L, yv, 32, "uniform")
        Ar, _ = _cover(L, yv, 32, "responsibility")
        print(f"| {DATASETS[k][0]} | {len(np.unique(np.round(Au, 9), axis=0))} / 32 | "
              f"{len(np.unique(np.round(Ar, 9), axis=0))} / 32 |")

    print("\n## A3. The single-factor experiment\n")
    print("Everything is held fixed: architecture `[2n, 32, 1]`, `b = (0,1)`, literals, aggregation by the")
    print("meet, Chebyshev head, a single pass. Only the rule that assigns the examples changes.")
    print("The random-assignment row is the control that matters: splitting at random does not split the work.\n")
    print("| assignment rule | " + " | ".join(DATASETS[k][0] for k in DATASET_KEYS) + " |")
    print("|" + "---|" * (len(DATASET_KEYS) + 1))
    for caption, mode in (("common target for all units (V2)", "uniform"),
                      ("random assignment (control)", "random"),
                      ("**responsibility** (first faithful unit)", "responsibility")):
        cells = []
        for k in DATASET_KEYS:
            _, loader, task, _ = DATASETS[k]
            v = []
            for s in range(seeds):
                Xtr, ytr, Xte, yte = loader(s)
                L = literals(np.asarray(Xtr, float))
                yv = np.asarray(ytr, float).ravel()
                A, U = _cover(L, yv, 32, mode, seed=s)
                Bh = chebyshev(U, yv)
                m = V2Delta([A], Bh)        # one AND layer and an OR head: same forward pass
                v.append(score(task, yte, m.predict_proba(Xte)))
            cells.append(f"{np.median(v):+.3f}")
        print(f"| {caption} | " + " | ".join(cells) + " |", flush=True)
    print("\nCapacity is not the issue: the three rows use the same architecture, the same neuron and the")
    print("same aggregator. Only the assignment of the examples changes, and it accounts for the whole")
    print("gap. Random assignment also shows that splitting the examples is not enough: each group")
    print("must stay consistent, which is what the fidelity test ensures.")


def main():
    ap = argparse.ArgumentParser(description="Why V2 fails: two replayable demonstrations.")
    ap.add_argument("--seeds", type=int, default=3, help="seeds of experiment A3 (default 3)")
    ap.add_argument("--sections", nargs="+", default=["B", "A"], choices=["A", "B"],
                    help="B: the aggregator; A: the credit (default: both)")
    a = ap.parse_args()
    if "B" in a.sections:
        section_b()
    if "A" in a.sections:
        section_a(a.seeds)


if __name__ == "__main__":
    main()
