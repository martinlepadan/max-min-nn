# V2-credit: `Δ` credit, with `y` at every layer

> **Note (December 2026).** Design note written during the internship, left as it was. The paths it cites predate the restructuring of the repository: `benchmark.py` became `experiments/split_benchmark.py`, `cv_benchmark.py` became `experiments/cv_benchmark.py`, `piste_profondeur.py` became `experiments/free_switch.py`. Its figures use a 50/50 split; those of the report, in cross-validation, are in `results/CV_BENCHMARK.md`.

This document is a record. `md/FINAL_NETWORK.md` now describes only the scheme that was kept;
everything that was tried around it is here: the variants on where `y` enters, the ablations of the
per-unit rule, and the independent trainings that serve as controls.

---

## 0. The scheme that was kept, in ten lines

```
for each AND layer:
    5 epochs:
        1. cost matrix (P positives × W units)
        2. each positive → its K = 2 cheapest units
        3. each unit     → relax-or-repair on its cluster
    vocabulary of the next layer = [literals, U, 1−U]
head: B = chebyshev(U, y)
then: pruning
```

`cost(n, i) = max_m ( u_cand(m) − y_m )⁺` where `cand = min(A_i, impl(ℓ_n, 1−y_n))`: the excess
that unit `i` would have if it absorbed `n`. This excess is the Chebyshev `Δ` of the augmented
cluster, except that it is evaluated at `Δ = 0`. We have `E(0) ≥ Δ*` and `E(0) = 0 ⟺ Δ* = 0`, so
it is an upper bound and it vanishes in the right place. Full derivation: `md/FINAL_NETWORK.md` §3.

**Every layer is trained against the same `y`.** This is the point this document questions.

---

## 1. Is `y` really needed at every layer?

The scheme is greedy: each layer covers `y` on its own, and the next one can only patch things up.
Two alternatives were built and measured. Neither goes back to the propagated target
`impl(B_i, y_n)`, which is **proved degenerate** (a single distinct target out of 32, on the four
binary datasets). This is the homogenization wall, and it cannot be crossed from that side.

### 1.1 Propagating what the layer above asks for

Once layer 2 is learned, its clauses carry vetoes on the columns `u_m` and `¬u_m` of the
vocabulary, and these vetoes **differ with `m`**, which is what `impl(B_i, y)` lacked:

| veto on | what it imposes on unit `m` of layer 1 |
|---|---|
| `¬u_m` | `u_m ≥ t`, a **floor** |
| `u_m` | `u_m ≤ 1−t`, a **ceiling** |

It is the same two-sided system, so the same resolution applies. We bootstrap layer 1 against
`y`, then alternate: layer 2 against `y`, layer 1 against the demands of layer 2. **`y` now
enters only at the top.** With 1 round of alternation instead of 3, the mean falls to .954.

### 1.2 The hidden layer learns the error, never `y`

Flattened, the network computes `ŷ = OR_i (conjunction unless a hidden unit fires)`. The hidden
layer is **subordinate** there: its role is to say when the rule above is wrong. Its natural target
is therefore the error of that rule. Hence a construction that follows the order of the logic:

```
1. a flat rule on the literals                              against `y`
2. its false positives:  (ŷ − y)⁺
3. the hidden layer fires exactly there                     against the error
4. the output refitted on [ℓ, U, 1−U], where ¬u_m exists    against `y`
```

This is the most defensible of the three schemes: "a rule, then its exceptions" rather than "each
layer redoes the same work".

### 1.3 The three schemes, 5 seeds

| | XNOR | MONK-1 | MONK-2 | TTT | BCW | **mean** |
|---|---|---|---|---|---|---|
| **`y` at every layer** *(kept)* | .998 | 1.000 | **.912** | **.996** | .939 | **.969** |
| targets from above, 3 rounds (§1.1) | .995 | 1.000 | .903 | .969 | .924 | .958 |
| exceptions (§1.2) | .997 | 1.000 | .847 | .985 | **.950** | .956 |

**Conclusion.** The greedy scheme is not necessary, since two schemes work without it, but it
remains better by .011 to .013, and the gap is concentrated on MONK-2 and TTT, the most structured
datasets. The "exceptions" scheme, on the other hand, gives the best BCW of the repository (.950,
above CART). This is consistent with an observation made several times here: noisy real data
prefers schemes that build by error correction.

This is a deliberate trade-off, not a proven necessity. If the criterion becomes the elegance of
the construction rather than the score, §1.2 is the right candidate.

> Warning: the one-seed smoke test announced MONK-2 at .921 for "exceptions". With 5 seeds:
> **.847**. One seed is worth nothing.

---

## 2. Ablation of the per-unit rule

The "relax-or-repair" step is the heaviest in the code: a loop, two branches, a targeted removal.
We cut it down in three ways, with the `Δ` credit unchanged.

| per-unit rule | XNOR | MONK-1 | MONK-2 | TTT | BCW | **mean** |
|---|---|---|---|---|---|---|
| **A** relax-or-repair *(kept)* | 0.995 | 1.000 | **0.824** | **0.933** | **0.904** | **0.931** |
| **B** relax only | 0.995 | 1.000 | 0.699 | **0.380** | 0.693 | 0.753 |
| **C** remove only (greedy selection) | **−1.715** | 1.000 | 0.824 | 0.925 | 0.789 | 0.365 |
| **D** raw meet, no processing | 0.996 | 1.000 | 0.699 | 0.380 | 0.693 | 0.754 |

Look at where each one breaks. B collapses on TTT and MONK-2, the binary datasets. C collapses on
XNOR, the graded dataset. This is exactly what the bound predicts:

```
relaxing by Δ caps the unit at 1 − Δ    ⇒    admissible iff   Δ ≤ 1 − min y
```

The bound is zero on binary targets (`min y = 1`), so we have to remove. On graded targets there
is a margin, so we relax. **The ablation validates not only the performance but also the
derivation.**

And B ≡ D to within the last digit (0.753 against 0.754, same values dataset by dataset): on a
binary target, relaxing does literally nothing, since the bound is 0. Each of the two branches is
indispensable, on disjoint datasets: **the training cannot be simplified.**

---

## 3. Four independent trainings: the credit does all the work

None of them derives from the `Δ` credit. All comply with the specification and share the same
base.

| training | XNOR | MONK-1 | MONK-2 | TTT | BCW | **mean** |
|---|---|---|---|---|---|---|
| **random** hidden layer, nothing learned | −1.016 | 0.514 | 0.685 | 0.355 | 0.667 | 0.241 |
| same, width 128 | −1.984 | 0.514 | 0.685 | 0.355 | 0.667 | **0.047** |
| credit **drawn at random** | −0.001 | 0.588 | 0.676 | 0.355 | 0.667 | 0.457 |
| **geometric** credit (drawn anchors) | −0.001 | 0.569 | 0.676 | 0.363 | 0.673 | 0.456 |
| **max-min perceptron** (exact open/close, without `β`) | −0.002 | 0.491 | 0.537 | 0.470 | **0.912** | 0.482 |
| **`Δ` credit** | 0.995 | 1.000 | 0.824 | 0.933 | 0.904 | **0.931** |

Random credit 0.457, geometric credit 0.456, `Δ` credit 0.931. The performance does not come from
the meet, from Chebyshev or from depth: **it comes from who receives which example.**

Widening a random layer makes it worse (from 0.241 to 0.047 at W = 128): more untrained units,
more spurious activations that the head has to veto. Random features do not work here.

The max-min perceptron takes BCW to 0.912, above the reference, like the critical-path gradient
(0.924) and like C+A (0.947). Everything that works **online, example by example**, copes better
with noisy real data. This is a third signal pointing the same way, along with §1.3.

> Warning: the tables of §2 and §3 were measured before pruning became the default. Their
> reference is 0.931, not 0.969. The conclusion rests on the gaps, not on the levels.

---

## 4. The other ways of training, set aside

About twenty leads, with their figures and the mechanism of their failure, are in
`md/PISTES_PASSE_ARRIERE.md`. Three lessons come out of them:

- Sanchez's **propagated target** is degenerate in this architecture (1 distinct target out of
  32); neither fan-in, nor convex mixing, nor `adaptative_approx` repairs it;
- the `max` of the head admits exactly two inversions, the ceiling (universal) and the floor
  (which requires a credit); there is no third option;
- the gradient does not repair the clauses, it **fills the dead units** (measured: freezing the
  live units blocks only 1% of the steps).

---

## 5. What remains open

- The rankings by `E(0)` and by `Δ*` do not agree exactly on a graded target (Spearman 0.55 to
  0.61, against 1.000 on binary). That this costs little is **observed, not proved**.
- The cost of the credit is `O(W·P·N·d)` per epoch and per layer. That is where all the
  performance comes from (§3), so it is not negotiable as things stand.
- `K = 2` and 5 epochs were not swept systematically.
