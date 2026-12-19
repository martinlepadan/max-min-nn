# The final network

> **Note (December 2026).** Design note written during the internship, left as written. The paths it cites predate the reorganization of the repository: `benchmark.py` became `experiments/split_benchmark.py`, `cv_benchmark.py` became `experiments/cv_benchmark.py`, and `piste_profondeur.py` became `experiments/free_switch.py`. Its figures use a 50/50 split; those of the report, in cross-validation, are in `results/CV_BENCHMARK.md`.

`models/v2/credit_delta.py` · `V2Delta.fit(X, y)`

> **Architecture `[2n, 32, 32, 1]`, `b = (0, 0, 1)` fixed by position, literals `[x, 1−x]` at the
> input, training by `Δ` credit.**

The single end-of-internship document. It describes the network obtained, what it keeps from the
IPMU article, what it replaces, and why each choice is what it is, each time with the measurement
that decides it.

---

## 1. The neuron

The one from the article, at every layer, without exception:

```
z = equ( max_j min(A_j , v_j) , b )        equ(u, v) = max( min(u,v) , min(1−u, 1−v) )
```

`b` is fixed by **position**: `0` in the AND layers, `1` at the OR head. Now

```
equ(s, 0) = 1 − s        equ(s, 1) = s        (checked: gap 0.0 over 100 000 draws)
```

so the network reads:

```
u_i = 1 − max_j min(A_ij , v_j)        AND layer  (a fuzzy conjunction)
ŷ   =     max_i min(B_i  , u_i)        OR head    (a fuzzy DNF)
```

`A_ij` is a **veto strength** on literal `j`: a strong weight on `1−x₁` turns the unit off when
`x₁` is low, so the unit requires `x₁`. A unit is a conjunction; the head takes their OR.

The head weights `B` are not an added object: they are `A_L`, the last layer of the article,
with its `b_L = 1`.

---

## 2. The forward pass is the article's, bit for bit

20 random draws, `V2Net` (`common/network_v2.py`) against `V2Delta.predict_proba`:

```
max gap = 0.0e+00
```

The vocabulary of every layer beyond the first is `[literals, U, 1−U]`: the literals are
**fed back in** at every layer (§6 shows that this is decisive).

---

## 3. Training: invert the head only once

The article propagates a target backward, layer by layer, by Sanchez inversion of `equ`. We
propagate nothing. The head is inverted **once**, and each unit gets from it a system of
equations that it solves in closed form.

`max_i min(B_i, u_i) = y_n` splits into two halves that differ in nature:

| | applies to | nature |
|---|---|---|
| `≤ y_n` | **all** units | **ceiling**: universal, no credit needed |
| `≥ y_n` | **one** unit | **floor**: one unit must be named responsible |

This is the only decision in the whole algorithm. Rewritten in terms of weights
(`u ≥ y ⟺ mmp(A,ℓ) ≤ 1−y`), each unit inherits a **two-sided system**:

```
mmp(A_i , ℓ_n) ≤ 1 − y_n      n ∈ its cluster      floor
mmp(A_i , ℓ_n) ≥ 1 − y_n      for every n          ceiling
```

The floors push the weights down, the ceilings push them up.

### 3.1 The meet solves the first block

```
upper = min_{n ∈ cluster}  impl(ℓ_n , 1 − y_n)
```

This is Sanchez: the greatest `A` that meets all the floors; every valid candidate is `≤ upper`.

### 3.2 The fidelity test is the consistency test

The ceiling at `n` requires some `j` with `min(A_j, ℓ_nj) ≥ 1−y_n`, hence `upper_j ≥ 1−y_n`;
conversely, `A = upper` works. Hence

> **consistent system ⟺ ∀n: `u_upper(n) ≤ y_n`**

The test we were running by instinct is the consistency test of the system. When it fails, no
set of weights works, and the cause can be **named**: no allowed literal reaches `1−y_n` on `n`,
because specific members of the cluster have brought it down (`upper` is a meet).

**The flaw of V2 in one picture.** The meet takes an intersection. Two examples with no
requirement in common give the empty clause, and the unit turns on everywhere. On XOR, cluster
`{(1,0), (0,1)}`:

```
upper = (0,0,0,0)      u = (1,1,1,1)      ← also turns on for the two negatives
```

### 3.3 Relax or repair: the choice is computed

- **Repair**: remove the blockers identified in 3.2. Targeted, not a sweep.
- **Relax**: ask only for `y_n − Δ`; the unit is then capped at `1 − Δ`.

Relaxing is admissible only if this ceiling stays above what the unit must explain:

```
1 − Δ ≥ min y        ⟺        Δ ≤ 1 − min y
```

| | `min y` | bound on `Δ` | consequence |
|---|---|---|---|
| **binary** target | 1 | **0** | relaxing forbidden ⇒ **repair** |
| **graded** target | ≈ 0.7 | 0.3 | margin ⇒ **relax** |

Measured: XNOR, 100% relaxed and 0% repaired; MONK-1 and TTT, 0% and ~20%; BCW, real data,
mixes both. **No tuning at all**: the regime follows from the level of the targets.

### 3.4 Credit by Δ

The example goes to the unit **whose required relaxation it raises least**:

```
cand = min( A_i , impl(ℓ_n , 1−y_n) )        the clause i would have after absorbing n
cost = max_m ( u_cand(m) − y_m )⁺            its worst excess, over all examples
```

**This excess is Δ.** Let `E(Δ)` be the excess of the clause relaxed by `Δ`. `u(Δ)` decreases,
so `E` decreases; the identity increases; they cross at a single point, which is exactly
`Δ* = min{Δ : E(Δ) ≤ Δ}`, the Chebyshev Δ. It follows that `E(0) ≥ Δ*` and `E(0) = 0 ⟺ Δ* = 0`.

Check, 300 clusters drawn per dataset:

| | Spearman `E(0)` vs `Δ*` | `E(0) ≥ Δ*` | `E(0)=0 ⟺ Δ*=0` |
|---|---|---|---|
| MONK-1 · MONK-2 · TTT | **1.000** | yes | yes |
| XNOR | 0.548 | yes | yes |
| BCW | 0.609 | yes | yes |

The ordering is **exact on a binary target**, partial on a graded one; the upper bound and the
equivalence at zero hold everywhere.

**The criterion also limits itself**: a unit that has absorbed a lot has a small clause, so it
turns on often, so its excess is larger, and its cost rises. The anti-concentration mechanism was
not added: it follows from the measure. A credit by *clause shrinkage*, a syntactic measure, does
not have this property and left 27 units out of 32 empty on BCW.

### 3.5 The full loop

```
for each AND layer:
    5 epochs:
        1. cost matrix (P positives × W units)
        2. each positive → its K = 2 cheapest units
        3. each unit     → relax or repair
    vocabulary of the next layer = [literals, U, 1−U]
head: B = chebyshev(U, y)                      closed form
```

No target propagation: **every layer is covered against the same `y`**. This is what avoids the
homogenization wall of deep resolution.

A single object, `Δ`, governs the head, the repair and the credit.

### 3.6 The principle, in one sentence

The "four steps" are **a single principle applied in two places**:

> **Every max-min system is solved by Chebyshev. A `max` forces a choice: we take the one that
> minimizes `Δ`.**
>
> · the `max` of the head: *which unit answers for which positive* = the credit
> · the `max` inside the unit: *which examples to keep* = the repair

This is the only training described here. The variants tried around it (letting `y` enter at the
top only, making the hidden layer learn the error, cutting one branch off the repair rule,
replacing the credit with chance or geometry) are measured in `md/V2_CREDIT.md`, with the two
results that matter: the greedy scheme is *not* necessary but stays better by .011, and
**the credit alone accounts for the whole gap** (0.457 at random against 0.931).
The training methods abandoned earlier are in `md/PISTES_PASSE_ARRIERE.md`.

---

## 4. The switch `b`: seven regimes, everything else identical

Architecture `[2n, 32, 32, 1]`, 5 seeds. Preliminary check: the network rewritten without `equ`
(AND layer = `1 − mmp`, OR head = `mmp`) gives the same predictions as `b` fixed by position,
**gap `0.0e+00` on the 5 datasets**. "No switch" and "`b` by position" are the same object, so
the comparison is legitimate.

| regime of `b` | XNOR | MONK-1 | MONK-2 | TTT | BCW | **mean** | worst | med. `b` |
|---|---|---|---|---|---|---|---|---|
| **position** (0 in the AND layers, 1 at the head) = **no switch** | 0.995 | 1.000 | 0.824 | 0.933 | 0.901 | **0.931** | 0.824 | 0.00 |
| learned, binary grid `{0,1}`, Δ objective | 0.995 | 1.000 | 0.815 | **0.958** | 0.868 | 0.927 | 0.815 | **0.00** |
| learned, grid `[0, .2, .4, .6, .8, 1]`, Δ objective | 0.995 | 1.000 | 0.815 | **0.958** | 0.854 | 0.924 | 0.815 | **0.00** |
| rule of the article (`_step1_weights`) | 0.995 | 1.000 | 0.773 | 0.925 | 0.819 | 0.902 | 0.773 | 1.00 |
| random binary `{0,1}`, frozen | 0.995 | 1.000 | 0.773 | 0.925 | 0.819 | 0.902 | 0.773 | 1.00 |
| random `U[0,1]`, frozen | 0.133 | 0.991 | 0.699 | 0.877 | 0.886 | 0.717 | 0.133 | 0.54 |
| `b = 1/2` everywhere (dead zone of `equ`) | −0.001 | 0.514 | 0.685 | 0.355 | 0.667 | 0.444 | −0.001 | 0.50 |

Four readings, in order of importance:

**1. No regime beats fixed `b`.** The best competitor is at −0.004. The switch adds nothing.

**2. Left free, `b` chooses 0, and this is robust to initialization.** When `b` is learned in
the AND layers and at the head, from five different starting points (0, ½, 1, `U[0,1]`, `{0,1}`),
all the written units settle on `b = 0` and the head on `b = 1`. The alternation of AND then OR
is therefore discovered, not imposed: `(0, 0, 1)` is a fixed point of the learning.

The cost breaks down as follows (5 seeds): with the head `b` chosen on a validation set (20% of
the training set), it finds `1.0` again on the 5 datasets and the mean is 0.908; but training on
the same 80% with `b` fixed already gives 0.915. So **−0.016 is the validation hold-out, −0.007
is learning `b`.**

> Warning: selecting the head `b` on the training set does not work, and this had to be
> diagnosed. The mean-error criterion chooses `b = 0.8` on BCW (0.4235 against 0.4274 for
> `b = 1`), while the accuracy differs by 0.25. The reason is that `equ(·, 0.8)` has image
> `[0.2, 0.8]` and compresses the output, which pays off in L1 as soon as the error rate exceeds
> ~20%. The worst-case criterion does not help either: on a noisy dataset it saturates and
> chooses `b = 0`. Only a validation set settles it.

**3. The rule of the article is a no-op here.** It gives exactly the same figures as "random
binary, frozen", dataset by dataset. The explanation is measured: the rule decides only if a
single one of the two families `T(2)`/`T(4)` is possible, otherwise it keeps the current `b`.
Now, with the literals, `xmax = max_j ℓ_j ≥ 1/2` always, so both families are possible:

| | XNOR | MONK-1 | MONK-2 | TTT | BCW |
|---|---|---|---|---|---|
| fraction of the examples where both families are possible | 97.4% | **100%** | **100%** | **100%** | **100%** |

So the rule never changes `b`. **The literals disable the article's learning rule for `b`.**

> Warning: a first implementation always resolved "both possible" to `b = 1` and gave 0.441,
> that is, the constant predictor. It was an artifact of my code, not the rule of the article.
> Once fixed, it scores 0.902.

**4. The cost comes from continuous `b`, not binary `b`.** Random binary: 0.902.
Random continuous: 0.717, and most of the drop is on XNOR (from 0.995 to 0.133). At
`b = 1/2`, `equ(s, ½) ≡ ½`: the network is constant, as expected.

Conclusion. With `b ∈ {0,1}`, the switch is negation, and negation is what the literals already
provide. The switch is therefore **redundant, not wrong**: the claim of the article
("*a switch that allows the neuron to take the value or the opposite, to modelize non-monotone
function*") is correct in principle, but the literals take the role before it does.

### Why we keep it anyway

The specification, §E2: *"A single type of neuron. One formula for all the units of all the
layers. A sign or a constant **fixed by position** does not count as a second type of
neuron."*

With `b`, there is one formula and one constant per position, which complies. Without `b`, there
are two formulas (`1 − mmp` in the AND layers, `mmp` at the head), hence **two types of neuron**,
and E2 is violated. We would also lose the sentence on which the whole work rests: *the forward
pass is the article's, gap `0.0e+00`.*

**The switch does no computational work, it does compliance work.** For a strictly equal
function, we keep the article's formulation.

---

## 5. The literals: indispensable

Without them, a max-min network is **monotone**, and `b` does not make up for it.

| configuration | XNOR | MONK-1 | MONK-2 | TTT | BCW | **mean** |
|---|---|---|---|---|---|---|
| **with** literals, `[32,32]`, `b` by position | 0.995 | 1.000 | 0.824 | 0.933 | 0.901 | **0.931** |
| without literals, `[32]`, learned `b` | 0.249 | 1.000 | 0.778 | 0.896 | 0.667 | 0.718 |
| without literals, `[32,16,8]`, `b` by position | −0.035 | 1.000 | 0.838 | 0.877 | 0.392 | 0.614 |
| without literals, `[32,16]`, learned `b` | −0.090 | 0.514 | 0.685 | 0.355 | 0.667 | 0.426 |
| without literals, `[32,16,8]`, learned `b` | −0.001 | 0.514 | 0.685 | 0.355 | 0.667 | 0.444 |
| without literals, `[16,32,16]`, learned `b` | 0.000 | 0.514 | 0.685 | 0.355 | 0.667 | 0.444 |
| without literals, `[24,24,24,24]`, learned `b` | −0.005 | 0.514 | 0.685 | 0.355 | 0.667 | 0.443 |

Beyond one layer without literals, the scores freeze at `0.514 / 0.685 / 0.355 / 0.667` on
four different architectures: this is the **constant predictor**. Antitonicity check:
`signed=False` violates antitonicity by `0.0e+00` on the 5 datasets. This is an impossibility of
representation, not a training flaw, and width does not fix it.

**Feeding the literals back in at every layer is also necessary.** With literals but a "pure"
vocabulary (`V = U` only), `[32,16,8]` falls to 0.664, against 0.931 when they are fed back in.

---

## 6. Depth: two layers, then it saturates

| AND layers | 1 | **2** | 3 | 4 |
|---|---|---|---|---|
| mean | 0.916 | **0.931** | 0.931 | 0.931 |
| TTT | 0.904 | 0.933 | 0.933 | 0.942 |
| MONK-2 | 0.810 | 0.824 | 0.810 | 0.824 |

Decreasing sizes (`[32,16,8]`, `[16,32,16]`, `[24,24,24,24]`) bring nothing over
`[32,32]`: what matters is the number of layers, not their profile.

> Warning: **diagnosis D2 of the repository is wrong when the weights are solved.** It claimed
> that `b ~ U[0,1]` contracts the signal and makes the output constant with depth. Measured, with
> weights that are solved instead of drawn: the standard deviation of the activations stays at
> 0.17 to 0.31 up to 4 layers, and it is even *higher* with random `b` than with fixed `b`. The
> contraction was an effect of the random initialization of the weights, not of the neuron.
> Random `b` does cost 0.23, but for a different reason than the one that was written.

---

## 6bis. Pruning: free on the training set, and a gain on the test set

`V2Delta.fit` prunes by default (`prune=False` to skip it). Four passes, **a single, conservative
criterion**: *the prediction on the training set must not change*. No decision is taken on test
data, so the generalization gain is not a leak: it is regularization.

1. the units whose `B` is zero: they can never win the `max` of the head;
2. **the useless vetoes**, the bulk of it: 900 to 2300 literals removed per model;
3. the clauses that became identical after pruning;
4. the units that became superfluous.

10 seeds:

| dataset | units | literals/clause | test before | **test after** |
|---|---|---|---|---|
| XNOR | 32 → **4** | 12.5 → **1.0** | 0.993 | 0.993 |
| MONK-1 | 8 → **4** | 14.9 → **1.5** | 1.000 | 1.000 |
| MONK-2 | 32 → **14** | 42.2 → **4.9** | 0.838 | **0.907** |
| TTT | 30 → **8** | 32.9 → **2.0** | 0.935 | **0.993** |
| BCW | 32 → **19** | 45.5 → **3.6** | 0.902 | **0.918** |
| **mean** | | | **0.934** | **0.962** |

The removed vetoes were overfitting. Price: fitting takes twice as long
(from 2 to 4 s on MONK-1, from 18 to 35 s on TTT).

---

## 6ter. Interpretability: flattening the rules onto the input literals

Pruning alone is not enough: the rules stay in the form `u7 AND ¬u22`, opaque references to the
units of the hidden layer. `rules()` **flattens** them, distinguishing the two directions of a
veto:

| in the clause | what it requires | treatment |
|---|---|---|
| veto on `¬u_m` | that unit `m` **turns on** | **substitution**: an AND of ANDs flattens |
| veto on `u_m` | that it stays **off** | by De Morgan it is a disjunction: kept as an **exception** |

Hence the form `requirements UNLESS (…) OR (…)`, exact and readable. What it gives:

**MONK-1**: the true formula is `(a1=a2) OR (a5=1)`, that is four terms in one-hot encoding.
The model outputs exactly four, at every seed (standard deviation 0.000):

```
x0 AND x3   ·   x1 AND x4   ·   x2 AND x5   ·   x11
   a1=a2=1       a1=a2=2       a1=a2=3      a5=1
```

**MONK-2**: "exactly two attributes at 1". The rules write it the way a human would:
*two are on, unless a third one is on too.*

```
x0 AND x15 UNLESS (x11 AND x15) OR (x15 AND x3) OR (x15 AND x6) OR (x0 AND x8)
```

**TTT**: winning lines of tic-tac-toe, three literals each: `x2 AND x5 AND x8`,
`x11 AND x14 AND x17`.

---

## 7. The benchmark

10 seeds, 50/50 split, median ± standard deviation (`benchmark.py`, `md/RESULTATS_BANC.md`).

| dataset | **V2-Δ** | V2 minimal | Sugeno | V1 | V2 | CART |
|---|---|---|---|---|---|---|
| **XNOR** (R²) | **0.997** ±.002 | 0.996 | 0.997 | −1.213 | −0.437 | 0.964 |
| **MONK-1** | **1.000** ±.000 | 1.000 | 1.000 | 0.509 | 0.500 | 0.924 |
| **MONK-2** | **0.907** ±.041 | 0.850 | 0.683 | 0.317 | 0.317 | 0.812 |
| **TTT** | **0.998** ±.019 | 0.942 | 0.793 | 0.651 | 0.349 | 0.915 |
| **BCW** | **0.943** ±.016 | 0.918 | 0.879 | 0.344 | 0.355 | **0.943** |
| **mean** | **0.969** | 0.941 | 0.866 | | | 0.912 |

V2-Δ **equals or beats CART on the five datasets**: it ties on BCW (0.943), with a better
balanced accuracy (0.938 against 0.933). It beats the two networks of the articles everywhere,
by a wide margin.

It also comes out ahead of `V2Simple` (0.969 against 0.941), which is nevertheless outside the
specification (one unit created by each uncovered example, hence a width determined by the data)
and served as a reference ceiling. Complying with the specification costs nothing here: it is
pruning, enabled by default, that reversed the gap (§6bis).

---

## 8. Compliance with the specification

| | |
|---|---|
| **E1** declared architecture, independent of the data, random init | met: `[2n, 32, 32, 1]`, `rng.random` |
| **E2** a single type of neuron, weights in `[0,1]` | met: `equ(mmp(A,v), b)`, `b` a position constant |
| **E3** no enumeration | met: the support comes out of the weight values |
| **E4** readability | met: `rules()` gives the clauses in plain text |
| **E5** depth | met: 2 layers, measured gain |

---

## 9. Known limitations

- **BCW**: a tie with CART (0.943), and it is the only dataset where the network does not take
  the lead. Noisy real data remains the weak point; the "exceptions" scheme does better there
  (0.950, `V2_CREDIT.md`).
- **Cost**: the credit is `O(W·P·N·d)` per epoch and per layer. This is also where all the
  performance lies, so this cost is not negotiable as things stand. Pruning doubles the fitting
  time on top of that; it is enabled by default, `prune=False` disables it.
- The ordering between `E(0)` and `Δ*` is not exact on a graded target (Spearman 0.55 to 0.61).
  That this costs little is observed, not proven.
- **Redundancy**: `rules()` sometimes outputs two identical clauses; no subsumption pruning is
  applied at rule extraction.
- The regimes of `b` (§4) and the literals (§5) are measured at 5 seeds, and **before pruning
  became the default**: their reference is 0.931, not 0.969. The gaps carry the conclusions, not
  the levels. The benchmark of §7 and the depth of §6 are up to date.
- **Training cannot be simplified**: the two branches of the repair are each indispensable, on
  disjoint datasets (`md/V2_CREDIT.md` §2). What can be simplified is the exposition (§3.6).

---

## 10. To rerun

```bash
python benchmark.py --seeds 10 --out md/RESULTATS_BANC.md   # the benchmark
python necessite_v2.py                                       # necessity of each decision
python preuves_v2.py                                         # the two flaws of V2, demonstrated
python -m common.inversion_equ                               # the inversion of the equivalence
```

The scripts that produced §4, §5 and §6 were removed during cleanup and are not in this
repository.
