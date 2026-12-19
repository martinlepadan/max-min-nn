# Pruning and rule extraction

> **Note (December 2026).** Design note written during the internship, left as it was. The paths it cites predate the restructuring of the repository: `benchmark.py` became `experiments/split_benchmark.py`, `cv_benchmark.py` became `experiments/cv_benchmark.py`, `piste_profondeur.py` became `experiments/free_switch.py`. Its figures use a 50/50 split; those of the report, in cross-validation, are in `results/CV_BENCHMARK.md`.

`models/v2/credit_delta.py` · `m.prune(X)` · `m.rules(alpha)` · `m.coverage(X, y)` · `m.rule_fidelity(X)`

The model comes out of the meet with clauses of 12 to 46 literals, many of which refer to units of
the hidden layer. This document describes how we get from there to short, exact and verified
rules, and why each step is necessary.

---

## 1. The starting point, measured

Before any processing, seed 0:

| dataset | units with `B > 0` | distinct clauses | literals/clause | duplicates |
|---|---|---|---|---|
| XNOR | 32/32 | 16 | 11.3 | 16 |
| MONK-1 | 8/32 | 7 | 13.6 | 1 |
| MONK-2 | 32/32 | 22 | 42.2 | 10 |
| TTT | 31/32 | 31 | 31.4 | 0 |
| BCW | 32/32 | 22 | 42.6 | 10 |

MONK-1 is `(a1=a2) OR (a5=1)`, with **two literals per term**. We produce 13.6, with duplicates
and unreadable terms such as `¬u7 AND ¬u11 AND u2`. There are two separate problems: the clauses are
too long (pruning) and they are written in the wrong vocabulary (rule extraction).

---

## 2. Pruning: `m.prune(X)`

Four passes, with a single criterion, and a conservative one: *the prediction on the training set
must not change*. No decision is made on test data.

1. **units with `B = 0`**: they can never win the `max` of the head;
2. **useless vetoes**: most of the work, 900 to 2300 literals removed per model;
3. **clauses that have become identical**: pruning makes clauses that were distinct at the start
   converge;
4. **units that have become superfluous**.

10 seeds:

| dataset | units | literals/clause | test before | **test after** |
|---|---|---|---|---|
| XNOR | 32 → **4** | 12.5 → **1.0** | 0.993 | 0.993 |
| MONK-1 | 8 → **4** | 14.9 → **1.5** | 1.000 | 1.000 |
| MONK-2 | 32 → **14** | 42.2 → **4.9** | 0.838 | **0.907** |
| TTT | 30 → **8** | 32.9 → **2.0** | 0.935 | **0.993** |
| BCW | 32 → **19** | 45.5 → **3.6** | 0.902 | **0.918** |
| **mean** | | | **0.934** | **0.962** |

**Pruning gains 0.028 on test although it only looks at the training set.** The removed vetoes
were overfitting: they told training examples apart without carrying any structure. This gain is
what puts the model ahead of `V2Simple` (0.962 against 0.941).

The price: fitting takes twice as long (from 2 to 4 s on MONK-1, from 18 to 35 s on TTT). It is on
by default; `prune=False` turns it off.

### 2.1 The two criteria, in plain terms

Both do the same thing: we remove one requirement from a rule and ask *can I afford this?* The
whole difference lies in what that question means.

**`exact`: "I do not want to change anything at all".** It removes a requirement only if the model
returns exactly the same values as before, on every training example. A veto that moves the output
from 0.10 to 0.30 on a single example is kept, even if the answer does not change.

**`score train`: "I do not want to make more mistakes".** It lets the values move; what counts is
the number of correct answers on the training set. If the removal shifts the figures without
adding one more error, we do it.

This is why the two bite so differently. Most vetoes do something, but something invisible: they
move the output without changing any answer. On TTT, out of 120 removals drawn at random, **only 7 change
an answer**. `exact` keeps everything that moves a figure; `score` refuses only those 7.

### 2.2 The fast pass: what can be proved instead of tested

The activation depends only on the maximum:

```
u_i = 1 − max_j min(A_ij , ℓ_j)
```

Each veto produces a strength `min(A_ij, ℓ_j)` and only the largest one counts; the others are
dominated, hence invisible. A veto that stays **below the maximum everywhere** can therefore be
removed without any test, and this can be proved. One matrix, one `min`, one `max`:

```python
S = np.minimum(A[i][None, :], V)
liant = (S >= S.max(axis=1, keepdims=True) - eps).any(axis=0)
A[i, (A[i] > 0) & ~liant] = 0            # all at once
```

The **grouped** removal is valid because, on each example, the maximum is still attained by a veto
that is kept: the property composes.

> **The mistake to avoid.** My first version required a veto to win strictly in order to be
> declared binding. But when two vetoes are tied at the maximum, neither of them wins: I removed
> both and the maximum collapsed. MONK-1 fell to 0.509 with a single rule.
> *A criterion that is valid for removing one element is not valid for removing a set of them.*

**It only bites on graded data**, and this is structural:

| dataset | vetoes removed for free | speed-up |
|---|---|---|
| MONK-1 | 637 | **×3.2** |
| BCW | 921 | ×1.4 |
| MONK-2 | **0** | ×1.0 |
| TTT | **0** | ×1.0 |

On MONK-2 and TTT the literals are one-hot and the weights are 0 or 1: `min(A_ij, ℓ_nj)` is only
ever 0 or 1, and every veto at 1 attains the max on the example where its literal is 1. None is
ever dominated.

**And the loop is still needed.** The fast pass only knows `u_i`. Yet a veto can change `u_i`
without changing the output of the network, because the `max` of the head or the next layer masks
it. Those vetoes can be removed, and only a full forward pass reveals it. The fast pass does the
obvious work for free; the loop does the non-local work, and that part cannot be reduced.

*(Measured side effect: on BCW, starting from a matrix that is already sparser leads the greedy
procedure, which depends on the order, to another optimum. Both preserve the training set; they
differ elsewhere.)*

### 2.3 Why a pruning that is "free on the training set" gains on test

`exact` preserves the model **only on the training points**. Elsewhere the function changes, and
that is exactly where the gain occurs:

> A rule with fewer requirements applies to more cases. On the data seen, nothing moves, by
> construction. On new data, the more general rule catches what the overly specific rule missed.

The removed vetoes only served to tell training examples apart from one another. That is the
definition of overfitting.

### 2.4 The variants, measured (5 seeds)

| variant | XNOR | MONK-1 | MONK-2 | TTT | BCW | **mean** | **rules** |
|---|---|---|---|---|---|---|---|
| **`score train`** *(default)* | **.998** | 1.000 | .912 | .996 | **.936** | **.968** | **4** |
| `exact`, without fast pass | .995 | 1.000 | .912 | .996 | .915 | .964 | 8 |
| `exact` + fast pass | .995 | 1.000 | .912 | .996 | .906 | .962 | 8 |
| `exact` + support ≥ 3 | .997 | 1.000 | .898 | .973 | .909 | .956 | 9 |
| `exact` + support ≥ 10 | .997 | 1.000 | **.750** | .973 | .889 | .922 | 4 |

**`score train` is better everywhere and gives half as many rules.** It is the default.

> Warning: two successive corrections on this row. (1) I first concluded that it "brought
> nothing", from MONK-2 alone. (2) Then its criterion turned out to be wrong in regression: it
> thresholded at 0.5 even on a continuous target, so it measured the wrong objective on XNOR. Once
> corrected (R² in regression, accuracy in classification), XNOR goes from .996 to **.998** and
> the variant becomes the best. The initial conclusion was wrong twice over.

**The fast pass costs .002**, entirely on BCW (.906 against .915): by making the matrix sparser
before the greedy procedure, it leads it to another local optimum, slightly worse. It remains available
(`quick=True`) when time matters most (×3.2 on MONK-1), but it is not the default.

**The support thresholds are of no use**: at 3 the effect is neutral, at 10 it destroys MONK-2
(from .898 to .750). Its low-coverage rules are not noise: they are the rare terms of "exactly
two".

> **There is no monotonicity.** I wanted to explain these criteria by saying that removing a veto
> can only make the output go *up*. That is true within one layer, and false as soon as there is
> depth: the vocabulary of layer 2 contains `1−U`, so a unit that vetoes on `u_m` sees its
> activation go down when `u_m` goes up. Measured: over 120 removals, the output goes down at
> least once on TTT and on BCW.

---

## 3. Rule extraction: why pruning is not enough

After pruning, MONK-1 gives four rules, and they are unreadable:

```
u7   ·   x11   ·   u22   ·   u31
```

`u7`, `u22`, `u31` refer to units of layer 1, which are themselves clauses. They have to be
**flattened** onto the input literals. There are two cases, and they are not symmetric:

| in the clause | what it imposes | treatment |
|---|---|---|
| veto on `¬u_m` | unit `m` must **fire** | a unit is a conjunction, so **AND of ANDs: substitute** |
| veto on `u_m` | it must stay **off** | by De Morgan it is a **disjunction**, it does not flatten |

Hence rules in the form of an AND/OR tree over the input literals. MONK-1 becomes:

```
x0 AND x3   ·   x1 AND x4   ·   x2 AND x5   ·   x11
   a1=a2=1       a1=a2=2       a1=a2=3      a5=1
```

**Exactly the four terms of the true formula**, for every seed (standard deviation 0.000).

---

## 4. The α-cut: the correct extraction, and the trap

In Gödel algebra, the natural way to read the model is by **α-cuts**: at level `α`, the model is
exactly a crisp formula. Two predicates, mutually recursive and dual:

```
u_m ≥ α      ⟺   ∀j such that A_mj > 1−α:  v_j ≤ 1−α        a conjunction
u_m ≤ 1−α    ⟺   ∃j such that A_mj ≥ α  and  v_j ≥ α        a disjunction
```

where `v_j` is an input literal, a `u_p` (which recurses on the second predicate) or a `1−u_p`
(which recurses on the first).

> **The trap.** The two thresholds are different (`> 1−α` against `≥ α`, `≤ 1−α` against `≥ α`)
> and they coincide only at α = 1/2. A first version used the same threshold on both sides. It
> gave a fidelity of 1.000 at α = 0.5, and of 0.362 elsewhere. The bug was invisible at the level
> one looks at by default.

The family is nested: the higher `α`, the stricter the conditions. On BCW, a conjunct
`(x20 AND x26)` appears only from `α = 0.7` upward: it counts only above that level of certainty.
This is what the "ceilings" of a single-threshold extraction were hiding.

---

## 5. The fidelity check: `m.rule_fidelity(X)`

**An explanation that is not checked is a paraphrase.** We re-evaluate the rules as they are read,
in crisp logic, and compare with the decisions of the model.

| dataset | α=0.3 | α=0.5 | α=0.7 | α=0.9 |
|---|---|---|---|---|
| XNOR · MONK-1 · MONK-2 · TTT · BCW | **1.000** | **1.000** | **1.000** | **1.000** |

This is an **identity**, not an approximation: the extracted rules *are* the model. And the check
paid off immediately. It is what revealed the trap of §4. Without it, we would have published
rules that are wrong on two thirds of the BCW examples (fidelity 0.334) while believing we were
explaining the model.

---

## 6. Coverage and precision: `m.coverage(X, y)`

A readable rule is not yet a reliable rule. For each one: how many examples it covers, and what
share of them are positive. MONK-1:

| coverage | precision | rule |
|---|---|---|
| 49 | 1.00 | `x11` |
| 26 | 1.00 | `x1 AND x4` |
| 25 | 1.00 | `x0 AND x3` |
| 24 | 1.00 | `x2 AND x5` |

Sorted by coverage, not by `B`, which is 1.00 for almost all the rules and therefore
discriminates nothing.

---

## 7. The result, dataset by dataset

**MONK-1**: `(a1=a2) OR (a5=1)`. The model outputs exactly the four terms, precision 1.00.

**MONK-2**: "exactly two attributes at 1". The rules write it the way a logician would, *this pair
is on, and no third one joins it*:

```
(a3_1 AND a6_1) AND (¬a1_1 OR ¬a6_1) AND (¬a2_1 OR ¬a3_1) AND (¬a3_1 OR ¬a5_1) AND (¬a4_1 OR ¬a6_1)
        coverage 19 · precision 1.00
```

**TTT**: the eight winning lines of tic-tac-toe:

```
top-left_x AND top-middle_x AND top-right_x             top row
middle-left_x AND middle-middle_x AND middle-right_x    middle row
bottom-middle_x AND bottom-right_x UNLESS …             bottom row
bottom-left_x AND middle-left_x AND top-left_x          left column
bottom-middle_x AND middle-middle_x AND top-middle_x    middle column
bottom-right_x AND middle-right_x AND top-right_x       right column
¬bottom-right_o AND ¬middle-middle_o AND ¬top-left_o    diagonal
¬bottom-left_o AND ¬middle-middle_o AND ¬top-right_o    anti-diagonal
```

The **diagonals come out in negative form**: "no `o` on the line" rather than "three `x`". This is
a broader characterization, correct on this dataset because a square is `x`, `o` or empty. The
model found the cheapest formulation, not the most canonical one.

---

## 8. Known limitations

- Pruning **doubles the fitting time**, and it costs `O(number of hard vetoes)` forward passes.
- The rules are displayed with the indices `x0, x11…` if no feature names are given;
  `benchmark.py` passes the real names when the model sees the same columns as the original
  dataset. That is not the case for BCW, whose 9 features are fuzzified into 27.
- The "score train" pruning criterion and the support threshold bring no measured gain; the exact
  criterion remains the default.
- Fidelity is checked on the five datasets of the benchmark and four levels of α, not beyond.
