# Every measurement of the report, in 5-fold cross-validation

Produced by `experiments/cv_benchmark.py`: 5 folds, 5 model seeds (0 to 4).

**Protocol.** For each seed, the whole dataset is split into 5 folds (`StratifiedKFold` for classification, `KFold` on XNOR, whose target is continuous), with `shuffle=True` and `random_state` set to the seed. The folds are run in turn, the out-of-fold predictions are concatenated and one score is computed on the whole sample. The 5 scores obtained this way give the reported median and std. Each example is therefore predicted exactly once per seed, by a model that has never seen it.

**Feature construction.** The features are rebuilt in each fold, from the training fold alone. Only BCW has parameters to estimate: its 20/50/80 percentiles and its bounds are computed on the training folds, and the test fold is clipped to these bounds, then passed through the same functions (`common.data.fuzzify_train_test`). The other datasets have no parameter to estimate: indicators for MONK and TicTacToe, inputs already in [0,1] for XNOR. No test information enters the feature construction.

**Reading the cells.** `...` = not computed yet, `**error**` = failed cell (traceback at the end of the block). The file is rewritten after each cell.

**Computation.** The 5 × 5 (seed, fold) pairs of each cell are independent and computed in parallel inside the cell. The number of worker processes is the number of cores of the machine (`--jobs`). The out-of-fold predictions are put back in place by their indices, so the scores are those of the sequential computation, bit for bit. Block `timing` measures its own times sequentially. Quick mode is on (`--quick`): blocks `depth`, `settings`, `variants` and `switch` run on reduced grids, as each one says in its introduction; all the other blocks are those of a full run.

---

## The benchmark

*Block `benchmark`.* The models of the repository, in cross-validation. Median ± std of the out-of-fold scores, over the seeds. R² on the continuous target of XNOR, accuracy elsewhere, plus the balanced accuracy in parentheses on BCW, which is imbalanced.

| dataset | metric | V2-Δ | V1 (as published) | V2 (as published) | CART (default) |
|---|---|---|---|---|---|
| **XNOR** | R² | 0.998 ±0.000 | -1.093 ±0.419 | -0.492 ±0.278 | 0.982 ±0.005 |
| **MONK-1** | acc | 1.000 ±0.000 | 0.500 ±0.000 | 0.500 ±0.002 | 0.924 ±0.028 |
| **MONK-2** | acc | 0.995 ±0.002 | 0.329 ±0.000 | 0.329 ±0.000 | 0.910 ±0.026 |
| **TTT** | acc | 1.000 ±0.000 | 0.653 ±0.000 | 0.347 ±0.000 | 0.934 ±0.007 |
| **BCW** | acc | 0.924 ±0.002 (0.911 ±0.005) | 0.350 ±0.000 (0.500 ±0.000) | 0.350 ±0.000 (0.500 ±0.000) | 0.944 ±0.010 (0.934 ±0.012) |
| **mean** | R² and acc | **0.983** | **0.148** | **0.207** | **0.939** |
| **mean without XNOR** | acc | **0.980** | **0.458** | **0.381** | **0.928** |

---

## Paired comparison with CART

*Block `paired`.* Both models see exactly the same folds. The comparison is paired at the fold level (`seeds × folds` pairs instead of one pair per seed) and tested with the Wilcoxon signed-rank test, which does not assume that the differences are normal. The last column gives the spread of the number of rules after pruning.

| dataset | folds won | mean difference | Wilcoxon | p | rules |
|---|---|---|---|---|---|
| **XNOR** | 25 / 25 | +0.015 | 0.0 | <0.001 | 2 ±0.00 |
| **MONK-1** | 23 / 25 | +0.083 | 0.0 | <0.001 | 4 ±0.00 |
| **MONK-2** | 17 / 25 | +0.077 | 1.0 | <0.001 | 15 ±0.20 |
| **TTT** | 25 / 25 | +0.064 | 0.0 | <0.001 | 8 ±0.00 |
| **BCW** | 5 / 25 | -0.018 | 45.0 | 0.005 | 2 ±0.92 |

---

## Pruning

*Block `pruning`.* The same fit, read before and after `prune()`. The criterion only looks at the training fold; the score is measured out of fold.

| dataset | units | literals/clause | score before | score after |
|---|---|---|---|---|
| **XNOR** | 32 to **2** | 68.0 to **2.0** | 0.997 ±0.000 | **0.998 ±0.000** |
| **MONK-1** | 32 to **4** | 76.7 to **1.2** | 1.000 ±0.000 | **1.000 ±0.000** |
| **MONK-2** | 32 to **15** | 42.7 to **5.1** | 0.965 ±0.007 | **0.995 ±0.002** |
| **TTT** | 32 to **8** | 44.8 to **1.6** | 0.967 ±0.007 | **1.000 ±0.000** |
| **BCW** | 32 to **2** | 91.8 to **1.0** | 0.884 ±0.011 | **0.924 ±0.002** |
| **mean** |  |  | **0.963** | **0.983** |

---

## Computation cost

*Block `timing`.* Fit time only (no loading, no prediction), median per fold, in seconds. Taken from block `benchmark` when it has already been computed (it was then measured in parallel, under its `--jobs` setting), otherwise measured sequentially on the folds of seed 0, whatever the value of `--jobs`. One machine, one BLAS thread: read these as orders of magnitude.

| dataset | V2-Δ | V1 (as published) | V2 (as published) | CART (default) |
|---|---|---|---|---|
| **XNOR** | 166.81 | 4.15 | 20.85 | <0.01 |
| **MONK-1** | 23.42 | 2.45 | 29.79 | <0.01 |
| **MONK-2** | 42.41 | 2.33 | 29.67 | <0.01 |
| **TTT** | 227.42 | 8.46 | 139.31 | <0.01 |
| **BCW** | 221.52 | 5.78 | 91.24 | <0.01 |

---

## Sanchez versus Chebyshev at the head

*Block `head`.* The two solutions of the same system `U ∘ B = y`, on the activations actually learned: the AND layers are identical, only the way the head is solved changes. A dead unit is a unit whose certainty `B` is zero: it can never again win the `max` of the head.

| dataset | dead units (Sanchez) | Sanchez score | dead units (Chebyshev) | Chebyshev score |
|---|---|---|---|---|
| **XNOR** | 0 / 32 | -3.877 ±0.083 | 0 / 32 | **+0.997 ±0.000** |
| **MONK-1** | 24 / 32 | +1.000 ±0.000 | 24 / 32 | **+1.000 ±0.000** |
| **MONK-2** | 0 / 32 | +0.965 ±0.007 | 0 / 32 | **+0.965 ±0.007** |
| **TTT** | 5 / 32 | +0.967 ±0.007 | 5 / 32 | **+0.967 ±0.007** |
| **BCW** | 21 / 32 | +0.717 ±0.007 | 0 / 32 | **+0.884 ±0.011** |

---

## The literals

*Block `literals`.* Without the literals `[x, 1−x]` the network is exactly antitone, and width cannot change that. Each row is an architecture, with `b` set by position or learned.

| configuration | XNOR | MONK-1 | MONK-2 | TTT | BCW | mean |
|---|---|---|---|---|---|---|
| **with** literals, `[32,32]`, `b` by position | +0.997 | +1.000 | +0.965 | +0.967 | +0.880 | **0.962** |
| without literals, `[32]`, `b` learned | +0.224 | +0.995 | +0.868 | +0.966 | +0.654 | **0.742** |
| without literals, `[32,16,8]`, `b` by position | +0.556 | +1.000 | +0.785 | +0.850 | +0.792 | **0.797** |
| without literals, `[32,16]`, `b` learned | +0.254 | +1.000 | +0.873 | +0.965 | +0.786 | **0.775** |
| without literals, `[32,16,8]`, `b` learned | -0.450 | +1.000 | +0.780 | +0.809 | +0.763 | **0.580** |
| without literals, `[16,32,16]`, `b` learned | +0.264 | +1.000 | +0.903 | +0.967 | +0.656 | **0.758** |
| without literals, `[24,24,24,24]`, `b` learned | +0.290 | +1.000 | +0.933 | +0.980 | +0.663 | **0.773** |

---

## Consistency of the head system

*Block `consistency`.* `Δ` is the residual of the best Chebyshev approximation: `Δ = 0` means a consistent system, and in that case the two solutions coincide. The last column removes the most violated example, one at a time, until the system is consistent; `≥` means that the 25% ceiling was reached before it became consistent.

| dataset | Δ (Chebyshev) | violated equations | dead units (Sanchez) | examples to remove |
|---|---|---|---|---|
| **XNOR** | **0.050** | 800 / 800 | 0 / 32 | ≥ 25.0% |
| **MONK-1** | **0.000** | 0 / 346 | 24 / 32 | 0.0% |
| **MONK-2** | **0.000** | 0 / 346 | 0 / 32 | 0.0% |
| **TTT** | **0.000** | 0 / 766 | 5 / 32 | 0.0% |
| **BCW** | **1.000** | 196 / 546 | 21 / 32 | ≥ 24.9% |

---

## The target of the hidden layers

*Block `targets`.* Three ways of telling a hidden layer what it must do, everything else held fixed. The two alternatives are rebuilt (`experiments/variants.py`): their original code had been removed from the repository.

| variant | XNOR | MONK-1 | MONK-2 | TTT | BCW | mean |
|---|---|---|---|---|---|---|
| **`y` at every layer** *(retained)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| demands of the layer above | 0.998 | 1.000 | 0.995 | 1.000 | 0.919 | **0.982** |
| error of the rule above | 0.998 | 1.000 | 0.972 | 1.000 | 0.922 | **0.978** |

---

## The seven regimes of the switch

*Block `switch`.* Architecture `[2n, 32, 32, 1]`, everything else identical; only the origin of `b` changes. Computed in quick mode (`--quick`): 2 seeds (0 to 1) instead of 5, all rows kept (the conclusion rests on the gap between rows) and 5 folds, unchanged. These cells carry the suffix `|g2` in the store, so they never mix with those of a full run.

| regime of `b` | XNOR | MONK-1 | MONK-2 | TTT | BCW | mean | median `b` |
|---|---|---|---|---|---|---|---|
| **position** (0 at the AND layers, 1 at the head) = no switch | +0.997 | +1.000 | +0.962 | +0.973 | +0.888 | **0.964** | 0.00 |
| learned, binary grid `{0,1}`, Δ objective | +0.996 | +1.000 | +0.931 | +0.971 | +0.846 | **0.949** | 0.00 |
| learned, grid `[0, .2, .4, .6, .8, 1]`, Δ objective | +0.996 | +1.000 | +0.931 | +0.971 | +0.838 | **0.947** | 0.00 |
| rule from the paper (`_step1_weights`) | +0.980 | +1.000 | +0.887 | +0.948 | +0.794 | **0.922** | 1.00 |
| random binary `{0,1}`, frozen | +0.983 | +1.000 | +0.887 | +0.948 | +0.794 | **0.922** | 1.00 |
| random `U[0,1]`, frozen | +0.070 | +1.000 | +0.863 | +0.938 | +0.811 | **0.737** | 0.54 |
| `b = 1/2` everywhere (dead zone of `equ`) | -0.005 | +0.500 | +0.671 | +0.347 | +0.650 | **0.433** | 0.50 |

---

## Depth

*Block `depth`.* From 1 to 5 AND layers of 32 units, with pruning, so that the depths are compared under the same protocol. Computed in quick mode (`--quick`): depths 1, 2, 3 instead of 1 to 5; 5 seeds and 5 folds, unchanged. The cells kept are those of a full run, bit for bit.

| variant | XNOR | MONK-1 | MONK-2 | TTT | BCW | mean |
|---|---|---|---|---|---|---|
| 1 AND layer(s) | 0.997 | 1.000 | 0.972 | 1.000 | 0.921 | **0.978** |
| 2 AND layer(s) *(retained)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| 3 AND layer(s) | 0.998 | 1.000 | 0.995 | 1.000 | 0.919 | **0.983** |

---

## Six ways of training the same network

*Block `variants`.* The base is identical: same architecture, same neuron, same Chebyshev head, same literals. Only the way the units learn changes. Measured without pruning. The five controls are rebuilt in `experiments/variants.py`. Computed in quick mode (`--quick`): 2 seeds (0 to 1) instead of 5, all rows kept (the conclusion rests on the gap between rows) and 5 folds, unchanged. These cells carry the suffix `|g2` in the store, so they never mix with those of a full run.

| variant | XNOR | MONK-1 | MONK-2 | TTT | BCW | mean |
|---|---|---|---|---|---|---|
| **random** AND layers, nothing learned | -0.947 | +0.500 | +0.671 | +0.347 | +0.650 | **0.244** |
| the same, width 128 | -1.710 | +0.500 | +0.671 | +0.347 | +0.650 | **0.091** |
| credit **drawn at random** | +0.502 | +0.913 | +0.698 | +0.654 | +0.840 | **0.721** |
| **geometric** credit (anchors drawn at random) | +0.998 | +0.750 | +0.672 | +0.373 | +0.884 | **0.735** |
| **max-min perceptron** (exact open/close, no `β`) | -0.007 | +0.509 | +0.671 | +0.559 | +0.772 | **0.501** |
| **Δ credit** | +0.997 | +1.000 | +0.962 | +0.973 | +0.889 | **0.964** |

---

## Sweep of the four settings

*Block `settings`.* One axis at a time, everything else unchanged. The four values are declared before the experiment; this sweep checks afterwards that they are not arbitrary. Computed in quick mode (`--quick`) with three values per axis, the smallest, the retained one and the largest (`K` ∈ 1, 2, 4; `E` ∈ 1, 5, 8; `D` ∈ 1, 2, 5; `W` ∈ 8, 32, 64), instead of the full grid; 5 seeds and 5 folds, unchanged.

| setting | XNOR | MONK-1 | MONK-2 | TTT | BCW | mean |
|---|---|---|---|---|---|---|
| units credited per example (`K`) = 1 | 0.998 | 1.000 | 1.000 | 1.000 | 0.936 | **0.987** |
| units credited per example (`K`) = **2** *(retained)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| units credited per example (`K`) = 4 | 0.998 | 1.000 | 0.933 | 1.000 | 0.921 | **0.970** |
| epochs = 1 | 0.229 | 1.000 | 0.752 | 0.895 | 0.921 | **0.759** |
| epochs = **5** *(retained)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| epochs = 8 | 0.998 | 1.000 | 0.995 | 1.000 | 0.922 | **0.983** |
| AND layers = 1 | 0.997 | 1.000 | 0.972 | 1.000 | 0.921 | **0.978** |
| AND layers = **2** *(retained)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| AND layers = 5 | 0.998 | 1.000 | 0.995 | 1.000 | 0.927 | **0.984** |
| width (ceiling on the number of units) = 8 | 0.989 | 1.000 | 0.778 | 0.809 | 0.924 | **0.900** |
| width (ceiling on the number of units) = **32** *(retained)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| width (ceiling on the number of units) = 64 | 0.998 | 1.000 | 0.988 | 1.000 | 0.939 | **0.985** |

---

## The learned rules

*Block `rules`.* Output of the rule extraction on the training fold, seed 0, first fold, after pruning. The coverage of a rule is the number of examples it explains, its precision the share of positives among them. The fidelity must be 1.000: the rule extraction is an identity, not an approximation.


**MONK-1**: 4 rules, fidelity of the rule extraction 1.000 (train) and 1.000 (test fold), fold score 1.000

| coverage | precision | B | rule |
|---|---|---|---|
| 85 | 1.00 | 1.00 | `a5_1` |
| 41 | 1.00 | 1.00 | `a1_2 AND a2_2` |
| 39 | 1.00 | 1.00 | `a1_3 AND a2_3` |
| 33 | 1.00 | 1.00 | `a1_1 AND a2_1` |

**MONK-2**: 14 rules, fidelity of the rule extraction 1.000 (train) and 1.000 (test fold), fold score 0.977

| coverage | precision | B | rule |
|---|---|---|---|
| 16 | 1.00 | 1.00 | `(a3_1 AND a6_1) AND (¬a1_1 OR ¬a3_1) AND (¬a2_1 OR ¬a6_1) AND (¬a3_1 OR ¬a5_1) AND (¬a4_1 OR ¬a6_1)` |
| 10 | 1.00 | 1.00 | `(a3_1 AND a4_1) AND (¬a1_1 OR ¬a4_1) AND (¬a2_1 OR ¬a4_1) AND (¬a3_1 OR ¬a5_1) AND (¬a3_1 OR ¬a6_1)` |
| 10 | 1.00 | 1.00 | `(a2_1 AND a6_1) AND (¬a1_1 OR ¬a2_1) AND (¬a2_1 OR ¬a4_1) AND (¬a2_1 OR ¬a5_1) AND (¬a3_1 OR ¬a6_1)` |
| 9 | 1.00 | 1.00 | `(a1_1 AND a3_1) AND (¬a1_1 OR ¬a2_1) AND (¬a1_1 OR ¬a4_1) AND (¬a3_1 OR ¬a5_1) AND (¬a3_1 OR ¬a6_1)` |
| 9 | 1.00 | 1.00 | `(a4_1 AND a6_1) AND (¬a1_1 OR ¬a4_1) AND (¬a2_1 OR ¬a4_1) AND (¬a3_1 OR ¬a6_1) AND (¬a5_1 OR ¬a6_1)` |
| 9 | 1.00 | 1.00 | `(a1_1 AND a6_1) AND (¬a1_1 OR ¬a2_1) AND (¬a1_1 OR ¬a3_1) AND (¬a1_1 OR ¬a4_1) AND (¬a5_1 OR ¬a6_1)` |
| 8 | 1.00 | 1.00 | `(a3_1 AND a5_1) AND (¬a1_1 OR ¬a3_1) AND (¬a2_1 OR ¬a3_1) AND (¬a3_1 OR ¬a4_1) AND (¬a3_1 OR ¬a6_1)` |
| 8 | 1.00 | 1.00 | `(a5_1 AND a6_1) AND (¬a1_1 OR ¬a5_1) AND (¬a2_1 OR ¬a5_1) AND (¬a3_1 OR ¬a6_1) AND (¬a4_1 OR ¬a6_1)` |
| 7 | 1.00 | 1.00 | `(a2_1 AND a3_1) AND (¬a1_1 OR ¬a2_1) AND (¬a3_1 OR ¬a4_1) AND (¬a3_1 OR ¬a5_1) AND (¬a3_1 OR ¬a6_1)` |
| 6 | 1.00 | 1.00 | `(a1_1 AND a2_1) AND (¬a1_1 OR ¬a3_1) AND (¬a1_1 OR ¬a4_1) AND (¬a2_1 OR ¬a5_1) AND (¬a2_1 OR ¬a6_1)` |
| 6 | 1.00 | 1.00 | `(a1_1 AND a4_1) AND a6_2 AND (¬a1_1 OR ¬a2_1) AND (¬a1_1 OR ¬a5_1) AND (¬a3_1 OR ¬a4_1)` |
| 6 | 1.00 | 1.00 | `(a2_1 AND a4_1) AND (¬a1_1 OR ¬a4_1) AND (¬a2_1 OR ¬a5_1) AND (¬a2_1 OR ¬a6_1) AND (¬a3_1 OR ¬a4_1)` |
| 4 | 1.00 | 1.00 | `(a1_1 AND a5_1) AND (¬a1_1 OR ¬a2_1) AND (¬a1_1 OR ¬a3_1) AND (¬a1_1 OR ¬a4_1) AND (¬a5_1 OR ¬a6_1)` |
| 3 | 1.00 | 1.00 | `(a4_1 AND a5_1) AND (¬a1_1 OR ¬a4_1) AND (¬a2_1 OR ¬a5_1) AND (¬a3_1 OR ¬a4_1) AND (¬a5_1 OR ¬a6_1)` |

**TTT**: 8 rules, fidelity of the rule extraction 1.000 (train) and 1.000 (test fold), fold score 1.000

| coverage | precision | B | rule |
|---|---|---|---|
| 174 | 1.00 | 1.00 | `¬bottom-left-square_o AND ¬middle-middle-square_o AND ¬top-right-square_o` |
| 165 | 1.00 | 1.00 | `¬bottom-right-square_o AND (¬middle-middle-square_o AND ¬top-left-square_o)` |
| 66 | 1.00 | 1.00 | `middle-left-square_x AND (middle-middle-square_x AND middle-right-square_x)` |
| 64 | 1.00 | 1.00 | `bottom-left-square_x AND bottom-middle-square_x AND bottom-right-square_x` |
| 63 | 1.00 | 1.00 | `top-left-square_x AND top-middle-square_x AND top-right-square_x` |
| 63 | 1.00 | 1.00 | `(bottom-right-square_x AND top-right-square_x) AND middle-right-square_x` |
| 61 | 1.00 | 1.00 | `bottom-left-square_x AND middle-left-square_x AND top-left-square_x` |
| 61 | 1.00 | 1.00 | `bottom-middle-square_x AND (middle-middle-square_x AND top-middle-square_x)` |

---

## What fuzzification costs

*Block `fuzzification`.* Six encodings of the nine features of BCW, all estimated on the training fold alone. The column "non-isolable positives" is the share of positive examples that no exact clause separates from all the negatives. The last column compares each encoding with the default encoding, fold by fold.

Encoding check: largest gap between `degrees(3, p20/p50/p80)` and `fuzzify_train_test` = **0.0e+00** (expected 0).

| BCW encoding | acc | balanced acc | non-isolable positives | rules × literals | folds won vs default |
|---|---|---|---|---|---|
| 3 degrees, extreme quantiles | 0.949 ±0.004 | 0.939 ±0.007 | 100.0% | 3 × 1.0 | 19 / 25, p = <0.001 |
| 3 degrees, `p20/p50/p80` *(repository default)* | 0.924 ±0.002 | 0.911 ±0.005 | 90.6% | 2 × 1.0 | *(reference)* |
| 5 degrees | 0.921 ±0.007 | 0.913 ±0.007 | 55.0% | 4 × 1.0 | 11 / 25, p = 0.614 |
| 7 degrees | 0.928 ±0.006 | 0.918 ±0.008 | 24.6% | 7 × 1.2 | 11 / 25, p = 0.676 |
| 9 degrees | 0.943 ±0.008 | 0.936 ±0.012 | 7.9% | 11 × 1.8 | 17 / 25, p = 0.004 |
| raw features (min-max of the training fold) | 0.949 ±0.002 | 0.937 ±0.002 | 100.0% | 2 × 1.0 | 23 / 25, p = <0.001 |

---

## Six real datasets

*Block `real`.* V2-Δ with no per-dataset tuning, against CART with the scikit-learn defaults and CART whose depth is chosen by cross-validation on the training fold. "V2-Δ (ratchet)" is the same fit pruned with `criterion="ratchet"`. Numerical features are encoded in three degrees (percentiles 20/50/80 of the training fold), categorical features as indicators; CART receives the raw features. Accuracy, median ± std over the seeds, with the median balanced accuracy in parentheses.

| dataset | rows × features | positives | V2-Δ | V2-Δ (ratchet) | CART (default) | CART (CV depth) |
|---|---|---|---|---|---|---|
| **BCW** | 683 × 9 | 35% | 0.924 ±0.002 (0.911) | 0.947 ±0.004 (0.947) | 0.944 ±0.010 (0.934) | 0.946 ±0.006 (0.942) |
| **Heart** | 297 × 22 | 46% | 0.761 ±0.017 (0.763) | 0.754 ±0.017 (0.754) | 0.734 ±0.004 (0.731) | 0.771 ±0.018 (0.767) |
| **German** | 1000 × 61 | 30% | 0.638 ±0.014 (0.623) | 0.640 ±0.013 (0.621) | 0.681 ±0.004 (0.620) | 0.697 ±0.010 (0.596) |
| **Ionosphere** | 351 × 34 | 64% | 0.821 ±0.010 (0.781) | 0.821 ±0.007 (0.774) | 0.886 ±0.006 (0.878) | 0.886 ±0.006 (0.870) |
| **Blood** | 748 × 4 | 24% | 0.762 ±0.001 (0.500) | 0.762 ±0.001 (0.500) | 0.717 ±0.012 (0.594) | 0.763 ±0.006 (0.606) |
| **Wine** | 1599 × 11 | 53% | 0.566 ±0.015 (0.543) | 0.707 ±0.011 (0.710) | 0.759 ±0.007 (0.757) | 0.753 ±0.011 (0.750) |
| **mean** |  |  | **0.745** | **0.772** | **0.787** | **0.803** |

---
