# max-min-nn

Learning fuzzy logic rules with a neural network, without gradient descent.

Code from my second-year engineering school internship, and from the report that came out of
it, *Modélisation de formules logiques floues à l'aide de réseaux de neurones* (modelling
fuzzy logic formulas with neural networks).

The network works in Gödel's max-min algebra on `[0, 1]`: `AND = min`, `OR = max`,
`NOT x = 1 - x`. A neuron is an if-then rule, so a trained network can be printed as a list
of rules. `min` and `max` have no useful gradient, so there is no gradient descent anywhere
in this repository: training is done by solving systems of max-min equations.

The starting point is the max-min network of the literature (Sanchez 1976; Baaj, Bloch, Rico
and Strauss, FuzzIEEE 2025 for V1 and IPMU for V2) and its switch neuron:

```
z_i = equ( max_j min(a_ij, z_j), b_i )        equ(u, v) = max(min(u, v), min(1 - u, 1 - v))
```

As published, V1 and V2 do not learn on my five datasets. I spent the internship working out
why, and ended up with V2-Δ. It keeps the neuron and the forward pass, and replaces the
training with one built on Sanchez's theorem.

## The model: V2-Δ

The code is in `models/v2/credit_delta.py`. The architecture is `[2n, 32, 32, 1]` with the
switches fixed by position, `b = (0, 0, 1)`: two AND layers and an OR head.

- The literals `[x, 1 - x]` are given at the input and fed again to every layer.
- Every layer learns against the target `y`. Each positive example is handed to the `K = 2`
  units for which it costs the least. Each unit then solves its own system with Sanchez's
  greatest solution (the `min` of the per-equation solutions). If that solution fires on
  examples it should not, the unit relaxes it with a Chebyshev approximation or drops the
  examples that block it.
- The head is solved by Chebyshev approximation.
- Pruning, in four passes, brings the 32 units down to between 2 and 15 depending on the
  dataset.
- Rule extraction is exact: evaluating the printed rules gives back the decisions of the
  model (fidelity 1.000).

There is no per-dataset tuning. The four settings are declared once and used everywhere.

## Results

Five-fold cross-validation repeated over 5 seeds. Each cell is the median over the seeds,
plus or minus the standard deviation. The full tables are in `results/CV_BENCHMARK.md`
(tables 3 and 4 of the report).

| dataset | metric | V2-Δ | CART | V1 | V2 |
|---|---|---|---|---|---|
| Fuzzy XNOR | R² | **0.998** ± 0.000 | 0.982 ± 0.005 | -1.093 ± 0.419 | -0.492 ± 0.278 |
| MONK-1 | accuracy | **1.000** ± 0.000 | 0.924 ± 0.028 | 0.500 ± 0.000 | 0.500 ± 0.002 |
| MONK-2 | accuracy | **0.995** ± 0.002 | 0.910 ± 0.026 | 0.329 ± 0.000 | 0.329 ± 0.000 |
| TicTacToe | accuracy | **1.000** ± 0.000 | 0.934 ± 0.007 | 0.653 ± 0.000 | 0.347 ± 0.000 |
| BCW | accuracy | 0.924 ± 0.002 | **0.944** ± 0.010 | 0.350 ± 0.000 | 0.350 ± 0.000 |
| mean accuracy, four classification datasets | | 0.980 | 0.928 | 0.458 | 0.381 |

XNOR is a regression task scored by R², so it is left out of the mean: an R² and an accuracy
do not average. V1 and V2 show almost no spread on the classification datasets because they
end up predicting a single class: their accuracy is the share of that class in the data.

![The four models on the five datasets](figures/fig_results_models.png)

Pruning removes most of the units and does not cost accuracy. On MONK-2, TicTacToe and BCW
the pruned model is better out of fold.

| dataset | units before | units after | score before | score after |
|---|---|---|---|---|
| Fuzzy XNOR | 32 | 2 | 0.997 | 0.998 |
| MONK-1 | 32 | 4 | 1.000 | 1.000 |
| MONK-2 | 32 | 15 | 0.965 | 0.995 |
| TicTacToe | 32 | 8 | 0.967 | 1.000 |
| BCW | 32 | 2 | 0.884 | 0.924 |

![Pruning: units, literals and score before and after](figures/fig_results_pruning.png)

### Real datasets

BCW was the only real dataset in the report. Block `real` of the benchmark adds five more,
all binary classification, with the same protocol and the same untouched settings. CART is
given twice: with scikit-learn defaults, and with its depth chosen by cross-validation inside
each training fold. "V2-Δ (ratchet)" is the same fit with the optional ratchet pruning
described below. Accuracy, median ± std over 5 seeds, balanced accuracy in parentheses.

| dataset | rows × features | positives | V2-Δ | V2-Δ (ratchet) | CART (default) | CART (CV depth) |
|---|---|---|---|---|---|---|
| BCW | 683 × 9 | 35% | 0.924 ± 0.002 (0.911) | **0.947** ± 0.004 (0.947) | 0.944 ± 0.010 (0.934) | 0.946 ± 0.006 (0.942) |
| Heart | 297 × 22 | 46% | 0.761 ± 0.017 (0.763) | 0.754 ± 0.017 (0.754) | 0.734 ± 0.004 (0.731) | **0.771** ± 0.018 (0.767) |
| German | 1000 × 61 | 30% | 0.638 ± 0.014 (0.623) | 0.640 ± 0.013 (0.621) | 0.681 ± 0.004 (0.620) | **0.697** ± 0.010 (0.596) |
| Ionosphere | 351 × 34 | 64% | 0.821 ± 0.010 (0.781) | 0.821 ± 0.007 (0.774) | **0.886** ± 0.006 (0.878) | **0.886** ± 0.006 (0.870) |
| Blood | 748 × 4 | 24% | 0.762 ± 0.001 (0.500) | 0.762 ± 0.001 (0.500) | 0.717 ± 0.012 (0.594) | **0.763** ± 0.006 (0.606) |
| Wine | 1599 × 11 | 53% | 0.566 ± 0.015 (0.543) | 0.707 ± 0.011 (0.710) | **0.759** ± 0.007 (0.757) | 0.753 ± 0.011 (0.750) |
| mean | | | 0.745 | 0.772 | 0.787 | 0.803 |

On real data V2-Δ is behind CART. It is level with CART on Heart and Blood, a few points
behind on BCW, German and Ionosphere, and far behind on Wine. On Blood its 0.762 is the share
of the majority class: the balanced accuracy of 0.500 shows that it predicts "no donation"
for everyone. The model does well on the logic datasets above. Noisy tabular data is where
it still falls short.

Ratchet pruning helps on two datasets and changes little elsewhere. With the default
criterion, a removal is accepted as long as the training accuracy stays above its value
before pruning, so the accuracy can drift down to that level. When the unpruned model is
poor, as on Wine, pruning then throws away most of what it learned. With
`criterion="ratchet"` the bar follows the best accuracy reached so far. Paired over the 25
folds, Wine gains 0.142 (better on all 25 folds) and BCW 0.024 (21 better, 3 worse); Heart
loses 0.007 and the other three barely move. It is an option and not the default, so the
numbers of the report stay as they were. On MONK-1, MONK-2 and TicTacToe the unpruned model
already fits the training fold exactly, so the bar cannot rise and the option gives the same
predictions.

![V2-Δ against CART on the six real datasets](figures/fig_results_real.png)

Numeric features are encoded as three fuzzy degrees (low, medium, high) from the 20th, 50th
and 80th percentiles of the training fold. Categorical features are one-hot encoded. CART
gets the raw features.

## Settings of the compared models

**V2-Δ.** Layers `[2n, 32, 32, 1]`, `b = (0, 0, 1)`, `K = 2` units credited per positive
example, 5 epochs, pruning on with the `score` criterion. Class constants of `V2Delta`.
`V2Delta.fit(X, y, criterion="ratchet")` selects the ratchet pruning instead.

**V1 and V2, as published.** `common/network_v1.py` and `common/network_v2.py`, run through
`NetBench.fit` in `common/network.py`:

- layers `[n, 2n, 4n, 2n, n, 1]`, weights (and the switches of V2) drawn uniformly in
  `[0, 1]` from the seed;
- trained one example at a time: a forward pass, then the target is propagated backwards
  layer by layer, and each layer moves its weights towards the greatest solution with rate
  `lam = 1e-9` (V2 moves its switches with rate `lam_b = 0.05`);
- no gradient step (`use_gradient_step=False`);
- at most 300 epochs, with early stopping on the R² of a validation part (the first 20% of
  the training fold): patience 20 epochs, minimum gain `1e-3`, best weights restored;
- V2 propagates the target with the `complete` inversion of `common/inversion_equ.py`.

**CART.** `DecisionTreeClassifier` (or `DecisionTreeRegressor` on XNOR) with the
scikit-learn defaults: unbounded depth, no pruning, `random_state` set to the seed. The
"CV depth" variant picks `max_depth` in `{1, 2, 3, 4, 5, 6, 8, 10, 12, unbounded}` by
five-fold cross-validation on the training fold. CART always gets the raw features.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Python 3.12. The UCI datasets are cached in `data/uci_cache/`, so nothing is downloaded.
Run everything from the repository root with `python -m`.

## Layout

```
common/            the algebra and the networks of the papers
  fuzzy.py           impl, equ, max-min product, Sanchez, Chebyshev
  data.py            dataset loading, fuzzification without test leakage
  network_v1.py      V1 (FuzzIEEE 2025)
  network_v2.py      V2 (IPMU), with inversion_equ.py
models/
  v2/credit_delta.py V2-Δ, the proposed model: training, pruning, rule extraction
  cart/model.py      CART (scikit-learn), the baseline
experiments/       everything that produces a number or a figure
  datasets.py          the five datasets of the report and the scoring function
  real_datasets.py     the five extra real datasets
  compared_models.py   the compared models behind one fitting signature
  cv_benchmark.py      the cross-validation benchmark: 15 blocks, resumable store
  protocol.py            its protocol (folds, parallelism, store)
  variants.py            its comparison trainings (ablations)
  free_switch.py         the same network with a free switch
  compare_stores.py      comparison of two stores (non-regression)
  result_figures.py    the figures of this page, drawn from the store
  split_benchmark.py   the benchmark on a 50/50 split
  appendix_tables.py   tables 6 to 8 of the report (50/50 split)
  diagnostic_v2.py     why V2 fails: two demonstrations you can replay
  fig_repair.py        figure 2 of the report
  appendix_figures.py  five illustration figures
results/           cv_benchmark.json (every measurement) and the tables drawn from it
figures/           the figures
tests/             quick checks
md/                three design notes written during the internship
```

## Reproducing the report

Durations are orders of magnitude on a 16-core machine that was busy with other jobs. Expect
less on an idle one.

| in the report | command | duration |
|---|---|---|
| tables 3 and 4, the benchmark | `python -m experiments.cv_benchmark --blocks benchmark` | 30 min to 1 h |
| table 5, pruning | `python -m experiments.cv_benchmark --blocks pruning` | about the same |
| *(not in the report)* the six real datasets | `python -m experiments.cv_benchmark --blocks real` | 2 to 3 h |
| *(not in the report)* paired comparison with CART | `python -m experiments.cv_benchmark --blocks paired` | 30 min to 1 h |
| *(not in the report)* all the blocks, ablations included | `python -m experiments.cv_benchmark --quick` | about 13 h |
| table 6, switch regimes | `python -m experiments.appendix_tables --tables regimes` | about 10 min |
| table 7, target of the hidden layers | `python -m experiments.appendix_tables --tables targets` | about 20 min |
| table 8, sweep of the settings | `python -m experiments.appendix_tables --tables settings` | several hours |
| figure 2, how the units get solved | `python -m experiments.fig_repair --datasets monk2` | about 20 min |
| section 6.4, averaging does not help | `python -m experiments.diagnostic_v2 --sections B` | 10 s |
| the figures of this page | `python -m experiments.result_figures` | a few seconds |

One fit of V2-Δ on TicTacToe or BCW takes two to four minutes. Those two datasets account
for most of the time.

`cv_benchmark` writes each cell to `results/cv_benchmark.json` as soon as it is computed and
skips the cells that are already there, so running the same command again resumes where it
stopped. To recompute instead of reading, give it another store and compare that store with
the one of the repository:

```bash
python -m experiments.cv_benchmark --blocks benchmark --store /tmp/check.json --out /tmp/check.md
python -m experiments.compare_stores results/cv_benchmark.json /tmp/check.json
```

Results are deterministic: same seed, same numbers, whatever `--jobs` is. The comparison
should report zero differing cells (durations are ignored).

```bash
python -m experiments.cv_benchmark --blocks benchmark --cells "benchmark|monk1|*"   # a few cells
python -m experiments.split_benchmark --seeds 3 --models v2d cart                   # the 50/50 benchmark
```

### What does not reproduce as is

- **Tables 7 and 8 are with pruning.** Their captions say "without pruning", but their
  numbers (0.969 for the retained configuration) are those of the pruned model. Without
  pruning the same configuration gives 0.931, which is the first row of table 6.
  `appendix_tables.py` reproduces what was measured: table 6 without pruning, tables 7 and 8
  with it.
- **Some rows of tables 6 and 7 differ when recomputed.** The comparison trainings were
  rebuilt afterwards (`experiments/variants.py`) because the original scripts are no longer
  in the repository. Mean over the five datasets, recomputed against the report
  (`results/APPENDIX_TABLES.md`):

  | table | row | recomputed | report |
  |---|---|---|---|
  | 6 | fixed by position; learned {0, 1}; learned on six levels; `b = 1/2` everywhere | identical | 0.931; 0.927; 0.924; 0.444 |
  | 6 | random binary, frozen | 0.900 | 0.902 |
  | 6 | random uniform, frozen | 0.749 | 0.717 |
  | 7 | `y` at every layer | 0.969 | 0.969 |
  | 7 | demands of the next layer | 0.969 | 0.958 |
  | 7 | error of the previous layer | 0.953 | 0.956 |
  | 8 | the thirteen values of the sweep (`K`, epochs, AND layers) | identical | 0.874 to 0.972 |

  The ranking of table 6 is unchanged. In table 7, the "demands of the next layer" target
  ties with `y` when recomputed, while the report puts it one point lower.
- **Sections 6.2 and 6.3** (497 equations out of 500 not satisfied; the generator network
  experiment): the scripts of these two measurements are no longer in the repository. Block
  `consistency` of `cv_benchmark` measures the same inconsistency of the head system, in
  cross-validation.
- **Section 6.4.** `diagnostic_v2.py` replays the experiment at sizes 5×3, 20×6, 50×12 and
  100×20, not at the 50×34 size quoted in the text. The conclusion is the same at every size.
- **`figures/fig1_loss_plateaus.pdf`, `figures/fig2_bcw_distributions.pdf`,
  `figures/captions.md` and `data/descriptives/`** are kept as they are, with no script to
  redo them. They come from `descriptives.py`, which was removed (see below), and describe
  an earlier state of the project. They are not in the report. Figure 1 relies on
  `V2Simple`, also removed. `tableau1_jeux.csv` calls "V1" a simulated twelve-feature
  dataset that came before fuzzy XNOR, and `synth_correlations.csv` is about a dataset that
  is no longer in the benchmark. The BCW and MONK-2 tables are still right, since the data
  did not change.

## Tests

```bash
python -m tests.test_quick
```

About ten seconds. It checks the identities of the algebra, Sanchez and Chebyshev on systems
that are consistent by construction, V2-Δ reaching 1.000 on MONK-1 with faithful rule
extraction, and one benchmark cell recomputed and compared with the versioned store.

## What was removed

This repository only publishes the final state of the code. The working history of the
internship also held writing notes and third-party documents, so it is kept offline. The
following existed at some point and are not here:

- `fproj`, `GodelNet`, `PeirceDenseNet`, `ResolutionDNF`, the study of the single neuron;
- the exploration scripts (`piste_*.py`) and `descriptives.py`;
- Sugeno, `V2Simple`, `DirectSolveNet`, `necessite_v2.py`, `preuves_v2.py`, and the old flat
  layout (`benchmark.py`, a single-file `banc_cv.py`);
- the first version of figure 2, replaced by `figures/fig_repair_monk2.pdf`.

## Data

The datasets come from the UCI Machine Learning Repository: MONK's Problems, Tic-Tac-Toe
Endgame, Breast Cancer Wisconsin (Original), Heart Disease, Statlog (German Credit Data),
Ionosphere, Blood Transfusion Service Center and Wine Quality. The page of each dataset on
the UCI site gives its license and the reference to cite.

## License

MIT, see `LICENSE`.
