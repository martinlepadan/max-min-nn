# max-min-nn

Learning fuzzy logic rules with a neural network, without gradient descent.

Code from my second-year engineering school internship and its report, *Modélisation de
formules logiques floues à l'aide de réseaux de neurones* (modelling fuzzy logic formulas with
neural networks).

The network works in Gödel's max-min algebra on `[0, 1]` (`AND = min`, `OR = max`,
`NOT x = 1 - x`), so a trained network reads as a list of if-then rules. `min` and `max` have
no useful gradient: training solves systems of max-min equations instead.

The starting point is the switch neuron of Baaj, Bloch, Rico and Strauss (V1, FuzzIEEE 2025;
V2, IPMU):

```
z_i = equ( max_j min(a_ij, z_j), b_i )        equ(u, v) = max(min(u, v), min(1 - u, 1 - v))
```

As published, V1 and V2 do not learn on my datasets. V2-Δ keeps their neuron and forward pass
and replaces the training with one built on Sanchez's theorem.

## V2-Δ

`models/v2/credit_delta.py`. Architecture `[2n, 32, 32, 1]`, switches fixed at
`b = (0, 0, 1)`: two AND layers and an OR head.

- The literals `[x, 1 - x]` are fed to every layer.
- Each positive example is credited to the `K = 2` units it costs the least. Each unit solves
  its system with Sanchez's greatest solution, relaxed by Chebyshev approximation, or by
  dropping the examples that block it, when it fires where it should not.
- The head is solved by Chebyshev approximation, then pruning keeps 2 to 15 of the 32 units.
- The printed rules give back the model's decisions exactly (fidelity 1.000).

The same settings are used on every dataset.

## Results

Five-fold cross-validation over 5 seeds, median ± std. Full tables in
`results/CV_BENCHMARK.md`.

| dataset | metric | V2-Δ | CART | V1 | V2 |
|---|---|---|---|---|---|
| Fuzzy XNOR | R² | **0.998** ± 0.000 | 0.982 ± 0.005 | -1.093 ± 0.419 | -0.492 ± 0.278 |
| MONK-1 | accuracy | **1.000** ± 0.000 | 0.924 ± 0.028 | 0.500 ± 0.000 | 0.500 ± 0.002 |
| MONK-2 | accuracy | **0.995** ± 0.002 | 0.910 ± 0.026 | 0.329 ± 0.000 | 0.329 ± 0.000 |
| TicTacToe | accuracy | **1.000** ± 0.000 | 0.934 ± 0.007 | 0.653 ± 0.000 | 0.347 ± 0.000 |
| BCW | accuracy | 0.924 ± 0.002 | **0.944** ± 0.010 | 0.350 ± 0.000 | 0.350 ± 0.000 |
| mean accuracy (without XNOR) | | 0.980 | 0.928 | 0.458 | 0.381 |

V1 and V2 end up predicting a single class, hence the near-zero spread. Pruning does not cost
accuracy: it takes the 32 units down to 2 (XNOR, BCW), 4 (MONK-1), 8 (TicTacToe) and 15
(MONK-2), and raises the score on MONK-2, TicTacToe and BCW.

![The four models on the five datasets](figures/fig_results_models.png)

### Real datasets

Block `real` adds five real datasets to BCW, with the same settings. CART is run with the
scikit-learn defaults and with its depth chosen by cross-validation. Balanced accuracy in
parentheses.

| dataset | rows × features | V2-Δ | V2-Δ (ratchet) | CART (default) | CART (CV depth) |
|---|---|---|---|---|---|
| BCW | 683 × 9 | 0.924 (0.911) | **0.947** (0.947) | 0.944 (0.934) | 0.946 (0.942) |
| Heart | 297 × 22 | 0.761 (0.763) | 0.754 (0.754) | 0.734 (0.731) | **0.771** (0.767) |
| German | 1000 × 61 | 0.638 (0.623) | 0.640 (0.621) | 0.681 (0.620) | **0.697** (0.596) |
| Ionosphere | 351 × 34 | 0.821 (0.781) | 0.821 (0.774) | **0.886** (0.878) | **0.886** (0.870) |
| Blood | 748 × 4 | 0.762 (0.500) | 0.762 (0.500) | 0.717 (0.594) | **0.763** (0.606) |
| Wine | 1599 × 11 | 0.566 (0.543) | 0.707 (0.710) | **0.759** (0.757) | 0.753 (0.750) |
| mean | | 0.745 | 0.772 | 0.787 | 0.803 |

On noisy tabular data V2-Δ is behind CART. On Blood it predicts the majority class for
everyone (balanced accuracy 0.500).

`V2Delta.fit(X, y, criterion="ratchet")` is an optional pruning criterion: a removal is kept
only if the training accuracy stays at the best level reached so far, instead of the level
before pruning. It gains 0.142 on Wine and 0.024 on BCW, and leaves the logic datasets
unchanged. The default stays the one of the report.

Numeric features are encoded as three fuzzy degrees from the 20th, 50th and 80th percentiles
of the training fold, categorical ones as indicators. CART gets the raw features.

### Settings of the baselines

- **V1 and V2** (`common/network_v1.py`, `common/network_v2.py`, run by `NetBench.fit`):
  layers `[n, 2n, 4n, 2n, n, 1]`, uniform initialisation, example-by-example target
  propagation with rate `lam = 1e-9` (switches: `lam_b = 0.05`), no gradient step, at most 300
  epochs with early stopping on 20% of the training fold (patience 20). V2 uses the
  `complete` inversion of `common/inversion_equ.py`.
- **CART**: scikit-learn defaults. The CV-depth variant picks `max_depth` in
  `{1, 2, 3, 4, 5, 6, 8, 10, 12, unbounded}` by five-fold cross-validation on the training fold.

## Usage

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
python -m tests.test_quick        # about ten seconds
```

Python 3.12. The UCI datasets are cached in `data/uci_cache/`. Run everything from the
repository root.

| reproduces | command | duration |
|---|---|---|
| tables 3 and 4 | `python -m experiments.cv_benchmark --blocks benchmark` | ~1 h |
| table 5, pruning | `python -m experiments.cv_benchmark --blocks pruning` | ~1 h |
| real datasets | `python -m experiments.cv_benchmark --blocks real` | 2 to 3 h |
| tables 6 to 8 | `python -m experiments.appendix_tables` | several hours |
| figure 2 | `python -m experiments.fig_repair --datasets monk2` | ~20 min |
| section 6.4 | `python -m experiments.diagnostic_v2 --sections B` | 10 s |
| figures of this page | `python -m experiments.result_figures` | seconds |

Every measurement is stored in `results/cv_benchmark.json`. `cv_benchmark` skips the cells
already there, so it resumes after an interruption. To recompute, give it another store and
output file, then compare:

```bash
python -m experiments.cv_benchmark --blocks benchmark --store /tmp/check.json --out /tmp/check.md
python -m experiments.compare_stores results/cv_benchmark.json /tmp/check.json
```

Results are deterministic for a given seed, whatever `--jobs` is.

### Differences with the report

- Tables 7 and 8 were measured with pruning, although their captions say otherwise.
- The comparison trainings of tables 6 and 7 were rebuilt afterwards; a few rows differ
  slightly, without changing the ranking (`results/APPENDIX_TABLES.md`).
- The scripts of sections 6.2 and 6.3 are gone; block `consistency` measures the same thing.
- `figures/fig1_*`, `fig2_bcw_*` and `data/descriptives/` come from an earlier state of the
  project and have no script left.

## Data and license

Datasets from the UCI Machine Learning Repository (MONK's Problems, Tic-Tac-Toe Endgame,
Breast Cancer Wisconsin, Heart Disease, Statlog German Credit, Ionosphere, Blood Transfusion,
Wine Quality); see each dataset's page for its license and citation. Code under MIT, see
`LICENSE`.
