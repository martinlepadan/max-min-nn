"""Tables 6 to 8 of the report (appendices C, D, G), on their 50/50 split protocol.

    python -m experiments.appendix_tables                       # the three tables, 5 seeds
    python -m experiments.appendix_tables --tables regimes    # one table
    python -m experiments.appendix_tables --seeds 2 --jobs 4

    regimes    table 6 (appendix C)  regimes of the switch `b`         without pruning
    cibles     table 7 (appendix D)  target of the hidden layers       with pruning
    reglages   table 8 (appendix G)  K, epochs, number of AND layers   with pruning

Median over the seeds, then mean over the five datasets. The captions of tables 7 and 8 say
"without pruning" but their numbers are those of the pruned model, so they are pruned here;
`--avec-pruning` and `--sans-pruning` force pruning on or off for every table.
"""
import argparse
import os
import time

import numpy as np
from joblib import Parallel, delayed

from experiments.datasets import DATASETS, ORDER, score
from experiments.variants import fit_demands, fit_exceptions, fit_switch
from models.v2.credit_delta import V2Delta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Rows of each table
# A row is (label, fit function). The fit function takes (Xtrain, ytrain, seed) and returns an
# unpruned model; pruning, if any, is done afterwards by `measure`.

def _v2delta(**settings):
    def fit_fn(Xtr, ytr, seed):
        return V2Delta.fit(Xtr, ytr, prune=False, seed=seed, **settings)
    return fit_fn


def _regime(name):
    def fit_fn(Xtr, ytr, seed):
        model, _ = fit_switch(Xtr, ytr, name, seed=seed)
        return model
    return fit_fn


def _target_demands(Xtr, ytr, seed):
    return fit_demands(Xtr, ytr, seed=seed)


def _target_exceptions(Xtr, ytr, seed):
    return fit_exceptions(Xtr, ytr, seed=seed)


TABLES = {
    "regimes": dict(
        title="Tableau 6 — les régimes de l'interrupteur",
        pruning=False,
        rows=[
            ("fixé par position, (0, 0, 1)", _regime("position")),
            ("appris, grille {0, 1}", _regime("learned01")),
            ("appris, grille à six niveaux", _regime("learned6")),
            ("règle de l'article", _regime("paper")),
            ("aléatoire binaire, gelé", _regime("binary")),
            ("aléatoire uniforme, gelé", _regime("uniform")),
            ("b = 1/2 partout", _regime("half")),
        ]),
    "targets": dict(
        title="Tableau 7 — la cible des couches cachées",
        pruning=True,
        rows=[
            ("y à chaque couche", _v2delta()),
            ("demandes de la couche suivante", _target_demands),
            ("erreur de la couche précédente", _target_exceptions),
        ]),
    "settings": dict(
        title="Tableau 8 — balayage des réglages",
        pruning=True,
        rows=(
            [(f"K = {k}", _v2delta(k=k)) for k in (1, 2, 3, 4)]
            + [(f"époques = {e}", _v2delta(epochs=e)) for e in (1, 3, 5, 8)]
            + [(f"couches ET = {p}", _v2delta(sizes=[32] * p)) for p in (1, 2, 3, 4, 5)]
        )),
}


# Measurement

def measure(fit_fn, dataset, seed, apply_pruning):
    """Return the test score of one fit on the 50/50 split of seed `seed`.

    If `apply_pruning` is true and the model has a `prune` method, it is pruned on the training half
    before scoring."""
    _, loader, task, _ = DATASETS[dataset]
    Xtr, ytr, Xte, yte = loader(seed)
    model = fit_fn(Xtr, ytr, seed)
    if apply_pruning and hasattr(model, "prune"):
        model.prune(Xtr, ytr, criterion=V2Delta.CRITERION, quick=False)
    return score(task, yte, model.predict_proba(Xte))


def compute(name, seeds, apply_pruning, jobs):
    """Compute every cell of table `name` on `jobs` processes.

    Returns a list of rows `(label, median per dataset, mean over the datasets)`."""
    rows = TABLES[name]["lignes"]
    units = [(i, dataset, g) for i in range(len(rows)) for dataset in ORDER for g in range(seeds)]
    scores = Parallel(n_jobs=jobs)(
        delayed(measure)(rows[i][1], dataset, g, apply_pruning) for i, dataset, g in units)

    per_cell = {}
    for (i, dataset, _), s in zip(units, scores):
        per_cell.setdefault((i, dataset), []).append(s)

    result = []
    for i, (label, _) in enumerate(rows):
        medians = [float(np.median(per_cell[(i, dataset)])) for dataset in ORDER]
        result.append((label, medians, float(np.mean(medians))))
    return result


def to_markdown(name, rows, seeds, apply_pruning):
    title = TABLES[name]["title"]
    output = [f"## {title}", "",
              f"{seeds} graines, découpage 50/50, {'AVEC' if apply_pruning else 'SANS'} élagage. "
              "Médiane sur les graines, puis moyenne sur les cinq jeux.", "",
              "| | " + " | ".join(DATASETS[j][0] for j in ORDER) + " | moyenne |",
              "|" + "---|" * (len(ORDER) + 2)]
    for label, medians, average in rows:
        output.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in medians)
                      + f" | **{average:.3f}** |")
    return output + [""]


def main():
    ap = argparse.ArgumentParser(
        description="Tables 6, 7 and 8 of the report (appendices C, D, G), 50/50 protocol.")
    ap.add_argument("--tables", nargs="+", default=list(TABLES), choices=list(TABLES),
                    help="tables to compute (default: all three)")
    ap.add_argument("--seeds", type=int, default=5, help="seeds (default 5, as in the report)")
    ap.add_argument("--jobs", type=int, default=-1, help="processes (default -1: all cores)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--with-pruning", action="store_true",
                        help="prune in every table (ignored for `regimes`, whose "
                             "free-switch model has no pruning)")
    group.add_argument("--without-pruning", action="store_true",
                        help="prune in no table")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "APPENDIX_TABLES.md"),
                    help="output Markdown file (default: results/APPENDIX_TABLES.md)")
    cfg = ap.parse_args()

    text = ["# Les tableaux des annexes, protocole 50/50", "",
             "Produit par `experiments/appendix_tables.py`.", ""]
    for name in cfg.tables:
        apply_pruning = TABLES[name]["pruning"]
        if cfg.with_pruning:
            apply_pruning = True
        if cfg.without_pruning:
            apply_pruning = False
        start = time.time()
        rows = compute(name, cfg.seeds, apply_pruning, cfg.jobs)
        block = to_markdown(name, rows, cfg.seeds, apply_pruning)
        print("\n".join(block) + f"({time.time() - start:.0f} s)\n", flush=True)
        text += block
        with open(cfg.out, "w", encoding="utf-8") as f:      # rewritten after each table
            f.write("\n".join(text) + "\n")
    print(f"→ écrit dans {cfg.out}")


if __name__ == "__main__":
    main()
