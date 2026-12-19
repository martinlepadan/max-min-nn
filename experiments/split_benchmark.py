"""Benchmark on a 50/50 split: V2-Delta, the two networks of the papers, and CART.

    python -m experiments.split_benchmark --seeds 3 --models v2d cart

Median and standard deviation over the seeds. R2 in regression, accuracy in classification
(and balanced accuracy on BCW). CART gets the raw features, not the fuzzy literals. This is the
protocol of the appendices of the report; its body uses cross-validation (`cv_benchmark.py`).
"""
import argparse
import sys
import time

import numpy as np

from common.fuzzy import literal_names
from common.metrics import balanced_acc
from experiments import compared_models
from experiments.datasets import DATASETS, ORDER, RAW_LOADERS, raw_feature_names
from experiments.compared_models import MODEL_CHOICES, MODEL_ORDER, MODELS
from models.cart.model import CARTBaseline


# Run

def med_std(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return f"{np.median(values):.3f} ±{np.std(values):.3f}" if values else "—"


def evaluate(model, Xte, yte, task):
    if task == "regression":
        return model.r2(Xte, yte), None
    pred = model.predict(Xte)
    return float(np.mean(pred == yte)), balanced_acc(yte, pred)


def run(dataset_keys, model_keys, n_seeds, out_path=None):
    lines = ["# Résultats — banc final", "",
             f"Script : `experiments/banc.py` — {n_seeds} graines, split 50/50, médiane ± écart-type.",
             "Régression : R² sur la sortie continue. Classification : accuracy "
             "(balanced entre parenthèses sur BCW).",
             "Le réseau max-min tourne avec ses DÉFAUTS et rien d'autre — aucun argument par jeu.",
             "L'ajustement est chronométré seul (ni le chargement, ni la prédiction) : médiane des "
             "graines, sur une seule machine et sans parallélisme, donc à lire en ordres de grandeur.",
             "",
             "| jeu | métrique | " + " | ".join(MODELS[m][0] for m in model_keys) + " |",
             "|" + "---|" * (len(model_keys) + 2)]

    for key in dataset_keys:
        name, loader, task, balanced = DATASETS[key]
        t0 = time.time()
        scores = {m: [] for m in model_keys}
        bals = {m: [] for m in model_keys}
        timing = {m: [] for m in model_keys}      # fit time in seconds, one per seed
        extra = {}
        tree_stats = {m: [] for m in model_keys}
        tree_rules = {}
        for seed in range(n_seeds):
            try:
                Xtr, ytr, Xte, yte = loader(seed)
                # raw models (CART) get the same split, on the features before fuzzification
                raw = RAW_LOADERS[key](seed) if key in RAW_LOADERS else (Xtr, ytr, Xte, yte)
            except Exception as exc:       # dataset unavailable: skip this seed, keep running
                print(f"  !! {name}/graine {seed} INDISPONIBLE : {type(exc).__name__}: {exc}", flush=True)
                continue
            for m in model_keys:
                Xa, ya, Xb, yb = raw if MODELS[m][2] else (Xtr, ytr, Xte, yte)
                try:
                    t_fit = time.perf_counter()
                    model = MODELS[m][1](Xa, ya, task, seed)
                    timing[m].append(time.perf_counter() - t_fit)
                    s, b = evaluate(model, Xb, yb, task)
                except Exception as exc:                  # a failing model must not stop the run
                    print(f"  !! {name}/{m}/graine {seed} : {type(exc).__name__}: {exc}", flush=True)
                    model, s, b = None, None, None    # else `model` keeps its previous value
                scores[m].append(s)
                bals[m].append(b)
                if isinstance(model, CARTBaseline) and s is not None:
                    tree_stats[m].append(model.structure())
                    if seed == 0:
                        tree_rules[m] = model.rules(raw_feature_names(key, Xa.shape[1]), top=2)
                if m == "v2d" and seed == 0 and s is not None:
                    # raw names apply only if the model sees the same columns; on BCW it sees
                    # 27 fuzzified columns for 9 raw features
                    names = raw_feature_names(key, Xtr.shape[1])
                    if len(names) == Xtr.shape[1]:
                        model.names = literal_names(names, Xtr.shape[1], True)
                    rules = model.rules(top=2)
                    extra = dict(clauses=len(model.A), literals=float(np.mean(
                        [(model.A[i] > 1e-9).sum() for i in range(len(model.A))])), rules=rules,
                        model=MODELS[m][0])

        metric = "R²" if task == "regression" else "acc"
        cells = []
        for m in model_keys:
            cell = med_std(scores[m])
            if balanced and any(b is not None for b in bals[m]):
                cell += f" ({med_std(bals[m])})"
            cells.append(cell)
        block = [f"| **{name}** | {metric} | " + " | ".join(cells) + " |",
                 f"| | *ajustement (s/graine)* | "
                 + " | ".join(f"{np.median(timing[m]):.2f}" if timing[m] else "—"
                              for m in model_keys) + " |"]
        if extra:
            pad = " |" * (len(model_keys) - 1)
            block.append(f"| | *{extra.get('modele', 'V2')}, graine 0* | {extra['clauses']} unités · "
                         f"{extra['literals']:.2f} littéraux/unité |" + pad)
            for b, rule in extra["rules"]:
                block.append(f"| | *règle V2-Δ* | `{rule}` (B={b:.2f}) |" + pad)
        pad = " |" * (len(model_keys) - 1)
        for m in model_keys:
            if not tree_stats[m]:
                continue
            med = {k: np.median([s[k] for s in tree_stats[m]]) for k in ("leaves", "depth", "tests")}
            block.append(f"| | *{MODELS[m][0]}, structure* | {med['leaves']:.0f} feuilles (= règles) · "
                         f"profondeur {med['depth']:.0f} · {med['tests']:.2f} tests/règle |" + pad)
            for rule, value, n in tree_rules.get(m, []):
                block.append(f"| | *règle CART* | `{rule}` → {value:.2f} ({n} ex.) |" + pad)
        lines += block
        print("\n".join(block) + f"\n   ({time.time() - t0:.0f}s)", flush=True)

    text = "\n".join(lines) + "\n"
    if out_path:
        with open(out_path, "w") as f:
            f.write(text)
        print(f"\n→ écrit dans {out_path}", flush=True)
    return text


def main():
    parser = argparse.ArgumentParser(
        description="50/50 benchmark: V2-Delta, the two networks of the papers and CART.")
    parser.add_argument("--seeds", type=int, default=10, help="number of seeds (default 10)")
    parser.add_argument("--datasets", nargs="+", default=ORDER, choices=ORDER, metavar="JEU",
                        help=f"datasets to evaluate, among {ORDER} (default: all)")
    parser.add_argument("--models", nargs="+", default=MODEL_ORDER, choices=MODEL_CHOICES, metavar="MODELE",
                        help=f"models to evaluate, among {MODEL_CHOICES}")
    parser.add_argument("--out", default=None, help="output Markdown file")
    parser.add_argument("--inversion", default="complete", choices=["v3", "strauss", "complete"],
                        help="inversion formula used to train V2 (default: complete)")
    args = parser.parse_args()
    compared_models.V2_INVERSION = args.inversion
    run(args.datasets, args.models, args.seeds, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
