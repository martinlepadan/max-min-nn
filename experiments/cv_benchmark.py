"""Cross-validation benchmark: every measurement of the report, in 15 blocks.

    python -m experiments.cv_benchmark                                # all blocks
    python -m experiments.cv_benchmark --blocks banc apparie elagage   # selected blocks
    python -m experiments.cv_benchmark --quick                       # reduced exploratory grids
    python -m experiments.cv_benchmark --cells "*monk1*"           # matching cells only
    python -m experiments.cv_benchmark --jobs 1                       # sequential (default: all cores)

Results go to `results/cv_benchmark.json` (resumable store) and `results/CV_BENCHMARK.md` (tables).
For each seed, the full dataset is split into `--folds` folds and one score is computed on the
concatenated out-of-fold predictions. A cell is one (block, row, column); it is saved as soon as
it is computed, and a rerun skips the cells already in the store.
This file holds the blocks, their registry, the Markdown rendering and the driver; the protocol
is in `protocol.py`, the comparison trainings in `variants.py`.
"""
import argparse
import fnmatch
import os
import sys
import time
import traceback

import numpy as np

from common.data import fuzzify_train_test
from common.fuzzy import chebyshev, greatest, mmp_batch
from common.metrics import balanced_acc
from experiments import protocol
from experiments.free_switch import V2Deep
from experiments.datasets import score
from experiments.compared_models import MODELS
from experiments.protocol import (QUICK_SEEDS, DATASET_KEYS, REAL_BLOCK_DATASETS, LOGIC_DATASETS, DATASET_NAMES, Store, raw_dataset,
                                   cfg_seeds, make_folds, fmt_p, m1, med, dataset_mean, per_unit,
                                   prepare, depths, scores_per_seed, sequential,
                                   seeds_suffix, table, axis_values, wilcoxon)
from experiments.variants import (normalised_raw, degrees, examples_to_remove, fit_random,
                                   fit_credit, fit_demands, fit_exceptions, fit_perceptron,
                                   fit_switch, non_isolable_share)
from models.cart.model import CARTBaseline
from models.v2.credit_delta import V2Delta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-9

# Blocks

STORE = None                # current store, set by `main`, read by block `timing`
BLOCKS = {}

def register(name, title, cells, render, intro=""):
    """Register a block.

    `cells(cfg)` lists its cells as `(key, label, fn(cfg))`; `render(cfg, store)` returns the
    Markdown lines of its table; `intro` is its introduction."""
    BLOCKS[name] = dict(title=title, cells=cells, render=render, intro=intro)

def _literals_per_clause(m):
    """Return the mean number of literals per clause in the last AND layer."""
    A = m.layers[-1]
    return float(np.mean([(A[i] > TOL).sum() for i in range(len(A))])) if len(A) else 0.0

def _prune(m, Ftr, ytr):
    return m.prune(Ftr, ytr, criterion=V2Delta.CRITERION, quick=False)

def _oof_model(cfg, dataset, build, prep=None, apply_pruning=True):
    """Fit one model per fold, predict out of fold and return one score per seed.

    `build(ctx)` returns a model with `predict_proba`, fitted on the training fold. If
    `apply_pruning`, a `V2Delta` is then pruned on the training fold. Returns the dict of
    `scores_per_seed`."""
    def fit_fn(ctx):
        m = build(ctx)
        if apply_pruning and isinstance(m, V2Delta):
            _prune(m, ctx["Ftr"], ctx["ytr"])
        return m.predict_proba(ctx["Fte"]), dict(u=len(getattr(m, "B", [])) or None)
    return scores_per_seed(dataset, cfg, fit_fn, prep=prep, with_balanced=(dataset == "bcw"))

# Block 1: banc (model comparison)

BENCHMARK_MODELS = ["v2d", "v1", "v2", "cart"]

def _fit_model(ctx, m):
    _, fitfn, wants_raw = MODELS[m]
    Xa, Xb = (ctx["Xtr"], ctx["Xte"]) if wants_raw else (ctx["Ftr"], ctx["Fte"])
    t0 = time.perf_counter()
    mod = fitfn(Xa, ctx["ytr"], ctx["task"], ctx["seed"])
    return mod.predict_proba(Xb), {"t": time.perf_counter() - t0}

def _c_benchmark(cfg, dataset, m):
    r = scores_per_seed(dataset, cfg, lambda ctx: _fit_model(ctx, m),
                          with_balanced=(dataset == "bcw"))
    return dict(scores=r["scores"], bal=r["bal"], folds=r["folds"],
                times=[float(e["t"]) for e in r["extras"]])

def cells_benchmark(cfg):
    return [(f"benchmark|{j}|{m}", f"{DATASET_NAMES[j]} · {MODELS[m][0]}",
             lambda cfg, j=j, m=m: _c_benchmark(cfg, j, m))
            for j in DATASET_KEYS for m in BENCHMARK_MODELS]

def render_benchmark(cfg, store):
    rows, means = [], {m: [] for m in BENCHMARK_MODELS}
    for j in DATASET_KEYS:
        _, _, task, _ = raw_dataset(j)
        cells = []
        for m in BENCHMARK_MODELS:
            v = store.val(f"benchmark|{j}|{m}")
            if not v:
                cells.append("…" if store.error(f"benchmark|{j}|{m}") is None else "**erreur**")
                continue
            text = med(v["scores"])
            if v.get("bal"):
                text += f" ({med(v['bal'])})"
            cells.append(text)
            means[m].append(float(np.median(v["scores"])))
        rows.append([f"**{DATASET_NAMES[j]}**", "R²" if task == "regression" else "acc"] + cells)
    rows.append(["**moyenne**", ""] + [f"**{np.mean(means[m]):.3f}**" if
                                         len(means[m]) == len(DATASET_KEYS) else "…"
                                         for m in BENCHMARK_MODELS])
    return table(["jeu", "métrique"] + [MODELS[m][0] for m in BENCHMARK_MODELS], rows)

# Block 2: apparie (paired comparison with CART)

def _c_paired(cfg, dataset):
    X, y, task, names = raw_dataset(dataset)

    def unit(seed, tr, te):
        Fa, Fb, nm = prepare(dataset, X[tr], X[te], names)
        m = V2Delta.fit(Fa, y[tr], names=nm, seed=seed)
        k = CARTBaseline.fit(X[tr], y[tr], task=task, seed=seed)
        return (score(task, y[te], m.predict_proba(Fb)), int(len(m.B)),
                score(task, y[te], k.predict_proba(X[te])))

    _, outputs = per_unit(cfg, dataset, unit)
    return dict(v2d=[float(s[0]) for s in outputs], cart=[float(s[2]) for s in outputs],
                rules=[s[1] for s in outputs])

def cells_paired(cfg):
    return [(f"paired|{j}", f"{DATASET_NAMES[j]} · V2-Δ vs CART",
             lambda cfg, j=j: _c_paired(cfg, j)) for j in DATASET_KEYS]

def render_paired(cfg, store):
    rows = []
    for j in DATASET_KEYS:
        v = store.val(f"paired|{j}")
        if not v:
            rows.append([f"**{DATASET_NAMES[j]}**", "…", "…", "…", "…", "…"])
            continue
        a, c = np.array(v["v2d"]), np.array(v["cart"])
        wins = int((a > c).sum())
        stat, p = wilcoxon(a, c)
        rows.append([f"**{DATASET_NAMES[j]}**", f"{wins} / {len(a)}", f"{np.mean(a - c):+.3f}",
                       f"{stat:.1f}" if np.isfinite(stat) else "—", fmt_p(p),
                       f"{np.median(v['rules']):.0f} ±{np.std(v['rules']):.2f}"])
    return table(["jeu", "plis gagnés", "écart moyen", "Wilcoxon", "p", "règles"], rows)

# Block 3: elagage (pruning)

def _c_pruning(cfg, dataset):
    X, y, task, names = raw_dataset(dataset)

    def unit(seed, tr, te):
        Fa, Fb, nm = prepare(dataset, X[tr], X[te], names)
        m = V2Delta.fit(Fa, y[tr], prune=False, names=nm, seed=seed)
        before = (m.predict_proba(Fb), int(len(m.B)), _literals_per_clause(m))
        _prune(m, Fa, y[tr])
        return before + (m.predict_proba(Fb), int(len(m.B)), _literals_per_clause(m))

    units, outputs = per_unit(cfg, dataset, unit)
    pa, pp = np.zeros((cfg.seeds, len(y))), np.zeros((cfg.seeds, len(y)))
    ua, up, la, lp = [], [], [], []
    for (g, _, te), (a, u_a, l_a, b, u_p, l_p) in zip(units, outputs):
        pa[g, te], pp[g, te] = a, b
        ua.append(u_a)
        la.append(l_a)
        up.append(u_p)
        lp.append(l_p)
    return dict(before=[float(score(task, y, pa[g])) for g in range(cfg.seeds)],
                after=[float(score(task, y, pp[g])) for g in range(cfg.seeds)],
                u_before=ua, u_after=up, l_before=la, l_after=lp)

def cells_pruning(cfg):
    return [(f"pruning|{j}", f"{DATASET_NAMES[j]} · avant/après élagage",
             lambda cfg, j=j: _c_pruning(cfg, j)) for j in DATASET_KEYS]

def render_pruning(cfg, store):
    rows, av, ap = [], [], []
    for j in DATASET_KEYS:
        v = store.val(f"pruning|{j}")
        if not v:
            rows.append([f"**{DATASET_NAMES[j]}**", "…", "…", "…", "…"])
            continue
        av.append(float(np.median(v["before"])))
        ap.append(float(np.median(v["after"])))
        rows.append([f"**{DATASET_NAMES[j]}**",
                       f"{np.median(v['u_before']):.0f} → **{np.median(v['u_after']):.0f}**",
                       f"{np.median(v['l_before']):.1f} → **{np.median(v['l_after']):.1f}**",
                       med(v["before"]), f"**{med(v['after'])}**"])
    if len(av) == len(DATASET_KEYS):
        rows.append(["**moyenne**", "", "", f"**{np.mean(av):.3f}**", f"**{np.mean(ap):.3f}**"])
    return table(["jeu", "unités", "littéraux/clause", "score avant", "score après"], rows)

# Block 4: chrono (fit time)

def _c_timing(cfg, dataset, m):
    """Return the fit times of model `m` on dataset `dataset`.

    Reuses the times stored by block `banc` when present (measured under its `--jobs` setting).
    Otherwise measures them on the folds of seed 0, sequentially whatever `--jobs`."""
    reused = STORE.val(f"benchmark|{dataset}|{m}") if STORE else None
    if reused and reused.get("times"):
        return dict(times=reused["times"], source="block benchmark")
    X, y, task, names = raw_dataset(dataset)
    times = []
    with sequential():
        for tr, te in make_folds(task, y, 0, cfg.folds):    # seed 0 only
            Fa, Fb, nm = prepare(dataset, X[tr], X[te], names)
            _, fitfn, wants_raw = MODELS[m]
            Xa = X[tr] if wants_raw else Fa
            t0 = time.perf_counter()
            fitfn(Xa, y[tr], task, 0)
            times.append(float(time.perf_counter() - t0))
    return dict(times=times, source="mesuré (graine 0)")

def cells_timing(cfg):
    return [(f"timing|{j}|{m}", f"{DATASET_NAMES[j]} · {MODELS[m][0]}",
             lambda cfg, j=j, m=m: _c_timing(cfg, j, m))
            for j in DATASET_KEYS for m in BENCHMARK_MODELS]

def render_timing(cfg, store):
    rows = []
    for j in DATASET_KEYS:
        cells = []
        for m in BENCHMARK_MODELS:
            v = store.val(f"timing|{j}|{m}")
            if not v or not v.get("times"):
                cells.append("…")
                continue
            t = float(np.median(v["times"]))
            cells.append("<0.01" if t < 0.01 else f"{t:.2f}")
        rows.append([f"**{DATASET_NAMES[j]}**"] + cells)
    return table(["jeu"] + [MODELS[m][0] for m in BENCHMARK_MODELS], rows)

# Block 5: tete (Sanchez vs Chebyshev at the head)

def _c_head(cfg, dataset):
    X, y, task, names = raw_dataset(dataset)

    def unit(seed, tr, te):
        Fa, Fb, nm = prepare(dataset, X[tr], X[te], names)
        m = V2Delta.fit(Fa, y[tr], prune=False, names=nm, seed=seed)
        U = m._activations(Fa)
        Bs, Bc = greatest(U, y[tr]), chebyshev(U, y[tr])
        return (V2Delta(m.layers, Bs).predict_proba(Fb),
                V2Delta(m.layers, Bc).predict_proba(Fb),
                int((Bs <= TOL).sum()), int((Bc <= TOL).sum()), int(len(Bs)))

    units, outputs = per_unit(cfg, dataset, unit)
    ps, pc = np.zeros((cfg.seeds, len(y))), np.zeros((cfg.seeds, len(y)))
    ms, mc, tot = [], [], []
    for (g, _, te), (a, b, n_dead_s, n_dead_c, n) in zip(units, outputs):
        ps[g, te], pc[g, te] = a, b
        ms.append(n_dead_s)
        mc.append(n_dead_c)
        tot.append(n)
    return dict(sanchez=[float(score(task, y, ps[g])) for g in range(cfg.seeds)],
                chebyshev=[float(score(task, y, pc[g])) for g in range(cfg.seeds)],
                dead_s=ms, dead_c=mc, total=tot)

def cells_head(cfg):
    return [(f"head|{j}", f"{DATASET_NAMES[j]} · Sanchez vs Chebyshev",
             lambda cfg, j=j: _c_head(cfg, j)) for j in DATASET_KEYS]

def render_head(cfg, store):
    rows = []
    for j in DATASET_KEYS:
        v = store.val(f"head|{j}")
        if not v:
            rows.append([f"**{DATASET_NAMES[j]}**", "…", "…", "…", "…"])
            continue
        n = np.median(v["total"])
        rows.append([f"**{DATASET_NAMES[j]}**",
                       f"{np.median(v['dead_s']):.0f} / {n:.0f}", med(v["sanchez"], show_sign=True),
                       f"{np.median(v['dead_c']):.0f} / {n:.0f}",
                       f"**{med(v['chebyshev'], show_sign=True)}**"])
    return table(["jeu", "unités éteintes (Sanchez)", "score Sanchez",
                    "unités éteintes (Chebyshev)", "score Chebyshev"], rows)

# Block 6: litteraux (with and without literals)

LITERAL_CONFIGS = [
    ("with", "**avec** littéraux, `[32,32]`, `b` position", dict(sizes=[32, 32], signed=True,
                                                                b_mode="position")),
    ("s32", "sans littéraux, `[32]`, `b` appris", dict(sizes=[32], signed=False,
                                                       b_mode="learned")),
    ("s32168p", "sans littéraux, `[32,16,8]`, `b` position", dict(sizes=[32, 16, 8], signed=False,
                                                                  b_mode="position")),
    ("s3216", "sans littéraux, `[32,16]`, `b` appris", dict(sizes=[32, 16], signed=False,
                                                            b_mode="learned")),
    ("s32168", "sans littéraux, `[32,16,8]`, `b` appris", dict(sizes=[32, 16, 8], signed=False,
                                                               b_mode="learned")),
    ("s163216", "sans littéraux, `[16,32,16]`, `b` appris", dict(sizes=[16, 32, 16], signed=False,
                                                                 b_mode="learned")),
    ("s24", "sans littéraux, `[24,24,24,24]`, `b` appris", dict(sizes=[24] * 4, signed=False,
                                                                b_mode="learned")),
]

def _c_literals(cfg, dataset, kw):
    r = _oof_model(cfg, dataset, lambda ctx: V2Deep.fit(
        ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"], **kw), apply_pruning=False)
    return dict(scores=r["scores"], folds=r["folds"])

def cells_literals(cfg):
    return [(f"literals|{c}|{j}", f"{caption} · {DATASET_NAMES[j]}",
             lambda cfg, j=j, kw=kw: _c_literals(cfg, j, kw))
            for c, caption, kw in LITERAL_CONFIGS for j in DATASET_KEYS]

def render_literals(cfg, store):
    rows = []
    for c, caption, _ in LITERAL_CONFIGS:
        rows.append([caption] + [m1(v["scores"], show_sign=True) if
                               (v := store.val(f"literals|{c}|{j}")) else "…" for j in DATASET_KEYS]
                      + [dataset_mean(store, "literals|" + c + "|{dataset}")])
    return table(["configuration"] + [DATASET_NAMES[j] for j in DATASET_KEYS] + ["moy"], rows)

# Block 7: coherence (consistency of the head system)

def _c_consistency(cfg, dataset):
    X, y, task, names = raw_dataset(dataset)

    def unit(seed, tr, te):
        Fa, _, nm = prepare(dataset, X[tr], X[te], names)
        m = V2Delta.fit(Fa, y[tr], prune=False, names=nm, seed=seed)
        U, yt = m._activations(Fa), y[tr]
        Bc = chebyshev(U, yt)
        res = np.abs(mmp_batch(Bc[None, :], U).ravel() - yt)
        Bs = greatest(U, yt)
        share, ok = examples_to_remove(U, yt)
        return (float(res.max()), int((res > 1e-9).sum()), int(len(yt)),
                int((Bs <= TOL).sum()), int(len(Bs)), float(share), bool(ok))

    _, outputs = per_unit(cfg, dataset, unit)
    fields = ("delta", "viol", "n_eq", "dead", "total", "to_remove", "reached")
    return {name: [s[k] for s in outputs] for k, name in enumerate(fields)}

def cells_consistency(cfg):
    return [(f"consistency|{j}", f"{DATASET_NAMES[j]} · cohérence du système de tête",
             lambda cfg, j=j: _c_consistency(cfg, j)) for j in DATASET_KEYS]

def render_consistency(cfg, store):
    rows = []
    for j in DATASET_KEYS:
        v = store.val(f"consistency|{j}")
        if not v:
            rows.append([f"**{DATASET_NAMES[j]}**", "…", "…", "…", "…"])
            continue
        never = not all(v["reached"])
        rows.append([f"**{DATASET_NAMES[j]}**", f"**{np.median(v['delta']):.3f}**",
                       f"{np.median(v['viol']):.0f} / {np.median(v['n_eq']):.0f}",
                       f"{np.median(v['dead']):.0f} / {np.median(v['total']):.0f}",
                       ("≥ " if never else "") + f"{100 * np.median(v['to_remove']):.1f} %"])
    return table(["jeu", "Δ (Chebyshev)", "équations violées", "unités éteintes (Sanchez)",
                    "exemples à retirer"], rows)

# Block 8: cibles (target of the hidden layers)

TARGET_SCHEMES = [
    ("y", "**`y` à chaque couche** *(retenu)*",
     lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["names"],
                             seed=ctx["seed"])),
    ("above", "demandes de la couche supérieure",
     lambda ctx: fit_demands(ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"])),
    ("err", "erreur de la règle du dessus",
     lambda ctx: fit_exceptions(ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"])),
]

def _c_simple(cfg, dataset, build, apply_pruning=True, prep=None):
    r = _oof_model(cfg, dataset, build, prep=prep, apply_pruning=apply_pruning)
    return dict(scores=r["scores"], bal=r["bal"], folds=r["folds"])

def cells_targets(cfg):
    return [(f"targets|{c}|{j}", f"{caption} · {DATASET_NAMES[j]}",
             lambda cfg, j=j, f=f: _c_simple(cfg, j, f))
            for c, caption, f in TARGET_SCHEMES for j in DATASET_KEYS]

def _render_rows(store, template, labels, prec=3, show_sign=False):
    """Render a table with one row per variant, one column per dataset and a mean column.

    `template` is a cell key with `{code}` and `{dataset}` placeholders; `labels` lists the
    `(code, label)` of the rows."""
    rows = []
    for code, caption in labels:
        cells = []
        for j in DATASET_KEYS:
            v = store.val(template.format(code=code, dataset=j))
            cells.append(m1(v["scores"], prec, show_sign) if v else "…")
        rows.append([caption] + cells
                      + [dataset_mean(store, template.format(code=code, dataset="{jeu}"))])
    return table(["variante"] + [DATASET_NAMES[j] for j in DATASET_KEYS] + ["moy"], rows)

def render_targets(cfg, store):
    return _render_rows(store, "targets|{code}|{dataset}", [(c, l) for c, l, _ in TARGET_SCHEMES])

# Block 9: switch (regimes of the switch b)

REGIMES = [
    ("position", "**position** (0 aux ET, 1 à la tête) = sans switch"),
    ("learned01", "appris, grille binaire `{0,1}`, objectif Δ"),
    ("learned6", "appris, grille `[0, .2, .4, .6, .8, 1]`, objectif Δ"),
    ("paper", "règle de l'article (`_step1_weights`)"),
    ("binary", "aléatoire binaire `{0,1}`, gelé"),
    ("uniform", "aléatoire `U[0,1]`, gelé"),
    ("half", "`b = 1/2` partout (zone morte de `equ`)"),
]

def _c_switch(cfg, dataset, regime):
    # the `b` values come back through the extras: a list filled in a worker process would
    # stay empty in the parent
    def fit_fn(ctx):
        m, bv = fit_switch(ctx["Ftr"], ctx["ytr"], regime, names=ctx["names"], seed=ctx["seed"])
        return m.predict_proba(ctx["Fte"]), dict(b=[float(v) for v in bv])

    r = scores_per_seed(dataset, cfg, fit_fn, with_balanced=(dataset == "bcw"))
    bs = [v for e in r["extras"] for v in e["b"]]
    return dict(scores=r["scores"], folds=r["folds"], b=[float(np.median(bs))] if bs else [])

def cells_switch(cfg):
    c_eff, suf = (cfg_seeds(cfg, QUICK_SEEDS) if cfg.quick else cfg), seeds_suffix(cfg)
    return [(f"switch|{c}|{j}{suf}", f"{caption} · {DATASET_NAMES[j]}",
             lambda _cfg, j=j, c=c, k=c_eff: _c_switch(k, j, c))
            for c, caption in REGIMES for j in DATASET_KEYS]

def render_switch(cfg, store):
    rows, suf = [], seeds_suffix(cfg)
    for code, caption in REGIMES:
        cells, bs = [], []
        for j in DATASET_KEYS:
            v = store.val(f"switch|{code}|{j}{suf}")
            cells.append(m1(v["scores"], show_sign=True) if v else "…")
            if v and v.get("b"):
                bs += v["b"]
        rows.append([caption] + cells + [dataset_mean(store, "switch|" + code + "|{dataset}" + suf),
                                          f"{np.median(bs):.2f}" if bs else "…"])
    return table(["régime de `b`"] + [DATASET_NAMES[j] for j in DATASET_KEYS] + ["moy", "`b` méd"], rows)

# Block 10: profondeur (depth)

def cells_depth(cfg):
    return [(f"depth|{p}|{j}", f"{p} couche(s) ET · {DATASET_NAMES[j]}",
             lambda cfg, j=j, p=p: _c_simple(
                 cfg, j, lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], sizes=[32] * p,
                                                 prune=False, names=ctx["names"],
                                                 seed=ctx["seed"])))
            for p in depths(cfg) for j in DATASET_KEYS]

def render_depth(cfg, store):
    # `--quick` drops depths but computes the kept cells as a full run does, so the keys
    # carry no suffix
    return _render_rows(store, "depth|{code}|{dataset}",
                       [(p, f"{p} couche(s) ET" + (" *(retenu)*" if p == 2 else ""))
                        for p in depths(cfg)])

# Block 11: variantes (ways of training the same network)

VARIANTS = [
    ("frozen32", "couches ET **aléatoires**, rien appris",
     lambda ctx: fit_random(ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"])),
    ("frozen128", "idem, largeur 128",
     lambda ctx: fit_random(ctx["Ftr"], ctx["ytr"], sizes=(128, 128), names=ctx["names"],
                               seed=ctx["seed"])),
    ("random", "crédit **tiré au sort**",
     lambda ctx: fit_credit(ctx["Ftr"], ctx["ytr"], "random", names=ctx["names"],
                            seed=ctx["seed"])),
    ("geo", "crédit **géométrique** (ancres tirées)",
     lambda ctx: fit_credit(ctx["Ftr"], ctx["ytr"], "geometry", names=ctx["names"],
                            seed=ctx["seed"])),
    ("perc", "**perceptron max-min** (ouvrir/fermer exact, sans `β`)",
     lambda ctx: fit_perceptron(ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"])),
    ("delta", "**crédit par Δ**",
     lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["names"],
                             seed=ctx["seed"])),
]

def cells_variants(cfg):
    c_eff, suf = (cfg_seeds(cfg, QUICK_SEEDS) if cfg.quick else cfg), seeds_suffix(cfg)
    return [(f"variants|{c}|{j}{suf}", f"{caption} · {DATASET_NAMES[j]}",
             lambda _cfg, j=j, f=f, k=c_eff: _c_simple(k, j, f, apply_pruning=False))
            for c, caption, f in VARIANTS for j in DATASET_KEYS]

def render_variants(cfg, store):
    return _render_rows(store, "variants|{code}|{dataset}" + seeds_suffix(cfg),
                       [(c, l) for c, l, _ in VARIANTS], show_sign=True)

# Block 12: reglages (sweep of the four settings, one axis at a time)

AXES = [
    ("K", "unités créditées par exemple (`K`)", [1, 2, 3, 4], 2,
     lambda v: dict(k=v)),
    ("E", "époques", [1, 3, 5, 8], 5, lambda v: dict(epochs=v)),
    ("D", "couches ET", [1, 2, 3, 4, 5], 2, lambda v: dict(sizes=[32] * v)),
    ("W", "largeur (plafond d'unités)", [8, 16, 32, 64], 32, lambda v: dict(sizes=[v, v])),
]

def cells_settings(cfg):
    out = []
    for code, _, values, default, kwfn in AXES:
        for v in axis_values(cfg, values, default):
            for j in DATASET_KEYS:
                out.append((f"settings|{code}={v}|{j}", f"{code}={v} · {DATASET_NAMES[j]}",
                            # `prune=False`: `_c_simple` already prunes, as in blocks `cibles`
                            # and `profondeur`
                            lambda cfg, j=j, kw=kwfn(v): _c_simple(
                                cfg, j, lambda ctx: V2Delta.fit(
                                    ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["names"],
                                    seed=ctx["seed"], **kw))))
    return out

def render_settings(cfg, store):
    rows = []
    for code, caption, values, default, _ in AXES:
        for v in axis_values(cfg, values, default):
            label = f"{caption} = **{v}** *(retenu)*" if v == default else f"{caption} = {v}"
            cells = [m1(x["scores"]) if (x := store.val(f"settings|{code}={v}|{j}")) else "…"
                        for j in DATASET_KEYS]
            rows.append([label] + cells
                          + [dataset_mean(store, "settings|" + f"{code}={v}" + "|{dataset}")])
    return table(["réglage"] + [DATASET_NAMES[j] for j in DATASET_KEYS] + ["moy"], rows)

# Block 13: regles (learned rules, on the first fold of seed 0)

def _c_rules(cfg, dataset):
    X, y, task, names = raw_dataset(dataset)
    tr, te = make_folds(task, y, 0, cfg.folds)[0]
    Fa, Fb, nm = prepare(dataset, X[tr], X[te], names)
    m = V2Delta.fit(Fa, y[tr], names=nm, seed=0)
    return dict(rules=[[float(b), int(n), float(p), str(t)] for b, n, p, t
                        in m.coverage(Fa, y[tr])],
                fidelity=float(m.rule_fidelity(Fa)),
                test_fidelity=float(m.rule_fidelity(Fb)),
                score=float(score(task, y[te], m.predict_proba(Fb))))

def cells_rules(cfg):
    return [(f"rules|{j}", f"{DATASET_NAMES[j]} · règles apprises",
             lambda cfg, j=j: _c_rules(cfg, j)) for j in LOGIC_DATASETS]

def render_rules(cfg, store):
    rows = []
    for j in LOGIC_DATASETS:
        v = store.val(f"rules|{j}")
        rows.append("")
        if not v:
            rows += [f"**{DATASET_NAMES[j]}** — …", ""]
            continue
        rows += [f"**{DATASET_NAMES[j]}** — {len(v['rules'])} règles · fidélité de la lecture "
                   f"{v['fidelity']:.3f} (train) et {v['test_fidelity']:.3f} (test du pli) · "
                   f"score du pli {v['score']:.3f}", ""]
        rows += table(["couverture", "précision", "B", "règle"],
                          [[n, f"{p:.2f}", f"{b:.2f}", f"`{t}`"] for b, n, p, t in v["rules"]])
    return rows

# Block 14: fuzzification (encodings of BCW)

ENCODINGS = [
    ("q3x", "3 degrés, quantiles extrêmes",
     lambda c, a, b, n: degrees(a, b, n, 3, [0, 50, 100])),
    ("p3", "3 degrés, `p20/p50/p80` *(défaut du dépôt)*",
     lambda c, a, b, n: fuzzify_train_test(a, b, n)),
    ("q5", "5 degrés", lambda c, a, b, n: degrees(a, b, n, 5)),
    ("q7", "7 degrés", lambda c, a, b, n: degrees(a, b, n, 7)),
    ("q9", "9 degrés", lambda c, a, b, n: degrees(a, b, n, 9)),
    ("raw", "variables brutes (min-max du train)",
     lambda c, a, b, n: normalised_raw(a, b, n)),
]
REFERENCE_ENCODING = "p3"

def _c_fuzz(cfg, prepfn):
    X, y, task, names = raw_dataset("bcw")

    def unit(seed, tr, te):
        Fa, Fb, nm = prepfn("bcw", X[tr], X[te], names)
        m = V2Delta.fit(Fa, y[tr], names=nm, seed=seed)
        return (m.predict_proba(Fb), int(len(m.B)), _literals_per_clause(m),
                non_isolable_share(Fa, y[tr]) if seed == 0 else None)

    units, outputs = per_unit(cfg, "bcw", unit)
    pred = np.zeros((cfg.seeds, len(y)))
    non_isolable, rules, literals = [], [], []
    for (g, _, te), (p, n_rules, n_literals, share) in zip(units, outputs):
        pred[g, te] = p
        rules.append(n_rules)
        literals.append(n_literals)
        if share is not None:
            non_isolable.append(float(share))
    return dict(scores=[float(score(task, y, pred[g])) for g in range(cfg.seeds)],
                bal=[float(balanced_acc(y, (pred[g] >= 0.5).astype(float)))
                     for g in range(cfg.seeds)],
                folds=[float(score(task, y[te], pred[g][te])) for g, _, te in units],
                non_isolable=non_isolable, rules=rules, literals=literals)

def _c_fuzz_check(cfg):
    """Return the largest gap between `degrees(., 3, [20, 50, 80])` and `fuzzify_train_test`,
    on the first fold of seed 0. Expected: 0."""
    X, y, task, names = raw_dataset("bcw")
    tr, te = make_folds(task, y, 0, cfg.folds)[0]
    a1, b1, _ = fuzzify_train_test(X[tr], X[te], names)
    a2, b2, _ = degrees(X[tr], X[te], names, 3, [20, 50, 80])
    return dict(gap=float(max(np.abs(a1 - a2).max(), np.abs(b1 - b2).max())))

def cells_fuzz(cfg):
    return [("fuzz|check", "contrôle : `degrees(3, p20/p50/p80)` ≡ `fuzzify_train_test`",
             _c_fuzz_check)] + \
           [(f"fuzz|{c}", f"BCW · {caption}", lambda cfg, f=f: _c_fuzz(cfg, f))
            for c, caption, f in ENCODINGS]

def render_fuzz(cfg, store):
    ctrl = store.val("fuzz|check")
    head = [f"Contrôle d'encodage : écart maximal entre `degrees(3, p20/p50/p80)` et "
            f"`fuzzify_train_test` = **{ctrl['gap']:.1e}** (attendu 0)." if ctrl else
            "Contrôle d'encodage : …", ""]
    ref = store.val(f"fuzz|{REFERENCE_ENCODING}")
    rows = []
    for code, caption, _ in ENCODINGS:
        v = store.val(f"fuzz|{code}")
        if not v:
            rows.append([caption, "…", "…", "…", "…", "…"])
            continue
        if ref and code != REFERENCE_ENCODING and len(v["folds"]) == len(ref["folds"]):
            a, b = np.array(v["folds"]), np.array(ref["folds"])
            _, p = wilcoxon(a, b)
            paired = f"{int((a > b).sum())} / {len(a)} · p = {fmt_p(p)}"
        else:
            paired = "*(référence)*" if code == REFERENCE_ENCODING else "…"
        rows.append([caption, med(v["scores"]), med(v["bal"]),
                       f"{100 * np.median(v['non_isolable']):.1f} %" if v["non_isolable"] else "—",
                       f"{np.median(v['rules']):.0f} × {np.median(v['literals']):.1f}", paired])
    return head + table(["encodage de BCW", "acc", "acc équilibrée",
                           "positifs non isolables", "règles × littéraux",
                           "plis gagnés vs défaut"], rows)

# Block 15: real (real datasets, against CART)

REAL_MODELS = ["v2d", "cart", "cartcv"]

def _c_real(cfg, dataset, m):
    r = scores_per_seed(dataset, cfg, lambda ctx: _fit_model(ctx, m), with_balanced=True)
    return dict(scores=r["scores"], bal=r["bal"], folds=r["folds"],
                times=[float(e["t"]) for e in r["extras"]])

def cells_real(cfg):
    return [(f"real|{j}|{m}", f"{DATASET_NAMES[j]} · {MODELS[m][0]}",
             lambda cfg, j=j, m=m: _c_real(cfg, j, m))
            for j in REAL_BLOCK_DATASETS for m in REAL_MODELS]

def render_real(cfg, store):
    rows, means = [], {m: [] for m in REAL_MODELS}
    for j in REAL_BLOCK_DATASETS:
        X, y, _, _ = raw_dataset(j)
        cells = []
        for m in REAL_MODELS:
            v = store.val(f"real|{j}|{m}")
            if not v:
                cells.append("…" if store.error(f"real|{j}|{m}") is None else "**erreur**")
                continue
            cells.append(f"{med(v['scores'])} ({m1(v['bal'])})")
            means[m].append(float(np.median(v["scores"])))
        rows.append([f"**{DATASET_NAMES[j]}**", f"{len(y)} × {X.shape[1]}",
                       f"{100 * float(np.mean(y)):.0f} %"] + cells)
    rows.append(["**moyenne**", "", ""] + [f"**{np.mean(means[m]):.3f}**" if
                                             len(means[m]) == len(REAL_BLOCK_DATASETS) else "…"
                                             for m in REAL_MODELS])
    return table(["jeu", "lignes × variables", "positifs"]
                   + [MODELS[m][0] for m in REAL_MODELS], rows)

# Block registry

register("benchmark", "Le banc", cells_benchmark, render_benchmark,
           "Les modèles du dépôt, en validation croisée. Médiane ± écart-type des scores hors "
           "pli, sur les graines. R² sur la cible continue de XNOR, accuracy ailleurs, plus "
           "l'accuracy équilibrée entre parenthèses sur BCW, qui est déséquilibré.")
register("paired", "Comparaison appariée à CART", cells_paired, render_paired,
           "Les deux modèles voient EXACTEMENT les mêmes plis. La comparaison est appariée AU "
           "NIVEAU DU PLI — `seeds × folds` couples, au lieu d'une paire par graine — et testée "
           "par les rangs signés de Wilcoxon, qui ne suppose pas la normalité des écarts. La "
           "dernière colonne donne la dispersion du nombre de règles après élagage.")
register("pruning", "L'élagage", cells_pruning, render_pruning,
           "Le même ajustement, lu avant et après `prune()`. Le critère ne regarde que le pli "
           "d'entraînement ; le score est mesuré hors pli.")
register("timing", "Le coût de calcul", cells_timing, render_timing,
           "Temps d'AJUSTEMENT seul (ni chargement, ni prédiction), médiane par pli, en secondes. "
           "Repris du bloc `banc` quand il a déjà été calculé (mesuré alors en parallèle, sous "
           "son `--jobs`), sinon mesuré en séquentiel sur les plis de la graine 0, quelle que "
           "soit la valeur de `--jobs`. Une seule machine, un seul fil BLAS : à lire en ordres "
           "de grandeur.")
register("head", "Sanchez contre Chebyshev à la tête", cells_head, render_head,
           "Les DEUX solutions du même système `U ∘ B = y`, sur les activations réellement "
           "apprises : les couches ET sont identiques, seule la résolution de la tête change. "
           "Une unité « éteinte » est une unité dont la certitude `B` est nulle — elle ne peut "
           "plus jamais gagner le `max` de la tête.")
register("literals", "Les littéraux", cells_literals, render_literals,
           "Sans les littéraux `[x, 1−x]` le réseau est exactement antitone, et la largeur n'y "
           "peut rien. Chaque ligne est une architecture, `b` fixé par position ou appris.")
register("consistency", "La cohérence du système de tête", cells_consistency, render_consistency,
           "`Δ` est le résidu de la meilleure approximation de Chebyshev : `Δ = 0` signifie "
           "système cohérent, et dans ce cas les deux solutions coïncident. La dernière colonne "
           "retire itérativement l'exemple le plus violé jusqu'à la cohérence ; `≥` signale que "
           "le plafond de 25 % a été atteint sans qu'elle le soit.")
register("targets", "La cible des couches cachées", cells_targets, render_targets,
           "Trois manières de dire à une couche cachée ce qu'elle doit faire, tout le reste tenu "
           "fixe. Les deux alternatives sont reconstruites (`experiments/variants.py`) : leur "
           "code d'origine avait été retiré du dépôt.")
register("switch", "Les sept régimes de l'interrupteur", cells_switch, render_switch,
           "Architecture `[2n, 32, 32, 1]`, tout le reste identique ; seule l'origine de `b` "
           "change.")
register("depth", "La profondeur", cells_depth, render_depth,
           "De 1 à 5 couches ET de 32 unités, avec élagage, pour que la comparaison entre "
           "profondeurs se fasse à protocole constant.")
register("variants", "Six manières d'entraîner le même réseau", cells_variants, render_variants,
           "Socle identique — même architecture, même neurone, même tête de Chebyshev, mêmes "
           "littéraux. Seule change la façon dont les unités apprennent. Mesuré SANS élagage. "
           "Les cinq témoins sont reconstruits dans `experiments/variants.py`.")
register("settings", "Balayage des quatre réglages", cells_settings, render_settings,
           "Un axe à la fois, tout le reste inchangé. Les quatre valeurs sont déclarées avant "
           "l'expérience ; ce balayage vérifie après coup qu'elles ne sont pas arbitraires.")
register("rules", "Les règles apprises", cells_rules, render_rules,
           "Sortie de la lecture sur le pli d'entraînement, graine 0, premier pli, après "
           "élagage. La couverture d'une règle est le nombre d'exemples qu'elle explique, sa "
           "précision la part de positifs parmi eux. La fidélité doit valoir 1.000 : la lecture "
           "est une identité, pas une approximation.")
register("fuzzification", "Ce que la fuzzification coûte", cells_fuzz, render_fuzz,
           "Six encodages des neuf variables de BCW, tous estimés sur le pli d'entraînement "
           "seul. « Positifs non isolables » est la part des exemples positifs qu'aucune clause "
           "exacte ne sépare de tous les négatifs. La dernière colonne compare chaque encodage à "
           "l'encodage par défaut, pli par pli.")
register("real", "Six jeux de données réelles", cells_real, render_real,
           "V2-Δ sans aucun réglage par jeu, contre CART aux défauts de scikit-learn et CART dont "
           "la profondeur est choisie par validation croisée sur le pli d'entraînement. Variables "
           "numériques encodées en trois degrés (percentiles 20/50/80 du pli d'entraînement), "
           "variables catégorielles en indicatrices ; CART reçoit les variables brutes. Taux de "
           "bonne classification, médiane ± écart-type sur les graines, et entre parenthèses la "
           "médiane du taux équilibré.")

# Markdown rendering

def intro(cfg, name):
    """Return the introduction of block `name`, followed by what `--quick` reduces in it."""
    txt = BLOCKS[name]["intro"]
    if not getattr(cfg, "rapide", False):
        return txt
    if name == "depth":
        return txt + (" **Calculé en MODE RAPIDE** (`--quick`) : profondeurs "
                      + ", ".join(str(p) for p in depths(cfg))
                      + f" au lieu de 1 à 5 ; {cfg.seeds} graines et {cfg.folds} plis inchangés. "
                      "Les cellules gardées sont celles d'un run complet, au bit près.")
    if name == "settings":
        return txt + (" **Calculé en MODE RAPIDE** (`--quick`) : trois valeurs par axe — la plus "
                      "petite, la retenue, la plus grande — au lieu de la grille complète ("
                      + " ; ".join(f"`{code}` ∈ " + ", ".join(str(x) for x in
                                                              axis_values(cfg, val, default))
                                   for code, _, val, default, _ in AXES)
                      + f"), à {cfg.seeds} graines et {cfg.folds} plis inchangés.")
    if name in ("variants", "switch"):
        return txt + (f" **Calculé en MODE RAPIDE** (`--quick`) : {QUICK_SEEDS} graines (0 à "
                      f"{QUICK_SEEDS - 1}) au lieu de {cfg.seeds}, TOUTES les lignes "
                      f"conservées — c'est l'écart entre lignes qui porte la conclusion — et "
                      f"{cfg.folds} plis inchangés. Ces cellules portent le suffixe "
                      f"`|g{QUICK_SEEDS}` dans le store, donc elles ne se mélangent jamais à "
                      "celles d'un run complet.")
    return txt

def duration(s):
    h, r = divmod(int(s), 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

def write_markdown(cfg, store):
    rows = [
        f"# Toutes les mesures du rapport, en validation croisée à {cfg.folds} plis", "",
        f"Produit par `experiments/cv_benchmark.py` — **{cfg.folds} plis**, **{cfg.seeds} graine"
        f"{'s' if cfg.seeds > 1 else ''}** de modèle (0 à {cfg.seeds - 1}).", "",
        "**Protocole.** Pour chaque graine, le jeu ENTIER est découpé en "
        f"{cfg.folds} plis (`StratifiedKFold` en classification, `KFold` sur XNOR dont la cible "
        "est continue), `shuffle=True`, `random_state` = la graine. On parcourt les plis, on "
        "concatène les prédictions HORS PLI et on calcule UN score sur l'échantillon entier. "
        f"Les {cfg.seeds} scores ainsi obtenus donnent la médiane et l'écart-type reportés. "
        "Chaque exemple est donc prédit exactement une fois par graine, par un modèle qui ne l'a "
        "jamais vu.", "",
        "**Construction des variables.** Elle est refaite DANS CHAQUE PLI, sur le pli "
        "d'entraînement seul. Seul BCW a des paramètres à estimer : ses percentiles 20/50/80 et "
        "ses bornes sont calculés sur les plis d'entraînement, le pli de test étant clipé sur ces "
        "bornes puis passé dans les mêmes fonctions (`common.data.fuzzify_train_test`). Les "
        "autres jeux n'ont pas de paramètre à estimer — indicatrices pour MONK et TicTacToe, "
        "entrées déjà dans [0,1] pour XNOR. Aucune information de test n'entre dans la "
        "construction des variables.", "",
        "**Lecture des cellules.** `…` = pas encore calculé, `**error**` = cellule en échec "
        "(trace en fin de bloc). Le fichier est réécrit après chaque cellule.", "",
        f"**Calcul.** Les {cfg.seeds} × {cfg.folds} couples (graine, pli) de chaque cellule sont "
        "indépendants et calculés en parallèle sur "
        + ("tous les cœurs de la machine" if cfg.jobs < 0 else f"{cfg.jobs} processus")
        + " (`--jobs`), À L'INTÉRIEUR de la cellule : les prédictions hors pli sont recollées par "
        "leurs indices, donc les scores sont ceux du calcul séquentiel, au bit près. Le bloc "
        "`timing` mesure ses propres temps en séquentiel."
        + (" **MODE RAPIDE actif** (`--quick`) : les blocs `profondeur`, `settings`, `variants` "
           "et `switch` tournent sur des grilles réduites, chacun le dit dans son chapeau ; tous "
           "les autres blocs sont ceux d'un run complet." if cfg.quick else ""), "",
        "---", "",
    ]
    for name in cfg.blocks:
        b = BLOCKS[name]
        rows += [f"## {b['title']}", "", f"*Bloc `{name}`.* {intro(cfg, name)}", ""]
        try:
            rows += b["render"](cfg, store)
        except Exception:
            rows += ["> rendu impossible :", "", "```", traceback.format_exc(), "```"]
        errors = [(key, store.error(key)) for key, _, _ in b["cells"](cfg)
                   if store.error(key) is not None]
        if errors:
            rows += ["", f"**{len(errors)} cellule(s) en erreur :**", ""]
            for key, err in errors:
                last = [l for l in str(err).strip().splitlines() if l.strip()][-1]
                rows.append(f"- `{key}` — `{last}`")
        rows += ["", "---", ""]
    text = "\n".join(rows).rstrip() + "\n"
    if cfg.out:
        folder = os.path.dirname(os.path.abspath(cfg.out))
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = cfg.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, cfg.out)
    return text

# Driver

def main():
    ap = argparse.ArgumentParser(
        description="Every measurement of the report, in stratified cross-validation.")
    ap.add_argument("--blocks", nargs="+", default=list(BLOCKS), choices=list(BLOCKS), metavar="BLOCK",
                    help=f"blocks to compute, among {list(BLOCKS)} (default: all)")
    ap.add_argument("--seeds", type=int, default=5, help="number of model seeds (default 5)")
    ap.add_argument("--folds", type=int, default=5, help="number of folds (default 5)")
    ap.add_argument("--jobs", type=int, default=-1,
                    help="worker processes, spread over the (seed, fold) units inside each "
                         "cell (default -1: all cores; 1: sequential, for debugging). The "
                         "results do not depend on this number")
    ap.add_argument("--quick", action="store_true",
                    help="reduce the grids of the exploratory blocks only (profondeur, "
                         "reglages, variantes, switch); the blocks used in the body of the "
                         "report are unchanged")
    ap.add_argument("--cells", nargs="+", default=None, metavar="PATTERN",
                    help="compute only the cells whose key matches one of the patterns "
                         "(shell wildcards, e.g. `banc|monk1|*`); the rendering stays complete")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "CV_BENCHMARK.md"),
                    help="output Markdown file (default: results/CV_BENCHMARK.md)")
    ap.add_argument("--store", default=os.path.join(ROOT, "results", "cv_benchmark.json"),
                    help="resumable JSON store (default: results/cv_benchmark.json)")
    ap.add_argument("--retry-errors", action="store_true",
                    help="recompute the cells stored as errors")
    cfg = ap.parse_args()

    global STORE
    jobs = cfg.jobs or 1         # `--jobs 0` is read as sequential
    protocol.set_jobs(jobs)
    # the key prefix holds the protocol, so several protocols can share one store
    STORE = Store(cfg.store, f"s{cfg.seeds}f{cfg.folds}")

    tasks = [(name, c) for name in cfg.blocks for c in BLOCKS[name]["cells"](cfg)]
    if cfg.cells:
        tasks = [(name, c) for name, c in tasks
                  if any(fnmatch.fnmatch(c[0], pattern) for pattern in cfg.cells)]
    total = len(tasks)
    print(f"# cv_benchmark — {cfg.folds} plis, {cfg.seeds} graines, {len(cfg.blocks)} bloc(s), "
          f"{total} cellule(s)\n"
          f"  jobs   {'tous les cœurs' if jobs < 0 else jobs} "
          f"(couples graine×pli, dans la cellule)"
          + ("  ·  MODE RAPIDE" if cfg.quick else "") + "\n"
          f"  store  {cfg.store}\n  sortie {cfg.out}", flush=True)
    write_markdown(cfg, STORE)          # write the file before the first cell is computed

    start, done, skipped, failed = time.time(), 0, 0, 0
    for i, (name, (key, label, fn)) in enumerate(tasks, 1):
        if STORE.has(key) and not (cfg.retry_errors and STORE.error(key) is not None):
            skipped += 1
            print(f"[{i:4d}/{total}] {key:<44} déjà fait", flush=True)
            continue
        t0 = time.time()
        try:
            STORE.write(key, True, fn(cfg))
            state, done = "ok", done + 1
        except Exception:
            trace = traceback.format_exc()
            STORE.write(key, False, trace)
            state, failed = "ERREUR", failed + 1
            print(f"\n!! {key} — {label}\n{trace}", flush=True)
        write_markdown(cfg, STORE)
        print(f"[{i:4d}/{total}] {key:<44} {state:>7}  {time.time() - t0:8.1f}s  "
              f"(total {duration(time.time() - start)})", flush=True)

    write_markdown(cfg, STORE)
    print(f"\n→ {done} calculée(s), {skipped} reprise(s), {failed} en erreur — "
          f"{duration(time.time() - start)}\n→ écrit dans {cfg.out}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
