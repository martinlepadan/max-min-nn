"""Cross-validation benchmark: every measurement of the report, in 15 blocks.

    python -m experiments.cv_benchmark                                # all blocks
    python -m experiments.cv_benchmark --blocks benchmark paired pruning   # selected blocks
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

# Block 1: benchmark (model comparison)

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
    return [(f"benchmark|{j}|{m}", f"{DATASET_NAMES[j]} / {MODELS[m][0]}",
             lambda cfg, j=j, m=m: _c_benchmark(cfg, j, m))
            for j in DATASET_KEYS for m in BENCHMARK_MODELS]

def render_benchmark(cfg, store):
    rows, means = [], {m: [] for m in BENCHMARK_MODELS}
    accuracies = {m: [] for m in BENCHMARK_MODELS}        # classification datasets only
    classification = [j for j in DATASET_KEYS if raw_dataset(j)[2] != "regression"]
    for j in DATASET_KEYS:
        _, _, task, _ = raw_dataset(j)
        cells = []
        for m in BENCHMARK_MODELS:
            v = store.val(f"benchmark|{j}|{m}")
            if not v:
                cells.append("..." if store.error(f"benchmark|{j}|{m}") is None else "**error**")
                continue
            text = med(v["scores"])
            if v.get("bal"):
                text += f" ({med(v['bal'])})"
            cells.append(text)
            means[m].append(float(np.median(v["scores"])))
            if task != "regression":
                accuracies[m].append(float(np.median(v["scores"])))
        rows.append([f"**{DATASET_NAMES[j]}**", "R²" if task == "regression" else "acc"] + cells)
    rows.append(["**mean**", "R² and acc"]
                + [f"**{np.mean(means[m]):.3f}**" if len(means[m]) == len(DATASET_KEYS)
                   else "..." for m in BENCHMARK_MODELS])
    rows.append(["**mean without XNOR**", "acc"]
                + [f"**{np.mean(accuracies[m]):.3f}**" if len(accuracies[m]) == len(classification)
                   else "..." for m in BENCHMARK_MODELS])
    return table(["dataset", "metric"] + [MODELS[m][0] for m in BENCHMARK_MODELS], rows)

# Block 2: paired (paired comparison with CART)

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
    return [(f"paired|{j}", f"{DATASET_NAMES[j]} / V2-Δ vs CART",
             lambda cfg, j=j: _c_paired(cfg, j)) for j in DATASET_KEYS]

def render_paired(cfg, store):
    rows = []
    for j in DATASET_KEYS:
        v = store.val(f"paired|{j}")
        if not v:
            rows.append([f"**{DATASET_NAMES[j]}**", "...", "...", "...", "...", "..."])
            continue
        a, c = np.array(v["v2d"]), np.array(v["cart"])
        wins = int((a > c).sum())
        stat, p = wilcoxon(a, c)
        rows.append([f"**{DATASET_NAMES[j]}**", f"{wins} / {len(a)}", f"{np.mean(a - c):+.3f}",
                       f"{stat:.1f}" if np.isfinite(stat) else "-", fmt_p(p),
                       f"{np.median(v['rules']):.0f} ±{np.std(v['rules']):.2f}"])
    return table(["dataset", "folds won", "mean difference", "Wilcoxon", "p", "rules"], rows)

# Block 3: pruning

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
    return [(f"pruning|{j}", f"{DATASET_NAMES[j]} / before and after pruning",
             lambda cfg, j=j: _c_pruning(cfg, j)) for j in DATASET_KEYS]

def render_pruning(cfg, store):
    rows, av, ap = [], [], []
    for j in DATASET_KEYS:
        v = store.val(f"pruning|{j}")
        if not v:
            rows.append([f"**{DATASET_NAMES[j]}**", "...", "...", "...", "..."])
            continue
        av.append(float(np.median(v["before"])))
        ap.append(float(np.median(v["after"])))
        rows.append([f"**{DATASET_NAMES[j]}**",
                       f"{np.median(v['u_before']):.0f} to **{np.median(v['u_after']):.0f}**",
                       f"{np.median(v['l_before']):.1f} to **{np.median(v['l_after']):.1f}**",
                       med(v["before"]), f"**{med(v['after'])}**"])
    if len(av) == len(DATASET_KEYS):
        rows.append(["**mean**", "", "", f"**{np.mean(av):.3f}**", f"**{np.mean(ap):.3f}**"])
    return table(["dataset", "units", "literals/clause", "score before", "score after"], rows)

# Block 4: timing (fit time)

def _c_timing(cfg, dataset, m):
    """Return the fit times of model `m` on dataset `dataset`.

    Reuses the times stored by block `benchmark` when present (measured under its `--jobs` setting).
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
    return dict(times=times, source="measured (seed 0)")

def cells_timing(cfg):
    return [(f"timing|{j}|{m}", f"{DATASET_NAMES[j]} / {MODELS[m][0]}",
             lambda cfg, j=j, m=m: _c_timing(cfg, j, m))
            for j in DATASET_KEYS for m in BENCHMARK_MODELS]

def render_timing(cfg, store):
    rows = []
    for j in DATASET_KEYS:
        cells = []
        for m in BENCHMARK_MODELS:
            v = store.val(f"timing|{j}|{m}")
            if not v or not v.get("times"):
                cells.append("...")
                continue
            t = float(np.median(v["times"]))
            cells.append("<0.01" if t < 0.01 else f"{t:.2f}")
        rows.append([f"**{DATASET_NAMES[j]}**"] + cells)
    return table(["dataset"] + [MODELS[m][0] for m in BENCHMARK_MODELS], rows)

# Block 5: head (Sanchez vs Chebyshev at the head)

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
    return [(f"head|{j}", f"{DATASET_NAMES[j]} / Sanchez vs Chebyshev",
             lambda cfg, j=j: _c_head(cfg, j)) for j in DATASET_KEYS]

def render_head(cfg, store):
    rows = []
    for j in DATASET_KEYS:
        v = store.val(f"head|{j}")
        if not v:
            rows.append([f"**{DATASET_NAMES[j]}**", "...", "...", "...", "..."])
            continue
        n = np.median(v["total"])
        rows.append([f"**{DATASET_NAMES[j]}**",
                       f"{np.median(v['dead_s']):.0f} / {n:.0f}", med(v["sanchez"], show_sign=True),
                       f"{np.median(v['dead_c']):.0f} / {n:.0f}",
                       f"**{med(v['chebyshev'], show_sign=True)}**"])
    return table(["dataset", "dead units (Sanchez)", "Sanchez score",
                    "dead units (Chebyshev)", "Chebyshev score"], rows)

# Block 6: literals (with and without literals)

LITERAL_CONFIGS = [
    ("with", "**with** literals, `[32,32]`, `b` by position", dict(sizes=[32, 32], signed=True,
                                                                  b_mode="position")),
    ("s32", "without literals, `[32]`, `b` learned", dict(sizes=[32], signed=False,
                                                          b_mode="learned")),
    ("s32168p", "without literals, `[32,16,8]`, `b` by position", dict(sizes=[32, 16, 8],
                                                                       signed=False,
                                                                       b_mode="position")),
    ("s3216", "without literals, `[32,16]`, `b` learned", dict(sizes=[32, 16], signed=False,
                                                               b_mode="learned")),
    ("s32168", "without literals, `[32,16,8]`, `b` learned", dict(sizes=[32, 16, 8], signed=False,
                                                                  b_mode="learned")),
    ("s163216", "without literals, `[16,32,16]`, `b` learned", dict(sizes=[16, 32, 16],
                                                                    signed=False,
                                                                    b_mode="learned")),
    ("s24", "without literals, `[24,24,24,24]`, `b` learned", dict(sizes=[24] * 4, signed=False,
                                                                   b_mode="learned")),
]

def _c_literals(cfg, dataset, kw):
    r = _oof_model(cfg, dataset, lambda ctx: V2Deep.fit(
        ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"], **kw), apply_pruning=False)
    return dict(scores=r["scores"], folds=r["folds"])

def cells_literals(cfg):
    return [(f"literals|{c}|{j}", f"{caption} / {DATASET_NAMES[j]}",
             lambda cfg, j=j, kw=kw: _c_literals(cfg, j, kw))
            for c, caption, kw in LITERAL_CONFIGS for j in DATASET_KEYS]

def render_literals(cfg, store):
    rows = []
    for c, caption, _ in LITERAL_CONFIGS:
        rows.append([caption] + [m1(v["scores"], show_sign=True) if
                               (v := store.val(f"literals|{c}|{j}")) else "..." for j in DATASET_KEYS]
                      + [dataset_mean(store, "literals|" + c + "|{dataset}")])
    return table(["configuration"] + [DATASET_NAMES[j] for j in DATASET_KEYS] + ["mean"], rows)

# Block 7: consistency (consistency of the head system)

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
    return [(f"consistency|{j}", f"{DATASET_NAMES[j]} / consistency of the head system",
             lambda cfg, j=j: _c_consistency(cfg, j)) for j in DATASET_KEYS]

def render_consistency(cfg, store):
    rows = []
    for j in DATASET_KEYS:
        v = store.val(f"consistency|{j}")
        if not v:
            rows.append([f"**{DATASET_NAMES[j]}**", "...", "...", "...", "..."])
            continue
        never = not all(v["reached"])
        rows.append([f"**{DATASET_NAMES[j]}**", f"**{np.median(v['delta']):.3f}**",
                       f"{np.median(v['viol']):.0f} / {np.median(v['n_eq']):.0f}",
                       f"{np.median(v['dead']):.0f} / {np.median(v['total']):.0f}",
                       ("≥ " if never else "") + f"{100 * np.median(v['to_remove']):.1f}%"])
    return table(["dataset", "Δ (Chebyshev)", "violated equations", "dead units (Sanchez)",
                    "examples to remove"], rows)

# Block 8: targets (target of the hidden layers)

TARGET_SCHEMES = [
    ("y", "**`y` at every layer** *(retained)*",
     lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["names"],
                             seed=ctx["seed"])),
    ("above", "demands of the layer above",
     lambda ctx: fit_demands(ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"])),
    ("err", "error of the rule above",
     lambda ctx: fit_exceptions(ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"])),
]

def _c_simple(cfg, dataset, build, apply_pruning=True, prep=None):
    r = _oof_model(cfg, dataset, build, prep=prep, apply_pruning=apply_pruning)
    return dict(scores=r["scores"], bal=r["bal"], folds=r["folds"])

def cells_targets(cfg):
    return [(f"targets|{c}|{j}", f"{caption} / {DATASET_NAMES[j]}",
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
            cells.append(m1(v["scores"], prec, show_sign) if v else "...")
        rows.append([caption] + cells
                      + [dataset_mean(store, template.format(code=code, dataset="{dataset}"))])
    return table(["variant"] + [DATASET_NAMES[j] for j in DATASET_KEYS] + ["mean"], rows)

def render_targets(cfg, store):
    return _render_rows(store, "targets|{code}|{dataset}", [(c, l) for c, l, _ in TARGET_SCHEMES])

# Block 9: switch (regimes of the switch b)

REGIMES = [
    ("position", "**position** (0 at the AND layers, 1 at the head) = no switch"),
    ("learned01", "learned, binary grid `{0,1}`, Δ objective"),
    ("learned6", "learned, grid `[0, .2, .4, .6, .8, 1]`, Δ objective"),
    ("paper", "rule from the paper (`_step1_weights`)"),
    ("binary", "random binary `{0,1}`, frozen"),
    ("uniform", "random `U[0,1]`, frozen"),
    ("half", "`b = 1/2` everywhere (dead zone of `equ`)"),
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
    return [(f"switch|{c}|{j}{suf}", f"{caption} / {DATASET_NAMES[j]}",
             lambda _cfg, j=j, c=c, k=c_eff: _c_switch(k, j, c))
            for c, caption in REGIMES for j in DATASET_KEYS]

def render_switch(cfg, store):
    rows, suf = [], seeds_suffix(cfg)
    for code, caption in REGIMES:
        cells, bs = [], []
        for j in DATASET_KEYS:
            v = store.val(f"switch|{code}|{j}{suf}")
            cells.append(m1(v["scores"], show_sign=True) if v else "...")
            if v and v.get("b"):
                bs += v["b"]
        rows.append([caption] + cells + [dataset_mean(store, "switch|" + code + "|{dataset}" + suf),
                                          f"{np.median(bs):.2f}" if bs else "..."])
    return table(["regime of `b`"] + [DATASET_NAMES[j] for j in DATASET_KEYS] + ["mean", "median `b`"], rows)

# Block 10: depth

def cells_depth(cfg):
    return [(f"depth|{p}|{j}", f"{p} AND layer(s) / {DATASET_NAMES[j]}",
             lambda cfg, j=j, p=p: _c_simple(
                 cfg, j, lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], sizes=[32] * p,
                                                 prune=False, names=ctx["names"],
                                                 seed=ctx["seed"])))
            for p in depths(cfg) for j in DATASET_KEYS]

def render_depth(cfg, store):
    # `--quick` drops depths but computes the kept cells as a full run does, so the keys
    # carry no suffix
    return _render_rows(store, "depth|{code}|{dataset}",
                       [(p, f"{p} AND layer(s)" + (" *(retained)*" if p == 2 else ""))
                        for p in depths(cfg)])

# Block 11: variants (ways of training the same network)

VARIANTS = [
    ("frozen32", "**random** AND layers, nothing learned",
     lambda ctx: fit_random(ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"])),
    ("frozen128", "the same, width 128",
     lambda ctx: fit_random(ctx["Ftr"], ctx["ytr"], sizes=(128, 128), names=ctx["names"],
                               seed=ctx["seed"])),
    ("random", "credit **drawn at random**",
     lambda ctx: fit_credit(ctx["Ftr"], ctx["ytr"], "random", names=ctx["names"],
                            seed=ctx["seed"])),
    ("geo", "**geometric** credit (anchors drawn at random)",
     lambda ctx: fit_credit(ctx["Ftr"], ctx["ytr"], "geometry", names=ctx["names"],
                            seed=ctx["seed"])),
    ("perc", "**max-min perceptron** (exact open/close, no `β`)",
     lambda ctx: fit_perceptron(ctx["Ftr"], ctx["ytr"], names=ctx["names"], seed=ctx["seed"])),
    ("delta", "**Δ credit**",
     lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["names"],
                             seed=ctx["seed"])),
]

def cells_variants(cfg):
    c_eff, suf = (cfg_seeds(cfg, QUICK_SEEDS) if cfg.quick else cfg), seeds_suffix(cfg)
    return [(f"variants|{c}|{j}{suf}", f"{caption} / {DATASET_NAMES[j]}",
             lambda _cfg, j=j, f=f, k=c_eff: _c_simple(k, j, f, apply_pruning=False))
            for c, caption, f in VARIANTS for j in DATASET_KEYS]

def render_variants(cfg, store):
    return _render_rows(store, "variants|{code}|{dataset}" + seeds_suffix(cfg),
                       [(c, l) for c, l, _ in VARIANTS], show_sign=True)

# Block 12: settings (sweep of the four settings, one axis at a time)

AXES = [
    ("K", "units credited per example (`K`)", [1, 2, 3, 4], 2,
     lambda v: dict(k=v)),
    ("E", "epochs", [1, 3, 5, 8], 5, lambda v: dict(epochs=v)),
    ("D", "AND layers", [1, 2, 3, 4, 5], 2, lambda v: dict(sizes=[32] * v)),
    ("W", "width (ceiling on the number of units)", [8, 16, 32, 64], 32,
     lambda v: dict(sizes=[v, v])),
]

def cells_settings(cfg):
    out = []
    for code, _, values, default, kwfn in AXES:
        for v in axis_values(cfg, values, default):
            for j in DATASET_KEYS:
                out.append((f"settings|{code}={v}|{j}", f"{code}={v} / {DATASET_NAMES[j]}",
                            # `prune=False`: `_c_simple` already prunes, as in blocks `targets`
                            # and `depth`
                            lambda cfg, j=j, kw=kwfn(v): _c_simple(
                                cfg, j, lambda ctx: V2Delta.fit(
                                    ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["names"],
                                    seed=ctx["seed"], **kw))))
    return out

def render_settings(cfg, store):
    rows = []
    for code, caption, values, default, _ in AXES:
        for v in axis_values(cfg, values, default):
            label = f"{caption} = **{v}** *(retained)*" if v == default else f"{caption} = {v}"
            cells = [m1(x["scores"]) if (x := store.val(f"settings|{code}={v}|{j}")) else "..."
                        for j in DATASET_KEYS]
            rows.append([label] + cells
                          + [dataset_mean(store, "settings|" + f"{code}={v}" + "|{dataset}")])
    return table(["setting"] + [DATASET_NAMES[j] for j in DATASET_KEYS] + ["mean"], rows)

# Block 13: rules (learned rules, on the first fold of seed 0)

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
    return [(f"rules|{j}", f"{DATASET_NAMES[j]} / learned rules",
             lambda cfg, j=j: _c_rules(cfg, j)) for j in LOGIC_DATASETS]

def render_rules(cfg, store):
    rows = []
    for j in LOGIC_DATASETS:
        v = store.val(f"rules|{j}")
        rows.append("")
        if not v:
            rows += [f"**{DATASET_NAMES[j]}**: ...", ""]
            continue
        rows += [f"**{DATASET_NAMES[j]}**: {len(v['rules'])} rules, fidelity of the rule "
                   f"extraction {v['fidelity']:.3f} (train) and {v['test_fidelity']:.3f} "
                   f"(test fold), fold score {v['score']:.3f}", ""]
        rows += table(["coverage", "precision", "B", "rule"],
                          [[n, f"{p:.2f}", f"{b:.2f}", f"`{t}`"] for b, n, p, t in v["rules"]])
    return rows

# Block 14: fuzzification (encodings of BCW)

ENCODINGS = [
    ("q3x", "3 degrees, extreme quantiles",
     lambda c, a, b, n: degrees(a, b, n, 3, [0, 50, 100])),
    ("p3", "3 degrees, `p20/p50/p80` *(repository default)*",
     lambda c, a, b, n: fuzzify_train_test(a, b, n)),
    ("q5", "5 degrees", lambda c, a, b, n: degrees(a, b, n, 5)),
    ("q7", "7 degrees", lambda c, a, b, n: degrees(a, b, n, 7)),
    ("q9", "9 degrees", lambda c, a, b, n: degrees(a, b, n, 9)),
    ("raw", "raw features (min-max of the training fold)",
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
    return [("fuzz|check", "check: `degrees(3, p20/p50/p80)` equals `fuzzify_train_test`",
             _c_fuzz_check)] + \
           [(f"fuzz|{c}", f"BCW / {caption}", lambda cfg, f=f: _c_fuzz(cfg, f))
            for c, caption, f in ENCODINGS]

def render_fuzz(cfg, store):
    ctrl = store.val("fuzz|check")
    head = [f"Encoding check: largest gap between `degrees(3, p20/p50/p80)` and "
            f"`fuzzify_train_test` = **{ctrl['gap']:.1e}** (expected 0)." if ctrl else
            "Encoding check: ...", ""]
    ref = store.val(f"fuzz|{REFERENCE_ENCODING}")
    rows = []
    for code, caption, _ in ENCODINGS:
        v = store.val(f"fuzz|{code}")
        if not v:
            rows.append([caption, "...", "...", "...", "...", "..."])
            continue
        if ref and code != REFERENCE_ENCODING and len(v["folds"]) == len(ref["folds"]):
            a, b = np.array(v["folds"]), np.array(ref["folds"])
            _, p = wilcoxon(a, b)
            paired = f"{int((a > b).sum())} / {len(a)}, p = {fmt_p(p)}"
        else:
            paired = "*(reference)*" if code == REFERENCE_ENCODING else "..."
        rows.append([caption, med(v["scores"]), med(v["bal"]),
                       f"{100 * np.median(v['non_isolable']):.1f}%" if v["non_isolable"] else "-",
                       f"{np.median(v['rules']):.0f} × {np.median(v['literals']):.1f}", paired])
    return head + table(["BCW encoding", "acc", "balanced acc",
                           "non-isolable positives", "rules × literals",
                           "folds won vs default"], rows)

# Block 15: real (real datasets, against CART)

REAL_MODELS = ["v2d", "v2d_ratchet", "cart", "cartcv"]

def _c_real(cfg, dataset, m):
    r = scores_per_seed(dataset, cfg, lambda ctx: _fit_model(ctx, m), with_balanced=True)
    return dict(scores=r["scores"], bal=r["bal"], folds=r["folds"],
                times=[float(e["t"]) for e in r["extras"]])

def cells_real(cfg):
    return [(f"real|{j}|{m}", f"{DATASET_NAMES[j]} / {MODELS[m][0]}",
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
                cells.append("..." if store.error(f"real|{j}|{m}") is None else "**error**")
                continue
            cells.append(f"{med(v['scores'])} ({m1(v['bal'])})")
            means[m].append(float(np.median(v["scores"])))
        rows.append([f"**{DATASET_NAMES[j]}**", f"{len(y)} × {X.shape[1]}",
                       f"{100 * float(np.mean(y)):.0f}%"] + cells)
    rows.append(["**mean**", "", ""] + [f"**{np.mean(means[m]):.3f}**" if
                                             len(means[m]) == len(REAL_BLOCK_DATASETS) else "..."
                                             for m in REAL_MODELS])
    return table(["dataset", "rows × features", "positives"]
                   + [MODELS[m][0] for m in REAL_MODELS], rows)

# Block registry

register("benchmark", "The benchmark", cells_benchmark, render_benchmark,
           "The models of the repository, in cross-validation. Median ± std of the out-of-fold "
           "scores, over the seeds. R² on the continuous target of XNOR, accuracy elsewhere, "
           "plus the balanced accuracy in parentheses on BCW, which is imbalanced.")
register("paired", "Paired comparison with CART", cells_paired, render_paired,
           "Both models see exactly the same folds. The comparison is paired at the fold level "
           "(`seeds × folds` pairs instead of one pair per seed) and tested with the Wilcoxon "
           "signed-rank test, which does not assume that the differences are normal. The last "
           "column gives the spread of the number of rules after pruning.")
register("pruning", "Pruning", cells_pruning, render_pruning,
           "The same fit, read before and after `prune()`. The criterion only looks at the "
           "training fold; the score is measured out of fold.")
register("timing", "Computation cost", cells_timing, render_timing,
           "Fit time only (no loading, no prediction), median per fold, in seconds. Taken from "
           "block `benchmark` when it has already been computed (it was then measured in "
           "parallel, under its `--jobs` setting), otherwise measured sequentially on the folds "
           "of seed 0, whatever the value of `--jobs`. One machine, one BLAS thread: read these "
           "as orders of magnitude.")
register("head", "Sanchez versus Chebyshev at the head", cells_head, render_head,
           "The two solutions of the same system `U ∘ B = y`, on the activations actually "
           "learned: the AND layers are identical, only the way the head is solved changes. "
           "A dead unit is a unit whose certainty `B` is zero: it can never again win the "
           "`max` of the head.")
register("literals", "The literals", cells_literals, render_literals,
           "Without the literals `[x, 1−x]` the network is exactly antitone, and width cannot "
           "change that. Each row is an architecture, with `b` set by position or learned.")
register("consistency", "Consistency of the head system", cells_consistency, render_consistency,
           "`Δ` is the residual of the best Chebyshev approximation: `Δ = 0` means a consistent "
           "system, and in that case the two solutions coincide. The last column removes the "
           "most violated example, one at a time, until the system is consistent; `≥` means "
           "that the 25% ceiling was reached before it became consistent.")
register("targets", "The target of the hidden layers", cells_targets, render_targets,
           "Three ways of telling a hidden layer what it must do, everything else held fixed. "
           "The two alternatives are rebuilt (`experiments/variants.py`): their original code "
           "had been removed from the repository.")
register("switch", "The seven regimes of the switch", cells_switch, render_switch,
           "Architecture `[2n, 32, 32, 1]`, everything else identical; only the origin of `b` "
           "changes.")
register("depth", "Depth", cells_depth, render_depth,
           "From 1 to 5 AND layers of 32 units, with pruning, so that the depths are compared "
           "under the same protocol.")
register("variants", "Six ways of training the same network", cells_variants, render_variants,
           "The base is identical: same architecture, same neuron, same Chebyshev head, same "
           "literals. Only the way the units learn changes. Measured without pruning. The five "
           "controls are rebuilt in `experiments/variants.py`.")
register("settings", "Sweep of the four settings", cells_settings, render_settings,
           "One axis at a time, everything else unchanged. The four values are declared before "
           "the experiment; this sweep checks afterwards that they are not arbitrary.")
register("rules", "The learned rules", cells_rules, render_rules,
           "Output of the rule extraction on the training fold, seed 0, first fold, after "
           "pruning. The coverage of a rule is the number of examples it explains, its "
           "precision the share of positives among them. The fidelity must be 1.000: the rule "
           "extraction is an identity, not an approximation.")
register("fuzzification", "What fuzzification costs", cells_fuzz, render_fuzz,
           "Six encodings of the nine features of BCW, all estimated on the training fold "
           "alone. The column \"non-isolable positives\" is the share of positive examples "
           "that no exact clause separates from all the negatives. The last column compares "
           "each encoding with the default encoding, fold by fold.")
register("real", "Six real datasets", cells_real, render_real,
           "V2-Δ with no per-dataset tuning, against CART with the scikit-learn defaults and "
           "CART whose depth is chosen by cross-validation on the training fold. "
           "\"V2-Δ (ratchet)\" is the same fit pruned with `criterion=\"ratchet\"`. Numerical "
           "features are encoded in three degrees (percentiles 20/50/80 of the training fold), "
           "categorical features as indicators; CART receives the raw features. Accuracy, "
           "median ± std over the seeds, with the median balanced accuracy in parentheses.")

# Markdown rendering

def intro(cfg, name):
    """Return the introduction of block `name`, followed by what `--quick` reduces in it."""
    txt = BLOCKS[name]["intro"]
    if not getattr(cfg, "quick", False):
        return txt
    if name == "depth":
        return txt + (" Computed in quick mode (`--quick`): depths "
                      + ", ".join(str(p) for p in depths(cfg))
                      + f" instead of 1 to 5; {cfg.seeds} seeds and {cfg.folds} folds, unchanged. "
                      "The cells kept are those of a full run, bit for bit.")
    if name == "settings":
        return txt + (" Computed in quick mode (`--quick`) with three values per axis, the "
                      "smallest, the retained one and the largest ("
                      + "; ".join(f"`{code}` ∈ " + ", ".join(str(x) for x in
                                                             axis_values(cfg, val, default))
                                  for code, _, val, default, _ in AXES)
                      + f"), instead of the full grid; {cfg.seeds} seeds and {cfg.folds} folds, "
                      "unchanged.")
    if name in ("variants", "switch"):
        return txt + (f" Computed in quick mode (`--quick`): {QUICK_SEEDS} seeds (0 to "
                      f"{QUICK_SEEDS - 1}) instead of {cfg.seeds}, all rows kept (the "
                      f"conclusion rests on the gap between rows) and "
                      f"{cfg.folds} folds, unchanged. These cells carry the suffix "
                      f"`|g{QUICK_SEEDS}` in the store, so they never mix with those of a "
                      "full run.")
    return txt

def duration(s):
    h, r = divmod(int(s), 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

def write_markdown(cfg, store):
    rows = [
        f"# Every measurement of the report, in {cfg.folds}-fold cross-validation", "",
        f"Produced by `experiments/cv_benchmark.py`: {cfg.folds} folds, {cfg.seeds} model seed"
        f"{'s' if cfg.seeds > 1 else ''} (0 to {cfg.seeds - 1}).", "",
        "**Protocol.** For each seed, the whole dataset is split into "
        f"{cfg.folds} folds (`StratifiedKFold` for classification, `KFold` on XNOR, whose target "
        "is continuous), with `shuffle=True` and `random_state` set to the seed. The folds are "
        "run in turn, the out-of-fold predictions are concatenated and one score is computed on "
        "the whole sample. "
        f"The {cfg.seeds} scores obtained this way give the reported median and std. "
        "Each example is therefore predicted exactly once per seed, by a model that has never "
        "seen it.", "",
        "**Feature construction.** The features are rebuilt in each fold, from the training "
        "fold alone. Only BCW has parameters to estimate: its 20/50/80 percentiles and its "
        "bounds are computed on the training folds, and the test fold is clipped to these "
        "bounds, then passed through the same functions (`common.data.fuzzify_train_test`). "
        "The other datasets "
        "have no parameter to estimate: indicators for MONK and TicTacToe, inputs already in "
        "[0,1] for XNOR. No test information enters the feature construction.", "",
        "**Reading the cells.** `...` = not computed yet, `**error**` = failed cell "
        "(traceback at the end of the block). The file is rewritten after each cell.", "",
        f"**Computation.** The {cfg.seeds} × {cfg.folds} (seed, fold) pairs of each cell are "
        "independent and computed in parallel inside the cell. The number of worker processes is "
        + ("the number of cores of the machine " if cfg.jobs < 0 else f"{cfg.jobs} ")
        + "(`--jobs`). The out-of-fold predictions are put back in place by their indices, so "
        "the scores are those of the sequential computation, bit for bit. "
        "Block `timing` measures its own times sequentially."
        + (" Quick mode is on (`--quick`): blocks `depth`, `settings`, `variants` and `switch` "
           "run on reduced grids, as each one says in its introduction; all the other blocks "
           "are those of a full run." if cfg.quick else ""), "",
        "---", "",
    ]
    for name in cfg.blocks:
        b = BLOCKS[name]
        rows += [f"## {b['title']}", "", f"*Block `{name}`.* {intro(cfg, name)}", ""]
        try:
            rows += b["render"](cfg, store)
        except Exception:
            rows += ["> rendering failed:", "", "```", traceback.format_exc(), "```"]
        errors = [(key, store.error(key)) for key, _, _ in b["cells"](cfg)
                   if store.error(key) is not None]
        if errors:
            rows += ["", f"**{len(errors)} failed cell(s):**", ""]
            for key, err in errors:
                last = [l for l in str(err).strip().splitlines() if l.strip()][-1]
                rows.append(f"- `{key}`: `{last}`")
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
                    help="reduce the grids of the exploratory blocks only (depth, "
                         "settings, variants, switch); the blocks used in the body of the "
                         "report are unchanged")
    ap.add_argument("--cells", nargs="+", default=None, metavar="PATTERN",
                    help="compute only the cells whose key matches one of the patterns "
                         "(shell wildcards, e.g. `benchmark|monk1|*`); the rendering stays "
                         "complete")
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
    print(f"# cv_benchmark: {cfg.folds} folds, {cfg.seeds} seeds, {len(cfg.blocks)} block(s), "
          f"{total} cell(s)\n"
          f"  jobs   {'all cores' if jobs < 0 else jobs} "
          f"(seed × fold pairs, inside the cell)"
          + (", quick mode" if cfg.quick else "") + "\n"
          f"  store  {cfg.store}\n  output {cfg.out}", flush=True)
    write_markdown(cfg, STORE)          # write the file before the first cell is computed

    start, done, skipped, failed = time.time(), 0, 0, 0
    for i, (name, (key, label, fn)) in enumerate(tasks, 1):
        if STORE.has(key) and not (cfg.retry_errors and STORE.error(key) is not None):
            skipped += 1
            print(f"[{i:4d}/{total}] {key:<44} already done", flush=True)
            continue
        t0 = time.time()
        try:
            STORE.write(key, True, fn(cfg))
            state, done = "ok", done + 1
        except Exception:
            trace = traceback.format_exc()
            STORE.write(key, False, trace)
            state, failed = "ERROR", failed + 1
            print(f"\n!! {key}: {label}\n{trace}", flush=True)
        write_markdown(cfg, STORE)
        print(f"[{i:4d}/{total}] {key:<44} {state:>7}  {time.time() - t0:8.1f}s  "
              f"(total {duration(time.time() - start)})", flush=True)

    write_markdown(cfg, STORE)
    print(f"\n-> {done} computed, {skipped} skipped, {failed} failed, in "
          f"{duration(time.time() - start)}\n-> written to {cfg.out}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
