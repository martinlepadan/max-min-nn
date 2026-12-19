"""Cross-validation benchmark: every measurement of the report, in 15 blocks.

    python -m experiences.banc_cv                                # all blocks
    python -m experiences.banc_cv --blocs banc apparie elagage   # selected blocks
    python -m experiences.banc_cv --rapide                       # reduced exploratory grids
    python -m experiences.banc_cv --cellules "*monk1*"           # matching cells only
    python -m experiences.banc_cv --jobs 1                       # sequential (default: all cores)

Results go to `resultats/banc_cv.json` (resumable store) and `resultats/BANC_CV.md` (tables).
For each seed, the full dataset is split into `--folds` folds and one score is computed on the
concatenated out-of-fold predictions. A cell is one (block, row, column); it is saved as soon as
it is computed, and a rerun skips the cells already in the store.
This file holds the blocks, their registry, the Markdown rendering and the driver; the protocol
is in `protocole.py`, the comparison trainings in `variantes.py`.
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
from experiences import protocole
from experiences.interrupteur import V2Profond
from experiences.jeux import score
from experiences.modeles import MODELS
from experiences.protocole import (GRAINES_RAPIDE, JEUX, JEUX_REELS, LOGIQUES, NOMS, Magasin, brut,
                                   cfg_graines, decoupe, fmt_p, m1, med, moyenne_jeux, par_unite,
                                   prepare, profondeurs, scores_par_graine, sequentiel,
                                   suffixe_graines, tableau, valeurs_axe, wilcoxon)
from experiences.variantes import (brutes_normalisees, degres, exemples_a_retirer, fit_aleatoire,
                                   fit_credit, fit_demandes, fit_exceptions, fit_perceptron,
                                   fit_switch, part_non_isolables)
from models.cart.model import CARTBaseline
from models.v2.credit_delta import V2Delta

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-9

# Blocks

MAG = None                # current store, set by `main`, read by block `chrono`
BLOCS = {}

def enregistre(nom, titre, cellules, rendu, chapeau=""):
    """Register a block.

    `cellules(cfg)` lists its cells as `(key, label, fn(cfg))`; `rendu(cfg, mag)` returns the
    Markdown lines of its table; `chapeau` is its introduction."""
    BLOCS[nom] = dict(titre=titre, cellules=cellules, rendu=rendu, chapeau=chapeau)

def _lits(m):
    """Return the mean number of literals per clause in the last AND layer."""
    A = m.couches[-1]
    return float(np.mean([(A[i] > TOL).sum() for i in range(len(A))])) if len(A) else 0.0

def _elague(m, Ftr, ytr):
    return m.prune(Ftr, ytr, critere=V2Delta.CRITERE, rapide=False)

def _oof_modele(cfg, jeu, construit, prep=None, elaguer=True):
    """Fit one model per fold, predict out of fold and return one score per seed.

    `construit(ctx)` returns a model with `predict_proba`, fitted on the training fold. If
    `elaguer`, a `V2Delta` is then pruned on the training fold. Returns the dict of
    `scores_par_graine`."""
    def ajuste(ctx):
        m = construit(ctx)
        if elaguer and isinstance(m, V2Delta):
            _elague(m, ctx["Ftr"], ctx["ytr"])
        return m.predict_proba(ctx["Fte"]), dict(u=len(getattr(m, "B", [])) or None)
    return scores_par_graine(jeu, cfg, ajuste, prep=prep, avec_bal=(jeu == "bcw"))

# Block 1: banc (model comparison)

MODELES_BANC = ["v2d", "v1", "v2", "cart"]

def _ajuste_modele(ctx, m):
    _, fitfn, veut_brut = MODELS[m]
    Xa, Xb = (ctx["Xtr"], ctx["Xte"]) if veut_brut else (ctx["Ftr"], ctx["Fte"])
    t0 = time.perf_counter()
    mod = fitfn(Xa, ctx["ytr"], ctx["tache"], ctx["graine"])
    return mod.predict_proba(Xb), {"t": time.perf_counter() - t0}

def _c_banc(cfg, jeu, m):
    r = scores_par_graine(jeu, cfg, lambda ctx: _ajuste_modele(ctx, m),
                          avec_bal=(jeu == "bcw"))
    return dict(scores=r["scores"], bal=r["bal"], plis=r["plis"],
                temps=[float(e["t"]) for e in r["extras"]])

def cel_banc(cfg):
    return [(f"banc|{j}|{m}", f"{NOMS[j]} · {MODELS[m][0]}",
             lambda cfg, j=j, m=m: _c_banc(cfg, j, m))
            for j in JEUX for m in MODELES_BANC]

def ren_banc(cfg, mag):
    lignes, moyennes = [], {m: [] for m in MODELES_BANC}
    for j in JEUX:
        _, _, tache, _ = brut(j)
        cellules = []
        for m in MODELES_BANC:
            v = mag.val(f"banc|{j}|{m}")
            if not v:
                cellules.append("…" if mag.erreur(f"banc|{j}|{m}") is None else "**erreur**")
                continue
            texte = med(v["scores"])
            if v.get("bal"):
                texte += f" ({med(v['bal'])})"
            cellules.append(texte)
            moyennes[m].append(float(np.median(v["scores"])))
        lignes.append([f"**{NOMS[j]}**", "R²" if tache == "regression" else "acc"] + cellules)
    lignes.append(["**moyenne**", ""] + [f"**{np.mean(moyennes[m]):.3f}**" if
                                         len(moyennes[m]) == len(JEUX) else "…"
                                         for m in MODELES_BANC])
    return tableau(["jeu", "métrique"] + [MODELS[m][0] for m in MODELES_BANC], lignes)

# Block 2: apparie (paired comparison with CART)

def _c_apparie(cfg, jeu):
    X, y, tache, noms = brut(jeu)

    def unite(graine, tr, te):
        Fa, Fb, nm = prepare(jeu, X[tr], X[te], noms)
        m = V2Delta.fit(Fa, y[tr], names=nm, seed=graine)
        k = CARTBaseline.fit(X[tr], y[tr], task=tache, seed=graine)
        return (score(tache, y[te], m.predict_proba(Fb)), int(len(m.B)),
                score(tache, y[te], k.predict_proba(X[te])))

    _, sorties = par_unite(cfg, jeu, unite)
    return dict(v2d=[float(s[0]) for s in sorties], cart=[float(s[2]) for s in sorties],
                regles=[s[1] for s in sorties])

def cel_apparie(cfg):
    return [(f"apparie|{j}", f"{NOMS[j]} · V2-Δ vs CART",
             lambda cfg, j=j: _c_apparie(cfg, j)) for j in JEUX]

def ren_apparie(cfg, mag):
    lignes = []
    for j in JEUX:
        v = mag.val(f"apparie|{j}")
        if not v:
            lignes.append([f"**{NOMS[j]}**", "…", "…", "…", "…", "…"])
            continue
        a, c = np.array(v["v2d"]), np.array(v["cart"])
        gagnes = int((a > c).sum())
        stat, p = wilcoxon(a, c)
        lignes.append([f"**{NOMS[j]}**", f"{gagnes} / {len(a)}", f"{np.mean(a - c):+.3f}",
                       f"{stat:.1f}" if np.isfinite(stat) else "—", fmt_p(p),
                       f"{np.median(v['regles']):.0f} ±{np.std(v['regles']):.2f}"])
    return tableau(["jeu", "plis gagnés", "écart moyen", "Wilcoxon", "p", "règles"], lignes)

# Block 3: elagage (pruning)

def _c_elagage(cfg, jeu):
    X, y, tache, noms = brut(jeu)

    def unite(graine, tr, te):
        Fa, Fb, nm = prepare(jeu, X[tr], X[te], noms)
        m = V2Delta.fit(Fa, y[tr], prune=False, names=nm, seed=graine)
        avant = (m.predict_proba(Fb), int(len(m.B)), _lits(m))
        _elague(m, Fa, y[tr])
        return avant + (m.predict_proba(Fb), int(len(m.B)), _lits(m))

    unites, sorties = par_unite(cfg, jeu, unite)
    pa, pp = np.zeros((cfg.seeds, len(y))), np.zeros((cfg.seeds, len(y)))
    ua, up, la, lp = [], [], [], []
    for (g, _, te), (a, u_a, l_a, b, u_p, l_p) in zip(unites, sorties):
        pa[g, te], pp[g, te] = a, b
        ua.append(u_a)
        la.append(l_a)
        up.append(u_p)
        lp.append(l_p)
    return dict(avant=[float(score(tache, y, pa[g])) for g in range(cfg.seeds)],
                apres=[float(score(tache, y, pp[g])) for g in range(cfg.seeds)],
                u_avant=ua, u_apres=up, l_avant=la, l_apres=lp)

def cel_elagage(cfg):
    return [(f"elagage|{j}", f"{NOMS[j]} · avant/après élagage",
             lambda cfg, j=j: _c_elagage(cfg, j)) for j in JEUX]

def ren_elagage(cfg, mag):
    lignes, av, ap = [], [], []
    for j in JEUX:
        v = mag.val(f"elagage|{j}")
        if not v:
            lignes.append([f"**{NOMS[j]}**", "…", "…", "…", "…"])
            continue
        av.append(float(np.median(v["avant"])))
        ap.append(float(np.median(v["apres"])))
        lignes.append([f"**{NOMS[j]}**",
                       f"{np.median(v['u_avant']):.0f} → **{np.median(v['u_apres']):.0f}**",
                       f"{np.median(v['l_avant']):.1f} → **{np.median(v['l_apres']):.1f}**",
                       med(v["avant"]), f"**{med(v['apres'])}**"])
    if len(av) == len(JEUX):
        lignes.append(["**moyenne**", "", "", f"**{np.mean(av):.3f}**", f"**{np.mean(ap):.3f}**"])
    return tableau(["jeu", "unités", "littéraux/clause", "score avant", "score après"], lignes)

# Block 4: chrono (fit time)

def _c_chrono(cfg, jeu, m):
    """Return the fit times of model `m` on dataset `jeu`.

    Reuses the times stored by block `banc` when present (measured under its `--jobs` setting).
    Otherwise measures them on the folds of seed 0, sequentially whatever `--jobs`."""
    reprise = MAG.val(f"banc|{jeu}|{m}") if MAG else None
    if reprise and reprise.get("temps"):
        return dict(temps=reprise["temps"], source="bloc banc")
    X, y, tache, noms = brut(jeu)
    temps = []
    with sequentiel():
        for tr, te in decoupe(tache, y, 0, cfg.folds):    # seed 0 only
            Fa, Fb, nm = prepare(jeu, X[tr], X[te], noms)
            _, fitfn, veut_brut = MODELS[m]
            Xa = X[tr] if veut_brut else Fa
            t0 = time.perf_counter()
            fitfn(Xa, y[tr], tache, 0)
            temps.append(float(time.perf_counter() - t0))
    return dict(temps=temps, source="mesuré (graine 0)")

def cel_chrono(cfg):
    return [(f"chrono|{j}|{m}", f"{NOMS[j]} · {MODELS[m][0]}",
             lambda cfg, j=j, m=m: _c_chrono(cfg, j, m))
            for j in JEUX for m in MODELES_BANC]

def ren_chrono(cfg, mag):
    lignes = []
    for j in JEUX:
        cellules = []
        for m in MODELES_BANC:
            v = mag.val(f"chrono|{j}|{m}")
            if not v or not v.get("temps"):
                cellules.append("…")
                continue
            t = float(np.median(v["temps"]))
            cellules.append("<0.01" if t < 0.01 else f"{t:.2f}")
        lignes.append([f"**{NOMS[j]}**"] + cellules)
    return tableau(["jeu"] + [MODELS[m][0] for m in MODELES_BANC], lignes)

# Block 5: tete (Sanchez vs Chebyshev at the head)

def _c_tete(cfg, jeu):
    X, y, tache, noms = brut(jeu)

    def unite(graine, tr, te):
        Fa, Fb, nm = prepare(jeu, X[tr], X[te], noms)
        m = V2Delta.fit(Fa, y[tr], prune=False, names=nm, seed=graine)
        U = m._activations(Fa)
        Bs, Bc = greatest(U, y[tr]), chebyshev(U, y[tr])
        return (V2Delta(m.couches, Bs).predict_proba(Fb),
                V2Delta(m.couches, Bc).predict_proba(Fb),
                int((Bs <= TOL).sum()), int((Bc <= TOL).sum()), int(len(Bs)))

    unites, sorties = par_unite(cfg, jeu, unite)
    ps, pc = np.zeros((cfg.seeds, len(y))), np.zeros((cfg.seeds, len(y)))
    ms, mc, tot = [], [], []
    for (g, _, te), (a, b, mort_s, mort_c, n) in zip(unites, sorties):
        ps[g, te], pc[g, te] = a, b
        ms.append(mort_s)
        mc.append(mort_c)
        tot.append(n)
    return dict(sanchez=[float(score(tache, y, ps[g])) for g in range(cfg.seeds)],
                chebyshev=[float(score(tache, y, pc[g])) for g in range(cfg.seeds)],
                mortes_s=ms, mortes_c=mc, total=tot)

def cel_tete(cfg):
    return [(f"tete|{j}", f"{NOMS[j]} · Sanchez vs Chebyshev",
             lambda cfg, j=j: _c_tete(cfg, j)) for j in JEUX]

def ren_tete(cfg, mag):
    lignes = []
    for j in JEUX:
        v = mag.val(f"tete|{j}")
        if not v:
            lignes.append([f"**{NOMS[j]}**", "…", "…", "…", "…"])
            continue
        n = np.median(v["total"])
        lignes.append([f"**{NOMS[j]}**",
                       f"{np.median(v['mortes_s']):.0f} / {n:.0f}", med(v["sanchez"], signe=True),
                       f"{np.median(v['mortes_c']):.0f} / {n:.0f}",
                       f"**{med(v['chebyshev'], signe=True)}**"])
    return tableau(["jeu", "unités éteintes (Sanchez)", "score Sanchez",
                    "unités éteintes (Chebyshev)", "score Chebyshev"], lignes)

# Block 6: litteraux (with and without literals)

CONFIGS_LITTERAUX = [
    ("avec", "**avec** littéraux, `[32,32]`, `b` position", dict(sizes=[32, 32], signed=True,
                                                                b_mode="position")),
    ("s32", "sans littéraux, `[32]`, `b` appris", dict(sizes=[32], signed=False,
                                                       b_mode="appris")),
    ("s32168p", "sans littéraux, `[32,16,8]`, `b` position", dict(sizes=[32, 16, 8], signed=False,
                                                                  b_mode="position")),
    ("s3216", "sans littéraux, `[32,16]`, `b` appris", dict(sizes=[32, 16], signed=False,
                                                            b_mode="appris")),
    ("s32168", "sans littéraux, `[32,16,8]`, `b` appris", dict(sizes=[32, 16, 8], signed=False,
                                                               b_mode="appris")),
    ("s163216", "sans littéraux, `[16,32,16]`, `b` appris", dict(sizes=[16, 32, 16], signed=False,
                                                                 b_mode="appris")),
    ("s24", "sans littéraux, `[24,24,24,24]`, `b` appris", dict(sizes=[24] * 4, signed=False,
                                                                b_mode="appris")),
]

def _c_litteraux(cfg, jeu, kw):
    r = _oof_modele(cfg, jeu, lambda ctx: V2Profond.fit(
        ctx["Ftr"], ctx["ytr"], names=ctx["noms"], seed=ctx["graine"], **kw), elaguer=False)
    return dict(scores=r["scores"], plis=r["plis"])

def cel_litteraux(cfg):
    return [(f"litteraux|{c}|{j}", f"{lib} · {NOMS[j]}",
             lambda cfg, j=j, kw=kw: _c_litteraux(cfg, j, kw))
            for c, lib, kw in CONFIGS_LITTERAUX for j in JEUX]

def ren_litteraux(cfg, mag):
    lignes = []
    for c, lib, _ in CONFIGS_LITTERAUX:
        lignes.append([lib] + [m1(v["scores"], signe=True) if
                               (v := mag.val(f"litteraux|{c}|{j}")) else "…" for j in JEUX]
                      + [moyenne_jeux(mag, "litteraux|" + c + "|{jeu}")])
    return tableau(["configuration"] + [NOMS[j] for j in JEUX] + ["moy"], lignes)

# Block 7: coherence (consistency of the head system)

def _c_coherence(cfg, jeu):
    X, y, tache, noms = brut(jeu)

    def unite(graine, tr, te):
        Fa, _, nm = prepare(jeu, X[tr], X[te], noms)
        m = V2Delta.fit(Fa, y[tr], prune=False, names=nm, seed=graine)
        U, yt = m._activations(Fa), y[tr]
        Bc = chebyshev(U, yt)
        res = np.abs(mmp_batch(Bc[None, :], U).ravel() - yt)
        Bs = greatest(U, yt)
        part, ok = exemples_a_retirer(U, yt)
        return (float(res.max()), int((res > 1e-9).sum()), int(len(yt)),
                int((Bs <= TOL).sum()), int(len(Bs)), float(part), bool(ok))

    _, sorties = par_unite(cfg, jeu, unite)
    champs = ("delta", "viol", "n_eq", "mortes", "total", "retirer", "atteint")
    return {nom: [s[k] for s in sorties] for k, nom in enumerate(champs)}

def cel_coherence(cfg):
    return [(f"coherence|{j}", f"{NOMS[j]} · cohérence du système de tête",
             lambda cfg, j=j: _c_coherence(cfg, j)) for j in JEUX]

def ren_coherence(cfg, mag):
    lignes = []
    for j in JEUX:
        v = mag.val(f"coherence|{j}")
        if not v:
            lignes.append([f"**{NOMS[j]}**", "…", "…", "…", "…"])
            continue
        jamais = not all(v["atteint"])
        lignes.append([f"**{NOMS[j]}**", f"**{np.median(v['delta']):.3f}**",
                       f"{np.median(v['viol']):.0f} / {np.median(v['n_eq']):.0f}",
                       f"{np.median(v['mortes']):.0f} / {np.median(v['total']):.0f}",
                       ("≥ " if jamais else "") + f"{100 * np.median(v['retirer']):.1f} %"])
    return tableau(["jeu", "Δ (Chebyshev)", "équations violées", "unités éteintes (Sanchez)",
                    "exemples à retirer"], lignes)

# Block 8: cibles (target of the hidden layers)

SCHEMAS_CIBLE = [
    ("y", "**`y` à chaque couche** *(retenu)*",
     lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["noms"],
                             seed=ctx["graine"])),
    ("haut", "demandes de la couche supérieure",
     lambda ctx: fit_demandes(ctx["Ftr"], ctx["ytr"], names=ctx["noms"], seed=ctx["graine"])),
    ("err", "erreur de la règle du dessus",
     lambda ctx: fit_exceptions(ctx["Ftr"], ctx["ytr"], names=ctx["noms"], seed=ctx["graine"])),
]

def _c_simple(cfg, jeu, construit, elaguer=True, prep=None):
    r = _oof_modele(cfg, jeu, construit, prep=prep, elaguer=elaguer)
    return dict(scores=r["scores"], bal=r["bal"], plis=r["plis"])

def cel_cibles(cfg):
    return [(f"cibles|{c}|{j}", f"{lib} · {NOMS[j]}",
             lambda cfg, j=j, f=f: _c_simple(cfg, j, f))
            for c, lib, f in SCHEMAS_CIBLE for j in JEUX]

def _ren_lignes(mag, gabarit, libelles, prec=3, signe=False):
    """Render a table with one row per variant, one column per dataset and a mean column.

    `gabarit` is a cell key with `{code}` and `{jeu}` placeholders; `libelles` lists the
    `(code, label)` of the rows."""
    lignes = []
    for code, lib in libelles:
        cellules = []
        for j in JEUX:
            v = mag.val(gabarit.format(code=code, jeu=j))
            cellules.append(m1(v["scores"], prec, signe) if v else "…")
        lignes.append([lib] + cellules
                      + [moyenne_jeux(mag, gabarit.format(code=code, jeu="{jeu}"))])
    return tableau(["variante"] + [NOMS[j] for j in JEUX] + ["moy"], lignes)

def ren_cibles(cfg, mag):
    return _ren_lignes(mag, "cibles|{code}|{jeu}", [(c, l) for c, l, _ in SCHEMAS_CIBLE])

# Block 9: switch (regimes of the switch b)

REGIMES = [
    ("position", "**position** (0 aux ET, 1 à la tête) = sans switch"),
    ("appris01", "appris, grille binaire `{0,1}`, objectif Δ"),
    ("appris6", "appris, grille `[0, .2, .4, .6, .8, 1]`, objectif Δ"),
    ("article", "règle de l'article (`_step1_weights`)"),
    ("binaire", "aléatoire binaire `{0,1}`, gelé"),
    ("uniforme", "aléatoire `U[0,1]`, gelé"),
    ("demi", "`b = 1/2` partout (zone morte de `equ`)"),
]

def _c_switch(cfg, jeu, regime):
    # the `b` values come back through the extras: a list filled in a worker process would
    # stay empty in the parent
    def ajuste(ctx):
        m, bv = fit_switch(ctx["Ftr"], ctx["ytr"], regime, names=ctx["noms"], seed=ctx["graine"])
        return m.predict_proba(ctx["Fte"]), dict(b=[float(v) for v in bv])

    r = scores_par_graine(jeu, cfg, ajuste, avec_bal=(jeu == "bcw"))
    bs = [v for e in r["extras"] for v in e["b"]]
    return dict(scores=r["scores"], plis=r["plis"], b=[float(np.median(bs))] if bs else [])

def cel_switch(cfg):
    c_eff, suf = (cfg_graines(cfg, GRAINES_RAPIDE) if cfg.rapide else cfg), suffixe_graines(cfg)
    return [(f"switch|{c}|{j}{suf}", f"{lib} · {NOMS[j]}",
             lambda _cfg, j=j, c=c, k=c_eff: _c_switch(k, j, c))
            for c, lib in REGIMES for j in JEUX]

def ren_switch(cfg, mag):
    lignes, suf = [], suffixe_graines(cfg)
    for code, lib in REGIMES:
        cellules, bs = [], []
        for j in JEUX:
            v = mag.val(f"switch|{code}|{j}{suf}")
            cellules.append(m1(v["scores"], signe=True) if v else "…")
            if v and v.get("b"):
                bs += v["b"]
        lignes.append([lib] + cellules + [moyenne_jeux(mag, "switch|" + code + "|{jeu}" + suf),
                                          f"{np.median(bs):.2f}" if bs else "…"])
    return tableau(["régime de `b`"] + [NOMS[j] for j in JEUX] + ["moy", "`b` méd"], lignes)

# Block 10: profondeur (depth)

def cel_profondeur(cfg):
    return [(f"profondeur|{p}|{j}", f"{p} couche(s) ET · {NOMS[j]}",
             lambda cfg, j=j, p=p: _c_simple(
                 cfg, j, lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], sizes=[32] * p,
                                                 prune=False, names=ctx["noms"],
                                                 seed=ctx["graine"])))
            for p in profondeurs(cfg) for j in JEUX]

def ren_profondeur(cfg, mag):
    # `--rapide` drops depths but computes the kept cells as a full run does, so the keys
    # carry no suffix
    return _ren_lignes(mag, "profondeur|{code}|{jeu}",
                       [(p, f"{p} couche(s) ET" + (" *(retenu)*" if p == 2 else ""))
                        for p in profondeurs(cfg)])

# Block 11: variantes (ways of training the same network)

VARIANTES = [
    ("alea32", "couches ET **aléatoires**, rien appris",
     lambda ctx: fit_aleatoire(ctx["Ftr"], ctx["ytr"], names=ctx["noms"], seed=ctx["graine"])),
    ("alea128", "idem, largeur 128",
     lambda ctx: fit_aleatoire(ctx["Ftr"], ctx["ytr"], sizes=(128, 128), names=ctx["noms"],
                               seed=ctx["graine"])),
    ("hasard", "crédit **tiré au sort**",
     lambda ctx: fit_credit(ctx["Ftr"], ctx["ytr"], "hasard", names=ctx["noms"],
                            seed=ctx["graine"])),
    ("geo", "crédit **géométrique** (ancres tirées)",
     lambda ctx: fit_credit(ctx["Ftr"], ctx["ytr"], "geometrie", names=ctx["noms"],
                            seed=ctx["graine"])),
    ("perc", "**perceptron max-min** (ouvrir/fermer exact, sans `β`)",
     lambda ctx: fit_perceptron(ctx["Ftr"], ctx["ytr"], names=ctx["noms"], seed=ctx["graine"])),
    ("delta", "**crédit par Δ**",
     lambda ctx: V2Delta.fit(ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["noms"],
                             seed=ctx["graine"])),
]

def cel_variantes(cfg):
    c_eff, suf = (cfg_graines(cfg, GRAINES_RAPIDE) if cfg.rapide else cfg), suffixe_graines(cfg)
    return [(f"variantes|{c}|{j}{suf}", f"{lib} · {NOMS[j]}",
             lambda _cfg, j=j, f=f, k=c_eff: _c_simple(k, j, f, elaguer=False))
            for c, lib, f in VARIANTES for j in JEUX]

def ren_variantes(cfg, mag):
    return _ren_lignes(mag, "variantes|{code}|{jeu}" + suffixe_graines(cfg),
                       [(c, l) for c, l, _ in VARIANTES], signe=True)

# Block 12: reglages (sweep of the four settings, one axis at a time)

AXES = [
    ("K", "unités créditées par exemple (`K`)", [1, 2, 3, 4], 2,
     lambda v: dict(k=v)),
    ("E", "époques", [1, 3, 5, 8], 5, lambda v: dict(epochs=v)),
    ("D", "couches ET", [1, 2, 3, 4, 5], 2, lambda v: dict(sizes=[32] * v)),
    ("W", "largeur (plafond d'unités)", [8, 16, 32, 64], 32, lambda v: dict(sizes=[v, v])),
]

def cel_reglages(cfg):
    out = []
    for code, _, valeurs, defaut, kwfn in AXES:
        for v in valeurs_axe(cfg, valeurs, defaut):
            for j in JEUX:
                out.append((f"reglages|{code}={v}|{j}", f"{code}={v} · {NOMS[j]}",
                            # `prune=False`: `_c_simple` already prunes, as in blocks `cibles`
                            # and `profondeur`
                            lambda cfg, j=j, kw=kwfn(v): _c_simple(
                                cfg, j, lambda ctx: V2Delta.fit(
                                    ctx["Ftr"], ctx["ytr"], prune=False, names=ctx["noms"],
                                    seed=ctx["graine"], **kw))))
    return out

def ren_reglages(cfg, mag):
    lignes = []
    for code, lib, valeurs, defaut, _ in AXES:
        for v in valeurs_axe(cfg, valeurs, defaut):
            etiquette = f"{lib} = **{v}** *(retenu)*" if v == defaut else f"{lib} = {v}"
            cellules = [m1(x["scores"]) if (x := mag.val(f"reglages|{code}={v}|{j}")) else "…"
                        for j in JEUX]
            lignes.append([etiquette] + cellules
                          + [moyenne_jeux(mag, "reglages|" + f"{code}={v}" + "|{jeu}")])
    return tableau(["réglage"] + [NOMS[j] for j in JEUX] + ["moy"], lignes)

# Block 13: regles (learned rules, on the first fold of seed 0)

def _c_regles(cfg, jeu):
    X, y, tache, noms = brut(jeu)
    tr, te = decoupe(tache, y, 0, cfg.folds)[0]
    Fa, Fb, nm = prepare(jeu, X[tr], X[te], noms)
    m = V2Delta.fit(Fa, y[tr], names=nm, seed=0)
    return dict(regles=[[float(b), int(n), float(p), str(t)] for b, n, p, t
                        in m.couverture(Fa, y[tr])],
                fidelite=float(m.fidelite_lecture(Fa)),
                fidelite_test=float(m.fidelite_lecture(Fb)),
                score=float(score(tache, y[te], m.predict_proba(Fb))))

def cel_regles(cfg):
    return [(f"regles|{j}", f"{NOMS[j]} · règles apprises",
             lambda cfg, j=j: _c_regles(cfg, j)) for j in LOGIQUES]

def ren_regles(cfg, mag):
    lignes = []
    for j in LOGIQUES:
        v = mag.val(f"regles|{j}")
        lignes.append("")
        if not v:
            lignes += [f"**{NOMS[j]}** — …", ""]
            continue
        lignes += [f"**{NOMS[j]}** — {len(v['regles'])} règles · fidélité de la lecture "
                   f"{v['fidelite']:.3f} (train) et {v['fidelite_test']:.3f} (test du pli) · "
                   f"score du pli {v['score']:.3f}", ""]
        lignes += tableau(["couverture", "précision", "B", "règle"],
                          [[n, f"{p:.2f}", f"{b:.2f}", f"`{t}`"] for b, n, p, t in v["regles"]])
    return lignes

# Block 14: fuzzification (encodings of BCW)

ENCODAGES = [
    ("q3x", "3 degrés, quantiles extrêmes",
     lambda c, a, b, n: degres(a, b, n, 3, [0, 50, 100])),
    ("p3", "3 degrés, `p20/p50/p80` *(défaut du dépôt)*",
     lambda c, a, b, n: fuzzify_train_test(a, b, n)),
    ("q5", "5 degrés", lambda c, a, b, n: degres(a, b, n, 5)),
    ("q7", "7 degrés", lambda c, a, b, n: degres(a, b, n, 7)),
    ("q9", "9 degrés", lambda c, a, b, n: degres(a, b, n, 9)),
    ("brut", "variables brutes (min-max du train)",
     lambda c, a, b, n: brutes_normalisees(a, b, n)),
]
REF_ENCODAGE = "p3"

def _c_fuzz(cfg, prepfn):
    X, y, tache, noms = brut("bcw")

    def unite(graine, tr, te):
        Fa, Fb, nm = prepfn("bcw", X[tr], X[te], noms)
        m = V2Delta.fit(Fa, y[tr], names=nm, seed=graine)
        return (m.predict_proba(Fb), int(len(m.B)), _lits(m),
                part_non_isolables(Fa, y[tr]) if graine == 0 else None)

    unites, sorties = par_unite(cfg, "bcw", unite)
    pred = np.zeros((cfg.seeds, len(y)))
    insep, regles, lits = [], [], []
    for (g, _, te), (p, n_regles, n_lits, part) in zip(unites, sorties):
        pred[g, te] = p
        regles.append(n_regles)
        lits.append(n_lits)
        if part is not None:
            insep.append(float(part))
    return dict(scores=[float(score(tache, y, pred[g])) for g in range(cfg.seeds)],
                bal=[float(balanced_acc(y, (pred[g] >= 0.5).astype(float)))
                     for g in range(cfg.seeds)],
                plis=[float(score(tache, y[te], pred[g][te])) for g, _, te in unites],
                insep=insep, regles=regles, lits=lits)

def _c_fuzz_controle(cfg):
    """Return the largest gap between `degres(., 3, [20, 50, 80])` and `fuzzify_train_test`,
    on the first fold of seed 0. Expected: 0."""
    X, y, tache, noms = brut("bcw")
    tr, te = decoupe(tache, y, 0, cfg.folds)[0]
    a1, b1, _ = fuzzify_train_test(X[tr], X[te], noms)
    a2, b2, _ = degres(X[tr], X[te], noms, 3, [20, 50, 80])
    return dict(ecart=float(max(np.abs(a1 - a2).max(), np.abs(b1 - b2).max())))

def cel_fuzz(cfg):
    return [("fuzz|controle", "contrôle : `degres(3, p20/p50/p80)` ≡ `fuzzify_train_test`",
             _c_fuzz_controle)] + \
           [(f"fuzz|{c}", f"BCW · {lib}", lambda cfg, f=f: _c_fuzz(cfg, f))
            for c, lib, f in ENCODAGES]

def ren_fuzz(cfg, mag):
    ctrl = mag.val("fuzz|controle")
    tete = [f"Contrôle d'encodage : écart maximal entre `degres(3, p20/p50/p80)` et "
            f"`fuzzify_train_test` = **{ctrl['ecart']:.1e}** (attendu 0)." if ctrl else
            "Contrôle d'encodage : …", ""]
    ref = mag.val(f"fuzz|{REF_ENCODAGE}")
    lignes = []
    for code, lib, _ in ENCODAGES:
        v = mag.val(f"fuzz|{code}")
        if not v:
            lignes.append([lib, "…", "…", "…", "…", "…"])
            continue
        if ref and code != REF_ENCODAGE and len(v["plis"]) == len(ref["plis"]):
            a, b = np.array(v["plis"]), np.array(ref["plis"])
            _, p = wilcoxon(a, b)
            apparie = f"{int((a > b).sum())} / {len(a)} · p = {fmt_p(p)}"
        else:
            apparie = "*(référence)*" if code == REF_ENCODAGE else "…"
        lignes.append([lib, med(v["scores"]), med(v["bal"]),
                       f"{100 * np.median(v['insep']):.1f} %" if v["insep"] else "—",
                       f"{np.median(v['regles']):.0f} × {np.median(v['lits']):.1f}", apparie])
    return tete + tableau(["encodage de BCW", "acc", "acc équilibrée",
                           "positifs non isolables", "règles × littéraux",
                           "plis gagnés vs défaut"], lignes)

# Block 15: real (real datasets, against CART)

MODELES_REELS = ["v2d", "cart", "cartcv"]

def _c_real(cfg, jeu, m):
    r = scores_par_graine(jeu, cfg, lambda ctx: _ajuste_modele(ctx, m), avec_bal=True)
    return dict(scores=r["scores"], bal=r["bal"], plis=r["plis"],
                temps=[float(e["t"]) for e in r["extras"]])

def cel_real(cfg):
    return [(f"real|{j}|{m}", f"{NOMS[j]} · {MODELS[m][0]}",
             lambda cfg, j=j, m=m: _c_real(cfg, j, m))
            for j in JEUX_REELS for m in MODELES_REELS]

def ren_real(cfg, mag):
    lignes, moyennes = [], {m: [] for m in MODELES_REELS}
    for j in JEUX_REELS:
        X, y, _, _ = brut(j)
        cellules = []
        for m in MODELES_REELS:
            v = mag.val(f"real|{j}|{m}")
            if not v:
                cellules.append("…" if mag.erreur(f"real|{j}|{m}") is None else "**erreur**")
                continue
            cellules.append(f"{med(v['scores'])} ({m1(v['bal'])})")
            moyennes[m].append(float(np.median(v["scores"])))
        lignes.append([f"**{NOMS[j]}**", f"{len(y)} × {X.shape[1]}",
                       f"{100 * float(np.mean(y)):.0f} %"] + cellules)
    lignes.append(["**moyenne**", "", ""] + [f"**{np.mean(moyennes[m]):.3f}**" if
                                             len(moyennes[m]) == len(JEUX_REELS) else "…"
                                             for m in MODELES_REELS])
    return tableau(["jeu", "lignes × variables", "positifs"]
                   + [MODELS[m][0] for m in MODELES_REELS], lignes)

# Block registry

enregistre("banc", "Le banc", cel_banc, ren_banc,
           "Les modèles du dépôt, en validation croisée. Médiane ± écart-type des scores hors "
           "pli, sur les graines. R² sur la cible continue de XNOR, accuracy ailleurs, plus "
           "l'accuracy équilibrée entre parenthèses sur BCW, qui est déséquilibré.")
enregistre("apparie", "Comparaison appariée à CART", cel_apparie, ren_apparie,
           "Les deux modèles voient EXACTEMENT les mêmes plis. La comparaison est appariée AU "
           "NIVEAU DU PLI — `graines × plis` couples, au lieu d'une paire par graine — et testée "
           "par les rangs signés de Wilcoxon, qui ne suppose pas la normalité des écarts. La "
           "dernière colonne donne la dispersion du nombre de règles après élagage.")
enregistre("elagage", "L'élagage", cel_elagage, ren_elagage,
           "Le même ajustement, lu avant et après `prune()`. Le critère ne regarde que le pli "
           "d'entraînement ; le score est mesuré hors pli.")
enregistre("chrono", "Le coût de calcul", cel_chrono, ren_chrono,
           "Temps d'AJUSTEMENT seul (ni chargement, ni prédiction), médiane par pli, en secondes. "
           "Repris du bloc `banc` quand il a déjà été calculé (mesuré alors en parallèle, sous "
           "son `--jobs`), sinon mesuré en séquentiel sur les plis de la graine 0, quelle que "
           "soit la valeur de `--jobs`. Une seule machine, un seul fil BLAS : à lire en ordres "
           "de grandeur.")
enregistre("tete", "Sanchez contre Chebyshev à la tête", cel_tete, ren_tete,
           "Les DEUX solutions du même système `U ∘ B = y`, sur les activations réellement "
           "apprises : les couches ET sont identiques, seule la résolution de la tête change. "
           "Une unité « éteinte » est une unité dont la certitude `B` est nulle — elle ne peut "
           "plus jamais gagner le `max` de la tête.")
enregistre("litteraux", "Les littéraux", cel_litteraux, ren_litteraux,
           "Sans les littéraux `[x, 1−x]` le réseau est exactement antitone, et la largeur n'y "
           "peut rien. Chaque ligne est une architecture, `b` fixé par position ou appris.")
enregistre("coherence", "La cohérence du système de tête", cel_coherence, ren_coherence,
           "`Δ` est le résidu de la meilleure approximation de Chebyshev : `Δ = 0` signifie "
           "système cohérent, et dans ce cas les deux solutions coïncident. La dernière colonne "
           "retire itérativement l'exemple le plus violé jusqu'à la cohérence ; `≥` signale que "
           "le plafond de 25 % a été atteint sans qu'elle le soit.")
enregistre("cibles", "La cible des couches cachées", cel_cibles, ren_cibles,
           "Trois manières de dire à une couche cachée ce qu'elle doit faire, tout le reste tenu "
           "fixe. Les deux alternatives sont reconstruites (`experiences/variantes.py`) : leur "
           "code d'origine avait été retiré du dépôt.")
enregistre("switch", "Les sept régimes de l'interrupteur", cel_switch, ren_switch,
           "Architecture `[2n, 32, 32, 1]`, tout le reste identique ; seule l'origine de `b` "
           "change.")
enregistre("profondeur", "La profondeur", cel_profondeur, ren_profondeur,
           "De 1 à 5 couches ET de 32 unités, avec élagage, pour que la comparaison entre "
           "profondeurs se fasse à protocole constant.")
enregistre("variantes", "Six manières d'entraîner le même réseau", cel_variantes, ren_variantes,
           "Socle identique — même architecture, même neurone, même tête de Chebyshev, mêmes "
           "littéraux. Seule change la façon dont les unités apprennent. Mesuré SANS élagage. "
           "Les cinq témoins sont reconstruits dans `experiences/variantes.py`.")
enregistre("reglages", "Balayage des quatre réglages", cel_reglages, ren_reglages,
           "Un axe à la fois, tout le reste inchangé. Les quatre valeurs sont déclarées avant "
           "l'expérience ; ce balayage vérifie après coup qu'elles ne sont pas arbitraires.")
enregistre("regles", "Les règles apprises", cel_regles, ren_regles,
           "Sortie de la lecture sur le pli d'entraînement, graine 0, premier pli, après "
           "élagage. La couverture d'une règle est le nombre d'exemples qu'elle explique, sa "
           "précision la part de positifs parmi eux. La fidélité doit valoir 1.000 : la lecture "
           "est une identité, pas une approximation.")
enregistre("fuzzification", "Ce que la fuzzification coûte", cel_fuzz, ren_fuzz,
           "Six encodages des neuf variables de BCW, tous estimés sur le pli d'entraînement "
           "seul. « Positifs non isolables » est la part des exemples positifs qu'aucune clause "
           "exacte ne sépare de tous les négatifs. La dernière colonne compare chaque encodage à "
           "l'encodage par défaut, pli par pli.")
enregistre("real", "Six jeux de données réelles", cel_real, ren_real,
           "V2-Δ sans aucun réglage par jeu, contre CART aux défauts de scikit-learn et CART dont "
           "la profondeur est choisie par validation croisée sur le pli d'entraînement. Variables "
           "numériques encodées en trois degrés (percentiles 20/50/80 du pli d'entraînement), "
           "variables catégorielles en indicatrices ; CART reçoit les variables brutes. Taux de "
           "bonne classification, médiane ± écart-type sur les graines, et entre parenthèses la "
           "médiane du taux équilibré.")

# Markdown rendering

def chapeau(cfg, nom):
    """Return the introduction of block `nom`, followed by what `--rapide` reduces in it."""
    txt = BLOCS[nom]["chapeau"]
    if not getattr(cfg, "rapide", False):
        return txt
    if nom == "profondeur":
        return txt + (" **Calculé en MODE RAPIDE** (`--rapide`) : profondeurs "
                      + ", ".join(str(p) for p in profondeurs(cfg))
                      + f" au lieu de 1 à 5 ; {cfg.seeds} graines et {cfg.folds} plis inchangés. "
                      "Les cellules gardées sont celles d'un run complet, au bit près.")
    if nom == "reglages":
        return txt + (" **Calculé en MODE RAPIDE** (`--rapide`) : trois valeurs par axe — la plus "
                      "petite, la retenue, la plus grande — au lieu de la grille complète ("
                      + " ; ".join(f"`{code}` ∈ " + ", ".join(str(x) for x in
                                                              valeurs_axe(cfg, val, defaut))
                                   for code, _, val, defaut, _ in AXES)
                      + f"), à {cfg.seeds} graines et {cfg.folds} plis inchangés.")
    if nom in ("variantes", "switch"):
        return txt + (f" **Calculé en MODE RAPIDE** (`--rapide`) : {GRAINES_RAPIDE} graines (0 à "
                      f"{GRAINES_RAPIDE - 1}) au lieu de {cfg.seeds}, TOUTES les lignes "
                      f"conservées — c'est l'écart entre lignes qui porte la conclusion — et "
                      f"{cfg.folds} plis inchangés. Ces cellules portent le suffixe "
                      f"`|g{GRAINES_RAPIDE}` dans le store, donc elles ne se mélangent jamais à "
                      "celles d'un run complet.")
    return txt

def duree(s):
    h, r = divmod(int(s), 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

def ecrire_md(cfg, mag):
    lignes = [
        f"# Toutes les mesures du rapport, en validation croisée à {cfg.folds} plis", "",
        f"Produit par `experiences/banc_cv.py` — **{cfg.folds} plis**, **{cfg.seeds} graine"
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
        "**Lecture des cellules.** `…` = pas encore calculé, `**erreur**` = cellule en échec "
        "(trace en fin de bloc). Le fichier est réécrit après chaque cellule.", "",
        f"**Calcul.** Les {cfg.seeds} × {cfg.folds} couples (graine, pli) de chaque cellule sont "
        "indépendants et calculés en parallèle sur "
        + ("tous les cœurs de la machine" if cfg.jobs < 0 else f"{cfg.jobs} processus")
        + " (`--jobs`), À L'INTÉRIEUR de la cellule : les prédictions hors pli sont recollées par "
        "leurs indices, donc les scores sont ceux du calcul séquentiel, au bit près. Le bloc "
        "`chrono` mesure ses propres temps en séquentiel."
        + (" **MODE RAPIDE actif** (`--rapide`) : les blocs `profondeur`, `reglages`, `variantes` "
           "et `switch` tournent sur des grilles réduites, chacun le dit dans son chapeau ; tous "
           "les autres blocs sont ceux d'un run complet." if cfg.rapide else ""), "",
        "---", "",
    ]
    for nom in cfg.blocs:
        b = BLOCS[nom]
        lignes += [f"## {b['titre']}", "", f"*Bloc `{nom}`.* {chapeau(cfg, nom)}", ""]
        try:
            lignes += b["rendu"](cfg, mag)
        except Exception:
            lignes += ["> rendu impossible :", "", "```", traceback.format_exc(), "```"]
        erreurs = [(cle, mag.erreur(cle)) for cle, _, _ in b["cellules"](cfg)
                   if mag.erreur(cle) is not None]
        if erreurs:
            lignes += ["", f"**{len(erreurs)} cellule(s) en erreur :**", ""]
            for cle, err in erreurs:
                derniere = [l for l in str(err).strip().splitlines() if l.strip()][-1]
                lignes.append(f"- `{cle}` — `{derniere}`")
        lignes += ["", "---", ""]
    texte = "\n".join(lignes).rstrip() + "\n"
    if cfg.out:
        dossier = os.path.dirname(os.path.abspath(cfg.out))
        if dossier:
            os.makedirs(dossier, exist_ok=True)
        tmp = cfg.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(texte)
        os.replace(tmp, cfg.out)
    return texte

# Driver

def main():
    ap = argparse.ArgumentParser(
        description="Every measurement of the report, in stratified cross-validation.")
    ap.add_argument("--blocs", nargs="+", default=list(BLOCS), choices=list(BLOCS), metavar="BLOC",
                    help=f"blocks to compute, among {list(BLOCS)} (default: all)")
    ap.add_argument("--seeds", type=int, default=5, help="number of model seeds (default 5)")
    ap.add_argument("--folds", type=int, default=5, help="number of folds (default 5)")
    ap.add_argument("--jobs", type=int, default=-1,
                    help="worker processes, spread over the (seed, fold) units inside each "
                         "cell (default -1: all cores; 1: sequential, for debugging). The "
                         "results do not depend on this number")
    ap.add_argument("--rapide", action="store_true",
                    help="reduce the grids of the exploratory blocks only (profondeur, "
                         "reglages, variantes, switch); the blocks used in the body of the "
                         "report are unchanged")
    ap.add_argument("--cellules", nargs="+", default=None, metavar="MOTIF",
                    help="compute only the cells whose key matches one of the patterns "
                         "(shell wildcards, e.g. `banc|monk1|*`); the rendering stays complete")
    ap.add_argument("--out", default=os.path.join(RACINE, "resultats", "BANC_CV.md"),
                    help="output Markdown file (default: resultats/BANC_CV.md)")
    ap.add_argument("--store", default=os.path.join(RACINE, "resultats", "banc_cv.json"),
                    help="resumable JSON store (default: resultats/banc_cv.json)")
    ap.add_argument("--retry-erreurs", action="store_true",
                    help="recompute the cells stored as errors")
    cfg = ap.parse_args()

    global MAG
    jobs = cfg.jobs or 1         # `--jobs 0` is read as sequential
    protocole.regle_jobs(jobs)
    # the key prefix holds the protocol, so several protocols can share one store
    MAG = Magasin(cfg.store, f"s{cfg.seeds}f{cfg.folds}")

    taches = [(nom, c) for nom in cfg.blocs for c in BLOCS[nom]["cellules"](cfg)]
    if cfg.cellules:
        taches = [(nom, c) for nom, c in taches
                  if any(fnmatch.fnmatch(c[0], motif) for motif in cfg.cellules)]
    total = len(taches)
    print(f"# banc_cv — {cfg.folds} plis, {cfg.seeds} graines, {len(cfg.blocs)} bloc(s), "
          f"{total} cellule(s)\n"
          f"  jobs   {'tous les cœurs' if jobs < 0 else jobs} "
          f"(couples graine×pli, dans la cellule)"
          + ("  ·  MODE RAPIDE" if cfg.rapide else "") + "\n"
          f"  store  {cfg.store}\n  sortie {cfg.out}", flush=True)
    ecrire_md(cfg, MAG)          # write the file before the first cell is computed

    depart, faits, sautes, echoues = time.time(), 0, 0, 0
    for i, (nom, (cle, etiquette, fn)) in enumerate(taches, 1):
        if MAG.a(cle) and not (cfg.retry_erreurs and MAG.erreur(cle) is not None):
            sautes += 1
            print(f"[{i:4d}/{total}] {cle:<44} déjà fait", flush=True)
            continue
        t0 = time.time()
        try:
            MAG.ecrire(cle, True, fn(cfg))
            etat, faits = "ok", faits + 1
        except Exception:
            trace = traceback.format_exc()
            MAG.ecrire(cle, False, trace)
            etat, echoues = "ERREUR", echoues + 1
            print(f"\n!! {cle} — {etiquette}\n{trace}", flush=True)
        ecrire_md(cfg, MAG)
        print(f"[{i:4d}/{total}] {cle:<44} {etat:>7}  {time.time() - t0:8.1f}s  "
              f"(total {duree(time.time() - depart)})", flush=True)

    ecrire_md(cfg, MAG)
    print(f"\n→ {faits} calculée(s), {sautes} reprise(s), {echoues} en erreur — "
          f"{duree(time.time() - depart)}\n→ écrit dans {cfg.out}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
