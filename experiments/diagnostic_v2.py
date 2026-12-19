"""Two replayable demonstrations of why the published V2 network fails.

    python -m experiments.diagnostic_v2 --sections B

    B  the aggregator: a convex mix of solutions is not a solution (minimal counter-example,
       then success counts on systems that are consistent by construction)
    A  the credit: the back-propagated target does not split the work between neurons (distinct
       targets received, redundant units, single-factor experiment on the assignment rule)
"""
import argparse

import numpy as np

from common.data import train_val_split
from common.fuzzy import chebyshev, impl, literals, mmp_batch
from common.network_v2 import V2Net
from experiments.datasets import DATASETS, score
from models.v2.credit_delta import V2Delta

TOL = 1e-9
DATASET_KEYS = ["xnor", "monk1", "ttt"]


# Section B: the aggregator
def section_b():
    print("\n# §B — un mélange convexe de solutions n'est pas une solution\n")

    print("## B1. Contre-exemple minimal (vérifiable à la main)\n")
    G = np.array([[1.0, 1.0]])
    y = np.array([0.6])
    b1, b2 = np.array([0.6, 0.0]), np.array([0.0, 0.6])
    mid_b = 0.5 * (b1 + b2)

    def output(b):
        return float(mmp_batch(b[None, :], G).ravel()[0])

    print("Système à UNE équation et DEUX inconnues :   `max( min(b₁,1) , min(b₂,1) ) = 0.6`")
    print("c'est-à-dire simplement   `max(b₁, b₂) = 0.6`.\n")
    print("| `b` | `max(b₁,b₂)` | cible | solution ? |")
    print("|---|---|---|---|")
    for caption, b in (("b¹ = (0.6, 0.0)", b1), ("b² = (0.0, 0.6)", b2),
                   ("**(b¹+b²)/2 = (0.3, 0.3)**", mid_b)):
        s = output(b)
        print(f"| {caption} | {s:.1f} | {y[0]:.1f} | {'OUI' if abs(s - y[0]) < 1e-12 else '**NON**'} |")
    print("\n**Deux solutions exactes dont la moyenne n'en est pas une.** L'ensemble des solutions")
    print("d'un système max-min n'est donc PAS CONVEXE — c'est une réunion de faces, pas un convexe.")
    print("Toute règle de mise à jour par combinaison convexe est par conséquent sans fondement :")
    print("elle peut sortir de l'ensemble des solutions même en partant de deux solutions exactes.")

    print("\n## B2. Ce que dit le théorème, et ce que fait V2\n")
    print("**Théorème (Sanchez, 1976).** Le système `Γ ∘ b = y` est cohérent si et seulement si")
    print("`b* = min_n impl(Γ_n, y_n)` en est solution ; `b*` est alors la PLUS GRANDE solution.")
    print("Autrement dit : la bonne agrégation des solutions par équation est le **`min`**, et lui seul.\n")
    print("**Ce que fait V2** (`common/network_v2.py`, `_step1_weights`) :\n")
    print("```\na_new = impl(x, cible)                 # la plus grande solution DE CET EXEMPLE — correct")
    print("A     = (1 − λ)·A + λ·a_new            # agrégation par mélange convexe — hors théorème\n```")
    print("Le premier terme est juste, le second remplace un `min` par une moyenne mobile.")

    print("\n## B3. Vérification statistique, sur des systèmes COHÉRENTS PAR CONSTRUCTION\n")
    print("Protocole, pour chaque système : on tire `Γ ~ U[0,1]^(N×W)` et une solution `true_b ~ U[0,1]^W`,")
    print("puis on POSE `y := Γ ∘ true_b`. Le système admet donc au moins une solution, par construction —")
    print("aucun échec ne peut être imputé à une incohérence. On calcule ensuite la plus grande solution")
    print("de chaque ÉQUATION prise seule, `S_n = impl(Γ_n, y_n)`, puis on les agrège, et on teste si le")
    print("résultat vérifie les `N` équations à `1e-9` près.\n")
    print("| taille `N × W` | `min` (Sanchez) | moyenne | médiane | `max` | **règle de V2** (λ=0.5 séquentiel) |")
    print("|---|---|---|---|---|---|")
    for N, W in ((5, 3), (20, 6), (50, 12), (100, 20)):
        rng = np.random.default_rng(0)
        ok = {k: 0 for k in ("min", "moy", "med", "max", "v2")}
        n_trials = 300
        for _ in range(n_trials):
            G = rng.random((N, W))
            y = mmp_batch(rng.random(W)[None, :], G).ravel()
            S = impl(G, y[:, None])
            cands = {"min": S.min(axis=0), "moy": S.mean(axis=0),
                     "med": np.median(S, axis=0), "max": S.max(axis=0)}
            b = np.ones(W)
            for n in range(N):                       # the V2 rule: sequential moving average
                b = 0.5 * b + 0.5 * S[n]
            cands["v2"] = b
            for k, c in cands.items():
                if np.abs(mmp_batch(c[None, :], G).ravel() - y).max() <= 1e-9:
                    ok[k] += 1
        print(f"| {N} × {W} | **{ok['min']}/{n_trials}** | {ok['moy']}/{n_trials} | "
              f"{ok['med']}/{n_trials} | {ok['max']}/{n_trials} | **{ok['v2']}/{n_trials}** |")
    print("\nLe `min` résout **tous** les systèmes, à toute taille — c'est le théorème, et cette ligne")
    print("sert surtout de contrôle que le protocole est correct. Les autres agrégations n'en résolvent")
    print("**aucun dès `20×6`**. Sur les tout petits systèmes (`5×3`) elles en attrapent 1 à 6 sur 300 :")
    print("des cas dégénérés où toutes les équations pointent la même coordonnée et où la moyenne")
    print("coïncide avec le `min`. Ce résidu disparaît dès qu'il y a de quoi se contredire, et il ne")
    print("dépend pas de `λ` — la ligne « règle de V2 » est la règle du dépôt, exactement.")


# Section A: the credit
def _received_targets(key, W=32, seed=0):
    """Count the distinct targets that the `W` hidden neurons receive for one example, read from
    the unmodified backward pass of `V2Net`.

    Returns `(median count over the examples, share of targets equal to y)`."""
    Xtr, ytr, _, _ = DATASETS[key][1](seed)
    L = literals(np.asarray(Xtr, float))
    Xt, yt, _, _ = train_val_split(L, np.asarray(ytr, float))
    net = V2Net([L.shape[1], W, 1], seed=seed)
    net.b = [np.zeros(W), np.ones(1)]
    distinct, equal_to_y = [], 0
    for x, y0 in zip(Xt, yt):
        acts = net.forward(x)
        t = np.array([y0])
        for k in reversed(range(net.n_layers)):
            if k == 0:
                distinct.append(len(np.unique(np.round(t, 9))))
                equal_to_y += int(np.isclose(t, y0).sum())
            t = net.backward_layer(k, acts[k], t, 1e-9, 0.05, 1e-2)
    return int(np.median(distinct)), equal_to_y / (len(Xt) * W)


def _cover(L, y, W, mode, seed=0):
    """One AND layer learned by the meet; `mode` sets which unit answers for which positive.

    `uniforme`        every unit absorbs every positive (common target, the V2 case)
    `aleatoire`       each positive goes to one unit drawn at random (control)
    `responsabilite`  each positive not yet covered goes to the first unit whose activation
                      stays `<= y` on every example after absorbing it, else to a new unit

    Returns `(A, U)`."""
    rng = np.random.default_rng(seed)
    N, d = L.shape
    A = np.ones((W, d))
    U = np.zeros((N, W))
    fid = np.zeros(W, bool)
    n_seeded = 0

    def assign(i, a):
        A[i] = a
        U[:, i] = 1.0 - np.minimum(a, L).max(axis=1)
        fid[i] = bool((U[:, i] <= y + TOL).all())

    for n in np.argsort(-y, kind="stable"):
        if y[n] <= TOL:
            break
        loc = impl(L[n], 1.0 - y[n])
        if mode == "uniform":
            for i in range(W):
                assign(i, np.minimum(A[i], loc))
        elif mode == "aleatoire":
            i = int(rng.integers(W))
            assign(i, np.minimum(A[i], loc))
        else:
            u = U[n, :n_seeded]
            if n_seeded and (fid[:n_seeded] & (u >= y[n] - TOL)).any():
                continue
            slot = -1
            for i in np.argsort(-u, kind="stable"):
                trial = np.minimum(A[i], loc)
                if (1.0 - np.minimum(trial, L).max(axis=1) <= y + TOL).all():
                    slot = int(i)
                    assign(i, trial)
                    break
            if slot < 0 and n_seeded < W and loc.max() > 1.0 - y[n] + TOL:
                assign(n_seeded, loc)
                n_seeded += 1
    return A, U


def section_a(seeds):
    print("\n# §A — la cible rétropropagée ne répartit pas le travail\n")

    print("## A1. Le fait : combien de cibles distinctes les neurones reçoivent-ils ?\n")
    print("On instrumente la passe arrière de `V2Net` telle qu'elle est écrite, sur une couche de 32")
    print("neurones, et on lit la cible que chacun reçoit pour un même exemple.\n")
    print("| jeu | cibles DISTINCTES pour 32 neurones (médiane) | part des cibles égales à `y` |")
    print("|---|---|---|")
    for k in DATASET_KEYS:
        d, share = _received_targets(k)
        print(f"| {DATASETS[k][0]} | **{d} / 32** | **{100*share:.0f} %** |")
    print("\nÀ lire précisément, et sans généraliser au-delà de la mesure :")
    print("* sur **MONK-1 et TTT**, les 32 neurones reçoivent **une seule et même valeur** de cible.")
    print("  La passe arrière ne dit littéralement à personne de quoi il est responsable.")
    print("* sur **XNOR** elle différencie un peu (12 valeurs pour 32 neurones) — la cible y est")
    print("  graduée, donc l'inversion produit des valeurs variées. L'argument de cette section porte")
    print("  donc pleinement sur les jeux à cible binaire ; l'échec de XNOR a une autre cause déjà")
    print("  identifiée (l'effondrement de la plus grande solution sur cible graduée, cf. D1).")

    print("\n## A2. La conséquence, d'abord prouvée puis mesurée\n")
    print("**Proposition.** Si les `W` unités reçoivent la même suite de cibles et sont mises à jour par")
    print("le meet, alors après avoir vu les exemples `1..N` chacune vaut `A_i = min(A_i⁰, G)` avec")
    print("`G = min_n impl(ℓ_n, 1−y_n)` le meet GLOBAL, **le même pour toutes**. Chaque unité est donc")
    print("un sur-ensemble de contraintes de `G` : elles ne peuvent pas couvrir deux régions différentes.")
    print("Partant du neutre (`A⁰ = 1`), elles sont même toutes **identiques**.\n")
    print("Vérification, `W = 32` :\n")
    print("| jeu | unités DISTINCTES sous cible commune | sous responsabilité |")
    print("|---|---|---|")
    for k in DATASET_KEYS:
        Xtr, ytr, _, _ = DATASETS[k][1](0)
        L = literals(np.asarray(Xtr, float))
        yv = np.asarray(ytr, float).ravel()
        Au, _ = _cover(L, yv, 32, "uniform")
        Ar, _ = _cover(L, yv, 32, "responsabilite")
        print(f"| {DATASETS[k][0]} | **{len(np.unique(np.round(Au, 9), axis=0))} / 32** | "
              f"{len(np.unique(np.round(Ar, 9), axis=0))} / 32 |")

    print("\n## A3. L'expérience à facteur unique\n")
    print("Tout est tenu FIXE — architecture `[2n, 32, 1]`, `b = (0,1)`, littéraux, agrégation par le")
    print("meet, tête de Chebyshev, une seule passe. **Seule change la règle qui attribue les exemples.**")
    print("La troisième ligne est le contrôle qui compte : répartir au hasard, ce n'est pas répartir.\n")
    print("| règle d'attribution | " + " | ".join(DATASETS[k][0] for k in DATASET_KEYS) + " |")
    print("|" + "---|" * (len(DATASET_KEYS) + 1))
    for caption, mode in (("cible commune à toutes les unités (V2)", "uniform"),
                      ("attribution ALÉATOIRE (contrôle)", "aleatoire"),
                      ("**responsabilité** (1re unité fidèle)", "responsabilite")):
        cells = []
        for k in DATASET_KEYS:
            _, loader, task, _ = DATASETS[k]
            v = []
            for s in range(seeds):
                Xtr, ytr, Xte, yte = loader(s)
                L = literals(np.asarray(Xtr, float))
                yv = np.asarray(ytr, float).ravel()
                A, U = _cover(L, yv, 32, mode, seed=s)
                Bh = chebyshev(U, yv)
                m = V2Delta([A], Bh)        # one AND layer and an OR head: same forward pass
                v.append(score(task, yte, m.predict_proba(Xte)))
            cells.append(f"{np.median(v):+.3f}")
        print(f"| {caption} | " + " | ".join(cells) + " |", flush=True)
    print("\nLa capacité n'est pas en cause : c'est la MÊME architecture, le MÊME neurone et le MÊME")
    print("agrégateur sur les trois lignes. Seule l'attribution des exemples change, et elle fait tout")
    print("l'écart. L'attribution aléatoire montre en outre qu'il ne suffit pas de répartir : il faut")
    print("répartir en gardant chaque groupe cohérent, ce que fait le test de fidélité.")


def main():
    ap = argparse.ArgumentParser(description="Why V2 fails: two replayable demonstrations.")
    ap.add_argument("--seeds", type=int, default=3, help="seeds of experiment A3 (default 3)")
    ap.add_argument("--sections", nargs="+", default=["B", "A"], choices=["A", "B"],
                    help="B: the aggregator; A: the credit (default: both)")
    a = ap.parse_args()
    if "B" in a.sections:
        section_b()
    if "A" in a.sections:
        section_a(a.seeds)


if __name__ == "__main__":
    main()
