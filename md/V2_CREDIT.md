# V2-crédit — le crédit par `Δ`, avec `y` à chaque couche

> **Note (décembre 2026).** Document de conception rédigé pendant le stage, laissé tel quel. Les chemins qu'il cite datent d'avant la réorganisation du dépôt : `benchmark.py` est devenu `experiences/banc.py`, `banc_cv.py` → `experiences/banc_cv.py`, `piste_profondeur.py` → `experiences/interrupteur.py`. Ses chiffres sont en découpage 50/50 ; ceux du mémoire, en validation croisée, sont dans `resultats/BANC_CV.md`.

Document de **trace**. `md/RESEAU_FINAL.md` ne décrit plus que le schéma retenu ; tout ce qui a été
essayé autour de lui est ici : les variantes sur l'endroit où `y` entre, les ablations de la règle
par unité, et les entraînements indépendants qui servent de témoins.

---

## 0. Le schéma retenu, en dix lignes

```
pour chaque couche ET :
    5 époques :
        ① matrice de coûts (P positifs × W unités)
        ② chaque positif → ses K = 2 unités les moins coûteuses
        ③ chaque unité   → relâcher-ou-réparer sur sa grappe
    vocabulaire de l'étage suivant = [littéraux, U, 1−U]
tête : B = chebyshev(U, y)
puis : élagage
```

`coût(n, i) = max_m ( u_cand(m) − y_m )⁺` où `cand = min(A_i, impl(ℓ_n, 1−y_n))` : le débordement
qu'aurait l'unité `i` si elle absorbait `n`. Ce débordement **est** le `Δ` de Chebyshev de la grappe
augmentée, à ceci près qu'il est évalué en `Δ = 0` ; on a `E(0) ≥ Δ*` et `E(0) = 0 ⟺ Δ* = 0`, donc
il majore et il s'annule au bon endroit. Dérivation complète : `md/RESEAU_FINAL.md` §3.

**Chaque couche est entraînée contre la même `y`.** C'est le point que ce document interroge.

---

## 1. Faut-il vraiment `y` à chaque couche ?

Le schéma est glouton : chaque couche couvre `y` toute seule, la suivante ne peut plus que rustiner.
Deux alternatives ont été construites et mesurées. Aucune ne revient à la cible propagée
`impl(B_i, y_n)`, **prouvée dégénérée** (une seule cible distincte sur 32, sur les quatre jeux
binaires) — c'est le mur de l'homogénéisation, et il est infranchissable de ce côté.

### 1.1 Propager ce que la couche du dessus demande

Une fois la couche 2 apprise, ses clauses portent des vétos sur les colonnes `u_m` et `¬u_m` du
vocabulaire, et ces vétos sont **différenciés par `m`** — ce qui manquait à `impl(B_i, y)` :

| véto sur | ce que ça impose à l'unité `m` de la couche 1 |
|---|---|
| `¬u_m` | `u_m ≥ t` — un **plancher** |
| `u_m` | `u_m ≤ 1−t` — un **plafond** |

Le même système à deux côtés, donc la même résolution. On amorce la couche 1 contre `y`, puis on
alterne : couche 2 contre `y`, couche 1 contre les demandes de la couche 2. **`y` n'entre plus qu'au
sommet.** À 1 tour d'alternance au lieu de 3, la moyenne tombe à .954.

### 1.2 La couche cachée apprend l'**erreur**, jamais `y`

Aplati, le réseau calcule `ŷ = OU_i (conjonction SAUF SI une unité cachée s'allume)` : la couche
cachée y est **subordonnée**, elle sert à dire quand la règle du dessus se trompe. Sa cible naturelle
est donc l'erreur de cette règle. D'où une construction dans l'ordre de la logique :

```
① une règle PLATE sur les littéraux                    contre `y`
② ses faux positifs :  (ŷ − y)⁺
③ la couche cachée s'allume exactement là              contre l'ERREUR
④ la sortie reprise sur [ℓ, U, 1−U], où ¬u_m existe    contre `y`
```

C'est le schéma le plus défendable des trois : « une règle, puis ses exceptions » plutôt que « chaque
couche refait le même travail ».

### 1.3 Les trois schémas, 5 graines

| | XNOR | MONK-1 | MONK-2 | TTT | BCW | **moy** |
|---|---|---|---|---|---|---|
| **`y` à chaque couche** *(retenu)* | .998 | 1.000 | **.912** | **.996** | .939 | **.969** |
| cibles d'en haut, 3 tours (§1.1) | .995 | 1.000 | .903 | .969 | .924 | .958 |
| exceptions (§1.2) | .997 | 1.000 | .847 | .985 | **.950** | .956 |

**Conclusion.** Le glouton n'est **pas nécessaire** — deux schémas fonctionnent sans lui — mais il
reste meilleur de .011 à .013, et l'écart se concentre sur MONK-2 et TTT, les jeux les plus
structurés. Le schéma « exceptions » donne en revanche le **meilleur BCW du dépôt** (.950, au-dessus
de CART), cohérent avec un constat répété ici : le réel bruité préfère les schémas qui construisent
par correction d'erreur.

C'est un arbitrage assumé, pas une nécessité démontrée. Si le critère devient l'élégance de la
construction plutôt que le score, §1.2 est le bon candidat.

> ⚠️ Le fumigène à une graine annonçait MONK-2 à .921 pour « exceptions ». À 5 graines : **.847**.
> Une graine ne vaut rien.

---

## 2. Ablation de la règle par unité

L'étape « relâcher-ou-réparer » est la plus lourde du code : une boucle, deux branches, un retrait
ciblé. On l'ampute de trois façons, crédit par `Δ` inchangé.

| règle par unité | XNOR | MONK-1 | MONK-2 | TTT | BCW | **moy** |
|---|---|---|---|---|---|---|
| **A** relâcher-ou-réparer *(retenue)* | 0.995 | 1.000 | **0.824** | **0.933** | **0.904** | **0.931** |
| **B** relâcher seulement | 0.995 | 1.000 | 0.699 | **0.380** | 0.693 | 0.753 |
| **C** retirer seulement (sélection gloutonne) | **−1.715** | 1.000 | 0.824 | 0.925 | 0.789 | 0.365 |
| **D** meet brut, aucun traitement | 0.996 | 1.000 | 0.699 | 0.380 | 0.693 | 0.754 |

Regarder **où** chacune casse : **B** s'effondre sur TTT et MONK-2, les jeux **binaires** ; **C**
s'effondre sur XNOR, le jeu **gradué**. C'est exactement ce que prédit la borne

```
relâcher de Δ plafonne l'unité à 1 − Δ    ⇒    admissible ssi   Δ ≤ 1 − min y
```

— borne **nulle** en binaire (`min y = 1`), donc il faut retirer ; marge en gradué, donc on relâche.
**L'ablation ne valide pas seulement la performance, elle valide la dérivation.**

Et **B ≡ D au chiffre près** (0.753 contre 0.754, mêmes valeurs jeu par jeu) : sur cible binaire,
relâcher ne fait littéralement rien, puisque la borne vaut 0. Les deux branches sont chacune
indispensable, sur des jeux disjoints — **l'entraînement n'est pas simplifiable.**

---

## 3. Quatre entraînements indépendants — le crédit est tout le travail

Aucun ne descend du crédit par `Δ` ; tous conformes au cahier des charges, même socle.

| entraînement | XNOR | MONK-1 | MONK-2 | TTT | BCW | **moy** |
|---|---|---|---|---|---|---|
| couche cachée **aléatoire**, rien appris | −1.016 | 0.514 | 0.685 | 0.355 | 0.667 | 0.241 |
| idem, largeur 128 | −1.984 | 0.514 | 0.685 | 0.355 | 0.667 | **0.047** |
| crédit **tiré au sort** | −0.001 | 0.588 | 0.676 | 0.355 | 0.667 | 0.457 |
| crédit **géométrique** (ancres tirées) | −0.001 | 0.569 | 0.676 | 0.363 | 0.673 | 0.456 |
| **perceptron max-min** (ouvrir/fermer exact, sans `β`) | −0.002 | 0.491 | 0.537 | 0.470 | **0.912** | 0.482 |
| **crédit par `Δ`** | 0.995 | 1.000 | 0.824 | 0.933 | 0.904 | **0.931** |

Crédit au hasard 0.457, crédit géométrique 0.456, crédit par `Δ` **0.931**. Ce n'est ni le meet, ni
Chebyshev, ni la profondeur qui font la performance : **c'est qui reçoit quel exemple.**

Élargir une couche aléatoire l'**aggrave** (0.241 → 0.047 à W = 128) : plus d'unités non entraînées,
plus d'activations parasites que la tête doit veto. Les « random features » ne marchent pas ici.

Le perceptron max-min prend BCW à **0.912**, au-dessus de la référence — comme le gradient du chemin
critique (0.924) et comme C+A (0.947). Tout ce qui travaille **en ligne, exemple par exemple**, tient
mieux le réel bruité. Troisième signal concordant, avec §1.3.

> ⚠️ Les tableaux des §2 et §3 ont été mesurés **avant** que l'élagage ne devienne le défaut : leur
> référence est 0.931, pas 0.969. Ce sont les **écarts** qui portent la conclusion, pas les niveaux.

---

## 4. Les autres façons d'entraîner, écartées

Une vingtaine de pistes, leurs chiffres et le mécanisme de leur échec : `md/PISTES_PASSE_ARRIERE.md`.
Les trois enseignements qui en sortent :

- la **cible propagée** de Sanchez est dégénérée dans cette architecture (1 cible distincte sur 32) —
  ni le fan-in, ni le mélange convexe, ni `adaptative_approx` ne la réparent ;
- le `max` de la tête n'admet **exactement deux** inversions, le plafond (universel) et le plancher
  (qui exige un crédit) ; il n'y a pas de troisième option ;
- le gradient ne répare pas les clauses, il **comble les unités mortes** (mesuré : geler les unités
  vivantes ne bloque que 1 % des pas).

---

## 5. Ce qui reste ouvert

- L'ordre `E(0)` ↔ `Δ*` n'est **pas** exact sur cible graduée (Spearman 0.55–0.61 contre 1.000 en
  binaire). Que cela coûte peu est **constaté, pas prouvé**.
- Le coût du crédit est en `O(W·P·N·d)` par époque et par couche — et c'est là qu'est toute la
  performance (§3), donc il n'est pas négociable en l'état.
- `K = 2` et 5 époques n'ont pas été balayés systématiquement.
