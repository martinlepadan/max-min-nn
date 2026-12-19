# Toutes les mesures du rapport, en validation croisée à 5 plis

Produit par `banc_cv.py` — **5 plis**, **5 graines** de modèle (0 à 4).

**Protocole.** Pour chaque graine, le jeu ENTIER est découpé en 5 plis (`StratifiedKFold` en classification, `KFold` sur XNOR dont la cible est continue), `shuffle=True`, `random_state` = la graine. On parcourt les plis, on concatène les prédictions HORS PLI et on calcule UN score sur l'échantillon entier. Les 5 scores ainsi obtenus donnent la médiane et l'écart-type reportés. Chaque exemple est donc prédit exactement une fois par graine, par un modèle qui ne l'a jamais vu.

**Construction des variables.** Elle est refaite DANS CHAQUE PLI, sur le pli d'entraînement seul. Seul BCW a des paramètres à estimer : ses percentiles 20/50/80 et ses bornes sont calculés sur les plis d'entraînement, le pli de test étant clipé sur ces bornes puis passé dans les mêmes fonctions (`common.data.fuzzify_train_test`). Les autres jeux n'ont pas de paramètre à estimer — indicatrices pour MONK et TicTacToe, entrées déjà dans [0,1] pour XNOR. Aucune information de test n'entre dans la construction des variables.

**Lecture des cellules.** `…` = pas encore calculé, `**erreur**` = cellule en échec (trace en fin de bloc). Le fichier est réécrit après chaque cellule.

**Calcul.** Les 5 × 5 couples (graine, pli) de chaque cellule sont indépendants et calculés en parallèle sur tous les cœurs de la machine (`--jobs`), À L'INTÉRIEUR de la cellule : les prédictions hors pli sont recollées par leurs indices, donc les scores sont ceux du calcul séquentiel, au bit près. Le bloc `chrono` mesure ses propres temps en séquentiel. **MODE RAPIDE actif** (`--rapide`) : les blocs `profondeur`, `reglages`, `variantes` et `switch` tournent sur des grilles réduites, chacun le dit dans son chapeau ; tous les autres blocs sont ceux d'un run complet.

---

## Le banc

*Bloc `banc`.* Les modèles du dépôt, en validation croisée. Médiane ± écart-type des scores hors pli, sur les graines. R² sur la cible continue de XNOR, accuracy ailleurs, plus l'accuracy équilibrée entre parenthèses sur BCW, qui est déséquilibré.

| jeu | métrique | V2-Δ | V1 (fondateur) | V2 (fondateur) | CART (défaut) |
|---|---|---|---|---|---|
| **XNOR** | R² | 0.998 ±0.000 | -1.093 ±0.419 | -0.492 ±0.278 | 0.982 ±0.005 |
| **MONK-1** | acc | 1.000 ±0.000 | 0.500 ±0.000 | 0.500 ±0.002 | 0.924 ±0.028 |
| **MONK-2** | acc | 0.995 ±0.002 | 0.329 ±0.000 | 0.329 ±0.000 | 0.910 ±0.026 |
| **TTT** | acc | 1.000 ±0.000 | 0.653 ±0.000 | 0.347 ±0.000 | 0.934 ±0.007 |
| **BCW** | acc | 0.924 ±0.002 (0.911 ±0.005) | 0.350 ±0.000 (0.500 ±0.000) | 0.350 ±0.000 (0.500 ±0.000) | 0.944 ±0.010 (0.934 ±0.012) |
| **moyenne** |  | **0.983** | **0.148** | **0.207** | **0.939** |

---

## Comparaison appariée à CART

*Bloc `apparie`.* Les deux modèles voient EXACTEMENT les mêmes plis. La comparaison est appariée AU NIVEAU DU PLI — `graines × plis` couples, au lieu d'une paire par graine — et testée par les rangs signés de Wilcoxon, qui ne suppose pas la normalité des écarts. La dernière colonne donne la dispersion du nombre de règles après élagage.

| jeu | plis gagnés | écart moyen | Wilcoxon | p | règles |
|---|---|---|---|---|---|
| **XNOR** | 25 / 25 | +0.015 | 0.0 | <0.001 | 2 ±0.00 |
| **MONK-1** | 23 / 25 | +0.083 | 0.0 | <0.001 | 4 ±0.00 |
| **MONK-2** | 17 / 25 | +0.077 | 1.0 | <0.001 | 15 ±0.20 |
| **TTT** | 25 / 25 | +0.064 | 0.0 | <0.001 | 8 ±0.00 |
| **BCW** | 5 / 25 | -0.018 | 45.0 | 0.005 | 2 ±0.92 |

---

## L'élagage

*Bloc `elagage`.* Le même ajustement, lu avant et après `prune()`. Le critère ne regarde que le pli d'entraînement ; le score est mesuré hors pli.

| jeu | unités | littéraux/clause | score avant | score après |
|---|---|---|---|---|
| **XNOR** | 32 → **2** | 68.0 → **2.0** | 0.997 ±0.000 | **0.998 ±0.000** |
| **MONK-1** | 32 → **4** | 76.7 → **1.2** | 1.000 ±0.000 | **1.000 ±0.000** |
| **MONK-2** | 32 → **15** | 42.7 → **5.1** | 0.965 ±0.007 | **0.995 ±0.002** |
| **TTT** | 32 → **8** | 44.8 → **1.6** | 0.967 ±0.007 | **1.000 ±0.000** |
| **BCW** | 32 → **2** | 91.8 → **1.0** | 0.884 ±0.011 | **0.924 ±0.002** |
| **moyenne** |  |  | **0.963** | **0.983** |

---

## Le coût de calcul

*Bloc `chrono`.* Temps d'AJUSTEMENT seul (ni chargement, ni prédiction), médiane par pli, en secondes. Repris du bloc `banc` quand il a déjà été calculé (mesuré alors en parallèle, sous son `--jobs`), sinon mesuré en séquentiel sur les plis de la graine 0, quelle que soit la valeur de `--jobs`. Une seule machine, un seul fil BLAS : à lire en ordres de grandeur.

| jeu | V2-Δ | V1 (fondateur) | V2 (fondateur) | CART (défaut) |
|---|---|---|---|---|
| **XNOR** | 166.81 | 4.15 | 20.85 | <0.01 |
| **MONK-1** | 23.42 | 2.45 | 29.79 | <0.01 |
| **MONK-2** | 42.41 | 2.33 | 29.67 | <0.01 |
| **TTT** | 227.42 | 8.46 | 139.31 | <0.01 |
| **BCW** | 221.52 | 5.78 | 91.24 | <0.01 |

---

## Sanchez contre Chebyshev à la tête

*Bloc `tete`.* Les DEUX solutions du même système `U ∘ B = y`, sur les activations réellement apprises : les couches ET sont identiques, seule la résolution de la tête change. Une unité « éteinte » est une unité dont la certitude `B` est nulle — elle ne peut plus jamais gagner le `max` de la tête.

| jeu | unités éteintes (Sanchez) | score Sanchez | unités éteintes (Chebyshev) | score Chebyshev |
|---|---|---|---|---|
| **XNOR** | 0 / 32 | -3.877 ±0.083 | 0 / 32 | **+0.997 ±0.000** |
| **MONK-1** | 24 / 32 | +1.000 ±0.000 | 24 / 32 | **+1.000 ±0.000** |
| **MONK-2** | 0 / 32 | +0.965 ±0.007 | 0 / 32 | **+0.965 ±0.007** |
| **TTT** | 5 / 32 | +0.967 ±0.007 | 5 / 32 | **+0.967 ±0.007** |
| **BCW** | 21 / 32 | +0.717 ±0.007 | 0 / 32 | **+0.884 ±0.011** |

---

## Les littéraux

*Bloc `litteraux`.* Sans les littéraux `[x, 1−x]` le réseau est exactement antitone, et la largeur n'y peut rien. Chaque ligne est une architecture, `b` fixé par position ou appris.

| configuration | XNOR | MONK-1 | MONK-2 | TTT | BCW | moy |
|---|---|---|---|---|---|---|
| **avec** littéraux, `[32,32]`, `b` position | +0.997 | +1.000 | +0.965 | +0.967 | +0.880 | **0.962** |
| sans littéraux, `[32]`, `b` appris | +0.224 | +0.995 | +0.868 | +0.966 | +0.654 | **0.742** |
| sans littéraux, `[32,16,8]`, `b` position | +0.556 | +1.000 | +0.785 | +0.850 | +0.792 | **0.797** |
| sans littéraux, `[32,16]`, `b` appris | +0.254 | +1.000 | +0.873 | +0.965 | +0.786 | **0.775** |
| sans littéraux, `[32,16,8]`, `b` appris | -0.450 | +1.000 | +0.780 | +0.809 | +0.763 | **0.580** |
| sans littéraux, `[16,32,16]`, `b` appris | +0.264 | +1.000 | +0.903 | +0.967 | +0.656 | **0.758** |
| sans littéraux, `[24,24,24,24]`, `b` appris | +0.290 | +1.000 | +0.933 | +0.980 | +0.663 | **0.773** |

---

## La cohérence du système de tête

*Bloc `coherence`.* `Δ` est le résidu de la meilleure approximation de Chebyshev : `Δ = 0` signifie système cohérent, et dans ce cas les deux solutions coïncident. La dernière colonne retire itérativement l'exemple le plus violé jusqu'à la cohérence ; `≥` signale que le plafond de 25 % a été atteint sans qu'elle le soit.

| jeu | Δ (Chebyshev) | équations violées | unités éteintes (Sanchez) | exemples à retirer |
|---|---|---|---|---|
| **XNOR** | **0.050** | 800 / 800 | 0 / 32 | ≥ 25.0 % |
| **MONK-1** | **0.000** | 0 / 346 | 24 / 32 | 0.0 % |
| **MONK-2** | **0.000** | 0 / 346 | 0 / 32 | 0.0 % |
| **TTT** | **0.000** | 0 / 766 | 5 / 32 | 0.0 % |
| **BCW** | **1.000** | 196 / 546 | 21 / 32 | ≥ 24.9 % |

---

## La cible des couches cachées

*Bloc `cibles`.* Trois manières de dire à une couche cachée ce qu'elle doit faire, tout le reste tenu fixe. Les deux alternatives sont reconstruites à partir de `md/V2_CREDIT.md` §1 : leur code avait été retiré du dépôt.

| variante | XNOR | MONK-1 | MONK-2 | TTT | BCW | moy |
|---|---|---|---|---|---|---|
| **`y` à chaque couche** *(retenu)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| demandes de la couche supérieure | 0.998 | 1.000 | 0.995 | 1.000 | 0.919 | **0.982** |
| erreur de la règle du dessus | 0.998 | 1.000 | 0.972 | 1.000 | 0.922 | **0.978** |

---

## Les sept régimes de l'interrupteur

*Bloc `switch`.* Architecture `[2n, 32, 32, 1]`, tout le reste identique ; seule l'origine de `b` change. **Calculé en MODE RAPIDE** (`--rapide`) : 2 graines (0 à 1) au lieu de 5, TOUTES les lignes conservées — c'est l'écart entre lignes qui porte la conclusion — et 5 plis inchangés. Ces cellules portent le suffixe `|g2` dans le store, donc elles ne se mélangent jamais à celles d'un run complet.

| régime de `b` | XNOR | MONK-1 | MONK-2 | TTT | BCW | moy | `b` méd |
|---|---|---|---|---|---|---|---|
| **position** (0 aux ET, 1 à la tête) = sans switch | +0.997 | +1.000 | +0.962 | +0.973 | +0.888 | **0.964** | 0.00 |
| appris, grille binaire `{0,1}`, objectif Δ | +0.996 | +1.000 | +0.931 | +0.971 | +0.846 | **0.949** | 0.00 |
| appris, grille `[0, .2, .4, .6, .8, 1]`, objectif Δ | +0.996 | +1.000 | +0.931 | +0.971 | +0.838 | **0.947** | 0.00 |
| règle de l'article (`_step1_weights`) | +0.980 | +1.000 | +0.887 | +0.948 | +0.794 | **0.922** | 1.00 |
| aléatoire binaire `{0,1}`, gelé | +0.983 | +1.000 | +0.887 | +0.948 | +0.794 | **0.922** | 1.00 |
| aléatoire `U[0,1]`, gelé | +0.070 | +1.000 | +0.863 | +0.938 | +0.811 | **0.737** | 0.54 |
| `b = 1/2` partout (zone morte de `equ`) | -0.005 | +0.500 | +0.671 | +0.347 | +0.650 | **0.433** | 0.50 |

---

## La profondeur

*Bloc `profondeur`.* De 1 à 5 couches ET de 32 unités, avec élagage, pour que la comparaison entre profondeurs se fasse à protocole constant. **Calculé en MODE RAPIDE** (`--rapide`) : profondeurs 1, 2, 3 au lieu de 1 à 5 ; 5 graines et 5 plis inchangés. Les cellules gardées sont celles d'un run complet, au bit près.

| variante | XNOR | MONK-1 | MONK-2 | TTT | BCW | moy |
|---|---|---|---|---|---|---|
| 1 couche(s) ET | 0.997 | 1.000 | 0.972 | 1.000 | 0.921 | **0.978** |
| 2 couche(s) ET *(retenu)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| 3 couche(s) ET | 0.998 | 1.000 | 0.995 | 1.000 | 0.919 | **0.983** |

---

## Six manières d'entraîner le même réseau

*Bloc `variantes`.* Socle identique — même architecture, même neurone, même tête de Chebyshev, mêmes littéraux. Seule change la façon dont les unités apprennent. Mesuré SANS élagage. Les cinq témoins sont reconstruits à partir de `md/V2_CREDIT.md` §3. **Calculé en MODE RAPIDE** (`--rapide`) : 2 graines (0 à 1) au lieu de 5, TOUTES les lignes conservées — c'est l'écart entre lignes qui porte la conclusion — et 5 plis inchangés. Ces cellules portent le suffixe `|g2` dans le store, donc elles ne se mélangent jamais à celles d'un run complet.

| variante | XNOR | MONK-1 | MONK-2 | TTT | BCW | moy |
|---|---|---|---|---|---|---|
| couches ET **aléatoires**, rien appris | -0.947 | +0.500 | +0.671 | +0.347 | +0.650 | **0.244** |
| idem, largeur 128 | -1.710 | +0.500 | +0.671 | +0.347 | +0.650 | **0.091** |
| crédit **tiré au sort** | +0.502 | +0.913 | +0.698 | +0.654 | +0.840 | **0.721** |
| crédit **géométrique** (ancres tirées) | +0.998 | +0.750 | +0.672 | +0.373 | +0.884 | **0.735** |
| **perceptron max-min** (ouvrir/fermer exact, sans `β`) | -0.007 | +0.509 | +0.671 | +0.559 | +0.772 | **0.501** |
| **crédit par Δ** | +0.997 | +1.000 | +0.962 | +0.973 | +0.889 | **0.964** |

---

## Balayage des quatre réglages

*Bloc `reglages`.* Un axe à la fois, tout le reste inchangé. Les quatre valeurs sont déclarées avant l'expérience ; ce balayage vérifie après coup qu'elles ne sont pas arbitraires. **Calculé en MODE RAPIDE** (`--rapide`) : trois valeurs par axe — la plus petite, la retenue, la plus grande — au lieu de la grille complète (`K` ∈ 1, 2, 4 ; `E` ∈ 1, 5, 8 ; `D` ∈ 1, 2, 5 ; `W` ∈ 8, 32, 64), à 5 graines et 5 plis inchangés.

| réglage | XNOR | MONK-1 | MONK-2 | TTT | BCW | moy |
|---|---|---|---|---|---|---|
| unités créditées par exemple (`K`) = 1 | 0.998 | 1.000 | 1.000 | 1.000 | 0.936 | **0.987** |
| unités créditées par exemple (`K`) = **2** *(retenu)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| unités créditées par exemple (`K`) = 4 | 0.998 | 1.000 | 0.933 | 1.000 | 0.921 | **0.970** |
| époques = 1 | 0.229 | 1.000 | 0.752 | 0.895 | 0.921 | **0.759** |
| époques = **5** *(retenu)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| époques = 8 | 0.998 | 1.000 | 0.995 | 1.000 | 0.922 | **0.983** |
| couches ET = 1 | 0.997 | 1.000 | 0.972 | 1.000 | 0.921 | **0.978** |
| couches ET = **2** *(retenu)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| couches ET = 5 | 0.998 | 1.000 | 0.995 | 1.000 | 0.927 | **0.984** |
| largeur (plafond d'unités) = 8 | 0.989 | 1.000 | 0.778 | 0.809 | 0.924 | **0.900** |
| largeur (plafond d'unités) = **32** *(retenu)* | 0.998 | 1.000 | 0.995 | 1.000 | 0.924 | **0.983** |
| largeur (plafond d'unités) = 64 | 0.998 | 1.000 | 0.988 | 1.000 | 0.939 | **0.985** |

---

## Les règles apprises

*Bloc `regles`.* Sortie de la lecture sur le pli d'entraînement, graine 0, premier pli, après élagage. La couverture d'une règle est le nombre d'exemples qu'elle explique, sa précision la part de positifs parmi eux. La fidélité doit valoir 1.000 : la lecture est une identité, pas une approximation.


**MONK-1** — 4 règles · fidélité de la lecture 1.000 (train) et 1.000 (test du pli) · score du pli 1.000

| couverture | précision | B | règle |
|---|---|---|---|
| 85 | 1.00 | 1.00 | `a5_1` |
| 41 | 1.00 | 1.00 | `a1_2 ET a2_2` |
| 39 | 1.00 | 1.00 | `a1_3 ET a2_3` |
| 33 | 1.00 | 1.00 | `a1_1 ET a2_1` |

**MONK-2** — 14 règles · fidélité de la lecture 1.000 (train) et 1.000 (test du pli) · score du pli 0.977

| couverture | précision | B | règle |
|---|---|---|---|
| 16 | 1.00 | 1.00 | `(a3_1 ET a6_1) ET (¬a1_1 OU ¬a3_1) ET (¬a2_1 OU ¬a6_1) ET (¬a3_1 OU ¬a5_1) ET (¬a4_1 OU ¬a6_1)` |
| 10 | 1.00 | 1.00 | `(a3_1 ET a4_1) ET (¬a1_1 OU ¬a4_1) ET (¬a2_1 OU ¬a4_1) ET (¬a3_1 OU ¬a5_1) ET (¬a3_1 OU ¬a6_1)` |
| 10 | 1.00 | 1.00 | `(a2_1 ET a6_1) ET (¬a1_1 OU ¬a2_1) ET (¬a2_1 OU ¬a4_1) ET (¬a2_1 OU ¬a5_1) ET (¬a3_1 OU ¬a6_1)` |
| 9 | 1.00 | 1.00 | `(a1_1 ET a3_1) ET (¬a1_1 OU ¬a2_1) ET (¬a1_1 OU ¬a4_1) ET (¬a3_1 OU ¬a5_1) ET (¬a3_1 OU ¬a6_1)` |
| 9 | 1.00 | 1.00 | `(a4_1 ET a6_1) ET (¬a1_1 OU ¬a4_1) ET (¬a2_1 OU ¬a4_1) ET (¬a3_1 OU ¬a6_1) ET (¬a5_1 OU ¬a6_1)` |
| 9 | 1.00 | 1.00 | `(a1_1 ET a6_1) ET (¬a1_1 OU ¬a2_1) ET (¬a1_1 OU ¬a3_1) ET (¬a1_1 OU ¬a4_1) ET (¬a5_1 OU ¬a6_1)` |
| 8 | 1.00 | 1.00 | `(a3_1 ET a5_1) ET (¬a1_1 OU ¬a3_1) ET (¬a2_1 OU ¬a3_1) ET (¬a3_1 OU ¬a4_1) ET (¬a3_1 OU ¬a6_1)` |
| 8 | 1.00 | 1.00 | `(a5_1 ET a6_1) ET (¬a1_1 OU ¬a5_1) ET (¬a2_1 OU ¬a5_1) ET (¬a3_1 OU ¬a6_1) ET (¬a4_1 OU ¬a6_1)` |
| 7 | 1.00 | 1.00 | `(a2_1 ET a3_1) ET (¬a1_1 OU ¬a2_1) ET (¬a3_1 OU ¬a4_1) ET (¬a3_1 OU ¬a5_1) ET (¬a3_1 OU ¬a6_1)` |
| 6 | 1.00 | 1.00 | `(a1_1 ET a2_1) ET (¬a1_1 OU ¬a3_1) ET (¬a1_1 OU ¬a4_1) ET (¬a2_1 OU ¬a5_1) ET (¬a2_1 OU ¬a6_1)` |
| 6 | 1.00 | 1.00 | `(a1_1 ET a4_1) ET a6_2 ET (¬a1_1 OU ¬a2_1) ET (¬a1_1 OU ¬a5_1) ET (¬a3_1 OU ¬a4_1)` |
| 6 | 1.00 | 1.00 | `(a2_1 ET a4_1) ET (¬a1_1 OU ¬a4_1) ET (¬a2_1 OU ¬a5_1) ET (¬a2_1 OU ¬a6_1) ET (¬a3_1 OU ¬a4_1)` |
| 4 | 1.00 | 1.00 | `(a1_1 ET a5_1) ET (¬a1_1 OU ¬a2_1) ET (¬a1_1 OU ¬a3_1) ET (¬a1_1 OU ¬a4_1) ET (¬a5_1 OU ¬a6_1)` |
| 3 | 1.00 | 1.00 | `(a4_1 ET a5_1) ET (¬a1_1 OU ¬a4_1) ET (¬a2_1 OU ¬a5_1) ET (¬a3_1 OU ¬a4_1) ET (¬a5_1 OU ¬a6_1)` |

**TTT** — 8 règles · fidélité de la lecture 1.000 (train) et 1.000 (test du pli) · score du pli 1.000

| couverture | précision | B | règle |
|---|---|---|---|
| 174 | 1.00 | 1.00 | `¬bottom-left-square_o ET ¬middle-middle-square_o ET ¬top-right-square_o` |
| 165 | 1.00 | 1.00 | `¬bottom-right-square_o ET (¬middle-middle-square_o ET ¬top-left-square_o)` |
| 66 | 1.00 | 1.00 | `middle-left-square_x ET (middle-middle-square_x ET middle-right-square_x)` |
| 64 | 1.00 | 1.00 | `bottom-left-square_x ET bottom-middle-square_x ET bottom-right-square_x` |
| 63 | 1.00 | 1.00 | `top-left-square_x ET top-middle-square_x ET top-right-square_x` |
| 63 | 1.00 | 1.00 | `(bottom-right-square_x ET top-right-square_x) ET middle-right-square_x` |
| 61 | 1.00 | 1.00 | `bottom-left-square_x ET middle-left-square_x ET top-left-square_x` |
| 61 | 1.00 | 1.00 | `bottom-middle-square_x ET (middle-middle-square_x ET top-middle-square_x)` |

---

## Ce que la fuzzification coûte

*Bloc `fuzzification`.* Six encodages des neuf variables de BCW, tous estimés sur le pli d'entraînement seul. « Positifs non isolables » est la part des exemples positifs qu'aucune clause exacte ne sépare de tous les négatifs. La dernière colonne compare chaque encodage à l'encodage par défaut, pli par pli.

Contrôle d'encodage : écart maximal entre `degres(3, p20/p50/p80)` et `fuzzify_train_test` = **0.0e+00** (attendu 0).

| encodage de BCW | acc | acc équilibrée | positifs non isolables | règles × littéraux | plis gagnés vs défaut |
|---|---|---|---|---|---|
| 3 degrés, quantiles extrêmes | 0.949 ±0.004 | 0.939 ±0.007 | 100.0 % | 3 × 1.0 | 19 / 25 · p = <0.001 |
| 3 degrés, `p20/p50/p80` *(défaut du dépôt)* | 0.924 ±0.002 | 0.911 ±0.005 | 90.6 % | 2 × 1.0 | *(référence)* |
| 5 degrés | 0.921 ±0.007 | 0.913 ±0.007 | 55.0 % | 4 × 1.0 | 11 / 25 · p = 0.614 |
| 7 degrés | 0.928 ±0.006 | 0.918 ±0.008 | 24.6 % | 7 × 1.2 | 11 / 25 · p = 0.676 |
| 9 degrés | 0.943 ±0.008 | 0.936 ±0.012 | 7.9 % | 11 × 1.8 | 17 / 25 · p = 0.004 |
| variables brutes (min-max du train) | 0.949 ±0.002 | 0.937 ±0.002 | 100.0 % | 2 × 1.0 | 23 / 25 · p = <0.001 |

---
