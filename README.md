# max-min-nn — apprendre des règles de logique floue sans gradient

Code de mon stage de deuxième année d'école d'ingénieur, et du mémoire qui en est issu,
*« Modélisation de formules logiques floues à l'aide de réseaux de neurones »*.

L'objectif : apprendre des **règles interprétables** — chaque neurone se lit comme une règle
*si-alors* — dans l'algèbre **max-min** de Gödel sur `[0,1]`, où `ET = min`, `OU = max`,
`NON x = 1 − x`. Ces opérations ne sont pas différentiables : tout l'apprentissage se fait par
**résolution de systèmes d'équations max-min**, sans descente de gradient.

Le point de départ est le réseau max-min de la littérature (Sanchez 1976 ; Baaj, Bloch, Rico,
Strauss — FuzzIEEE 2025 pour V1, IPMU pour V2), et son neurone à **interrupteur** :

```
z_i = equ( max_j min(a_ij, z_j) ,  b_i )        equ(u,v) = max(min(u,v), min(1−u,1−v))
```

Tels qu'ils sont publiés, V1 et V2 n'apprennent pas sur nos cinq jeux. Le stage a consisté à
comprendre pourquoi, puis à proposer **V2-Δ** : le même neurone, la même passe avant, mais un
entraînement entièrement dérivé du théorème de Sanchez.

## Le modèle : V2-Δ

`models/v2/credit_delta.py` — architecture `[2n, 32, 32, 1]`, interrupteurs fixés par position
`b = (0, 0, 1)` : deux couches ET, une tête OU.

- **Les littéraux `[x, 1−x]`** sont fournis à l'entrée et réinjectés à chaque étage.
- **Chaque couche apprend contre la cible `y`.** Chaque exemple positif est confié aux `K = 2`
  neurones pour lesquels il coûte le moins ; chaque neurone résout alors son système par la plus
  grande solution de Sanchez (le `min` des solutions par équation), puis, si elle déborde sur
  d'autres exemples, la relâche par Chebyshev ou retire les exemples qui bloquent.
- **La tête** est résolue par approximation de Chebyshev.
- **L'élagage** (quatre passes) ramène les 32 neurones à 2–15 selon le jeu.
- **La lecture** des règles est exacte : relire les règles redonne les décisions du modèle
  (fidélité 1,000).

Aucun réglage par jeu : les quatre hyperparamètres sont déclarés une fois pour toutes.

## Résultats

Validation croisée à 5 plis répétée sur 5 graines, médiane (`results/CV_BENCHMARK.md`, tableau 4 du
mémoire). R² sur XNOR, taux de bonne classification ailleurs.

| jeu | V2-Δ | V1 | V2 | CART |
|---|---|---|---|---|
| XNOR flou | **0,998** | −1,093 | −0,492 | 0,982 |
| MONK-1 | **1,000** | 0,500 | 0,500 | 0,924 |
| MONK-2 | **0,995** | 0,329 | 0,329 | 0,910 |
| TicTacToe | **1,000** | 0,653 | 0,347 | 0,934 |
| BCW | 0,924 | 0,350 | 0,350 | **0,944** |
| moyenne | **0,983** | 0,148 | 0,207 | 0,939 |

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Python 3.12. Les jeux UCI sont déjà en cache dans `data/uci_cache/` : rien n'est téléchargé.
Tout se lance **depuis la racine du dépôt**, avec `python -m`.

## Organisation

```
common/            l'algèbre et les réseaux des articles
  fuzzy.py           impl, equ, produit max-min, Sanchez, Chebyshev
  data.py            chargement des jeux, fuzzification sans fuite
  network_v1.py      V1 (FuzzIEEE 2025)
  network_v2.py      V2 (IPMU), avec inversion_equ.py
models/
  v2/credit_delta.py V2-Δ, le modèle proposé : entraînement, élagage, lecture des règles
  cart/model.py      CART (scikit-learn), la ligne de base
experiments/       tout ce qui produit un chiffre ou une figure
  datasets.py            les cinq jeux et la fonction de score
  compared_models.py         les quatre modèles comparés, sous une signature commune
  cv_benchmark.py         le banc en validation croisée : 14 blocs, magasin reprenable
  protocol.py         … son protocole (découpage, parallélisme, magasin)
  variants.py         … ses entraînements de comparaison (ablations)
  free_switch.py      … le même réseau avec un interrupteur libre
  compare_stores.py  … la comparaison de deux magasins (non-régression)
  split_benchmark.py            le banc en découpage 50/50
  appendix_tables.py  les tableaux 6 à 8 du mémoire (50/50)
  diagnostic_v2.py   pourquoi V2 échoue : deux démonstrations rejouables
  fig_repair.py  la figure 2 du mémoire
  appendix_figures.py  cinq figures d'illustration
results/         cv_benchmark.json (toutes les mesures) et CV_BENCHMARK.md (les tableaux)
figures/           les figures en PDF (`fig_repair_monk2.pdf` est la figure 2 du mémoire)
tests/             contrôles rapides
md/                trois documents de conception rédigés pendant le stage
```

## Reproduire le mémoire

Les durées sont des ordres de grandeur sur une machine à 16 cœurs ; elles ont été relevées sur
une machine occupée par d'autres calculs et peuvent être plus courtes sur une machine libre.

| dans le mémoire | commande | durée |
|---|---|---|
| tableaux 3 et 4 — le banc | `python -m experiments.cv_benchmark --blocks banc` | 30 min à 1 h |
| tableau 5 — l'élagage | `python -m experiments.cv_benchmark --blocks elagage` | du même ordre |
| *(hors mémoire)* comparaison appariée à CART, test de Wilcoxon | `python -m experiments.cv_benchmark --blocks apparie` | 30 min à 1 h |
| *(hors mémoire)* les quatorze blocs, ablations comprises | `python -m experiments.cv_benchmark --quick` | ~13 h |
| tableau 6 — régimes de l'interrupteur | `python -m experiments.appendix_tables --tables regimes` | ~10 min |
| tableau 7 — cible des couches cachées | `python -m experiments.appendix_tables --tables cibles` | ~20 min |
| tableau 8 — balayage des réglages | `python -m experiments.appendix_tables --tables reglages` | plusieurs heures |
| figure 2 — régimes de résolution | `python -m experiments.fig_repair --datasets monk2` | ~20 min |
| §6.4 — l'agrégation par moyenne ne résout rien | `python -m experiments.diagnostic_v2 --sections B` | 10 s |

Un seul ajustement de V2-Δ sur TicTacToe ou BCW prend de deux à quatre minutes : ce sont ces
deux jeux qui font l'essentiel des durées.

`cv_benchmark` écrit chaque cellule dans `results/cv_benchmark.json` dès qu'elle est calculée et saute
celles qui y sont déjà : relancer la même commande reprend où elle s'était arrêtée. Pour
**recalculer** au lieu de relire, donner un autre magasin, puis le comparer à celui du dépôt :

```bash
python -m experiments.cv_benchmark --blocks banc --store /tmp/verif.json --out /tmp/verif.md
python -m experiments.compare_stores results/cv_benchmark.json /tmp/verif.json
```

Les résultats sont déterministes : même graine, mêmes chiffres, quel que soit `--jobs`. La
comparaison doit donc annoncer zéro cellule différente (les durées sont ignorées).

```bash
python -m experiments.cv_benchmark --blocks banc --cells "banc|monk1|*"     # quelques cellules
python -m experiments.split_benchmark --seeds 3 --models v2d cart                   # le banc 50/50
```

### Ce qui ne se reproduit pas tel quel

- **Tableaux 7 et 8 : avec élagage.** Leurs légendes disent « sans élagage », mais leurs
  chiffres (0,969 pour la configuration retenue) sont ceux du modèle **élagué** ; sans élagage
  la même configuration donne 0,931, qui est la première ligne du tableau 6.
  `appendix_tables.py` reproduit ce qui a été mesuré : le tableau 6 sans élagage, les tableaux
  7 et 8 avec.
- **Tableaux 6 et 7 : des lignes qui diffèrent au recalcul.** Les entraînements de comparaison
  ont été reconstruits après coup (`experiments/variants.py`), les scripts d'origine n'étant
  plus dans le dépôt. Moyenne sur les cinq jeux, recalcul contre mémoire
  (`results/APPENDIX_TABLES.md`) :

  | tableau | ligne | recalcul | mémoire |
  |---|---|---|---|
  | 6 | fixé par position ; appris {0, 1} ; appris six niveaux ; `b = 1/2` partout | identiques | 0,931 ; 0,927 ; 0,924 ; 0,444 |
  | 6 | aléatoire binaire, gelé | 0,900 | 0,902 |
  | 6 | aléatoire uniforme, gelé | 0,749 | 0,717 |
  | 7 | `y` à chaque couche | 0,969 | 0,969 |
  | 7 | demandes de la couche suivante | 0,969 | 0,958 |
  | 7 | erreur de la couche précédente | 0,953 | 0,956 |
  | 8 | les treize valeurs du balayage (`K`, époques, couches ET) | identiques | 0,874 à 0,972 |

  Le classement du tableau 6 est le même. Dans le tableau 7, la cible « demandes de la couche
  suivante » fait jeu égal avec `y` au recalcul, alors que le mémoire lui donne un point de moins.
- **§6.2 et §6.3** (497 équations sur 500 non satisfaites ; expérience du réseau générateur) :
  les scripts de ces deux mesures ne sont plus dans le dépôt. Le bloc `coherence` de `cv_benchmark`
  mesure la même incohérence du système de tête, en validation croisée.
- **§6.4.** `diagnostic_v2.py` rejoue l'expérience aux tailles 5×3, 20×6, 50×12 et 100×20, pas à
  la taille 50×34 citée dans le texte. La conclusion est la même à toutes les tailles.
- **`figures/fig1_loss_plateaus.pdf`, `figures/fig2_bcw_distributions.pdf`, `figures/captions.md`
  et `data/descriptives/`** : conservés tels quels, sans script pour les refaire. Ils viennent de
  `descriptives.py`, retiré (voir plus bas), et décrivent un état antérieur du projet : ils ne
  figurent pas dans le mémoire. La figure 1 repose sur `V2Simple`, lui aussi retiré ;
  `tableau1_jeux.csv` appelle « V1 » un jeu simulé à douze variables qui a précédé XNOR flou, et
  `synth_correlations.csv` porte sur un jeu qui n'est plus au banc. Les tables de BCW et de
  MONK-2 restent justes : les données n'ont pas changé.

## Tests

```bash
python -m tests.test_quick
```

Une dizaine de secondes : les identités de l'algèbre, Sanchez et Chebyshev sur des systèmes
cohérents par construction, V2-Δ à 1,000 sur MONK-1 avec une lecture fidèle, et une cellule du
banc recalculée puis comparée au magasin versionné.

## Ce qui a été retiré

Ce dépôt ne publie que l'état final du code. L'historique de travail du stage, qui contenait
aussi des notes de rédaction et des documents de tiers, n'est pas publié ; il est conservé hors
ligne. Les éléments suivants ont existé et ne sont donc pas dans ce dépôt :

- `fproj`, `GodelNet`, `PeirceDenseNet`, `ResolutionDNF`, l'étude du neurone seul ;
- les scripts de piste (`piste_*.py`), `descriptives.py` ;
- Sugeno, `V2Simple`, `DirectSolveNet`, `necessite_v2.py`, `preuves_v2.py`, l'ancienne
  disposition à plat (`benchmark.py`, `cv_benchmark.py` d'un seul tenant) ;
- la première version de la figure 2 (`figures/fig_repair.pdf`), remplacée par
  `fig_repair_monk2.pdf`.

## Licence

MIT — voir `LICENSE`.
