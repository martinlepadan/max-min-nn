# Élagage et lecture des règles

> **Note (décembre 2026).** Document de conception rédigé pendant le stage, laissé tel quel. Les chemins qu'il cite datent d'avant la réorganisation du dépôt : `benchmark.py` est devenu `experiences/banc.py`, `banc_cv.py` → `experiences/banc_cv.py`, `piste_profondeur.py` → `experiences/interrupteur.py`. Ses chiffres sont en découpage 50/50 ; ceux du mémoire, en validation croisée, sont dans `resultats/BANC_CV.md`.

`models/v2/credit_delta.py` · `m.prune(X)` · `m.rules(alpha)` · `m.couverture(X, y)` · `m.fidelite_lecture(X)`

Le modèle sort du meet avec des clauses de 12 à 46 littéraux, dont beaucoup renvoient à des unités
de la couche cachée. Ce document décrit comment on passe de là à des règles courtes, exactes et
vérifiées — et pourquoi chaque étape est nécessaire.

---

## 1. Le point de départ, mesuré

Avant tout traitement, graine 0 :

| jeu | unités `B > 0` | clauses distinctes | littéraux/clause | doublons |
|---|---|---|---|---|
| XNOR | 32/32 | 16 | 11.3 | 16 |
| MONK-1 | 8/32 | 7 | 13.6 | 1 |
| MONK-2 | 32/32 | 22 | 42.2 | 10 |
| TTT | 31/32 | 31 | 31.4 | 0 |
| BCW | 32/32 | 22 | 42.6 | 10 |

MONK-1 vaut `(a1=a2) OU (a5=1)` — **deux littéraux par terme**. On en produit 13.6, avec des
doublons et des `¬u7 ET ¬u11 ET u2` illisibles. Il y a deux problèmes distincts : les clauses sont
**trop longues** (élagage) et elles sont **écrites dans le mauvais vocabulaire** (lecture).

---

## 2. L'élagage — `m.prune(X)`

Quatre passes, **un seul critère et il est conservateur** : *la prédiction sur le train ne doit pas
changer*. Aucune décision n'est prise sur des données de test.

1. **unités à `B = 0`** — elles ne peuvent jamais gagner le `max` de la tête ;
2. **vétos inutiles** — l'essentiel du travail : 900 à 2300 littéraux retirés par modèle ;
3. **clauses devenues identiques** — l'élagage fait converger des clauses au départ distinctes ;
4. **unités devenues superflues**.

10 graines :

| jeu | unités | littéraux/clause | test avant | **test après** |
|---|---|---|---|---|
| XNOR | 32 → **4** | 12.5 → **1.0** | 0.993 | 0.993 |
| MONK-1 | 8 → **4** | 14.9 → **1.5** | 1.000 | 1.000 |
| MONK-2 | 32 → **14** | 42.2 → **4.9** | 0.838 | **0.907** |
| TTT | 30 → **8** | 32.9 → **2.0** | 0.935 | **0.993** |
| BCW | 32 → **19** | 45.5 → **3.6** | 0.902 | **0.918** |
| **moyenne** | | | **0.934** | **0.962** |

**L'élagage fait gagner 0.028 en test alors qu'il ne regarde que le train.** Les vétos retirés
étaient du surapprentissage : ils distinguaient des exemples d'entraînement sans porter de
structure. C'est ce gain qui fait passer le modèle devant `V2Simple` (0.962 contre 0.941).

Prix : l'ajustement est **deux fois plus long** (2 → 4 s sur MONK-1, 18 → 35 s sur TTT). Actif par
défaut ; `prune=False` le désactive.

### 2.1 Les deux critères, en clair

Les deux font la même chose : on enlève une exigence d'une règle et on demande *puis-je me le
permettre ?* Toute la différence est dans le sens de cette question.

**`exact` — « je ne veux rien changer du tout ».** Il n'enlève une exigence que si le modèle rend
**exactement les mêmes valeurs** qu'avant, sur chaque exemple d'entraînement. Un véto qui fait
passer la sortie de 0.10 à 0.30 sur un seul exemple est gardé, même si la réponse ne change pas.

**`score train` — « je ne veux pas me tromper plus ».** Il laisse les valeurs bouger ; ce qui compte
est le **nombre de bonnes réponses** sur l'entraînement. Si le retrait remue les chiffres sans faire
une erreur de plus, on le fait.

D'où le mordant très différent : la plupart des vétos font quelque chose, mais d'invisible — ils
déplacent la sortie sans changer aucune réponse. Sur TTT, sur 120 retraits tirés au hasard,
**7 seulement changent une réponse**. `exact` garde tout ce qui bouge un chiffre ; `score` ne refuse
que ces 7.

### 2.2 La passe rapide — ce qui se démontre au lieu de se tester

L'activation ne dépend **que du maximum** :

```
u_i = 1 − max_j min(A_ij , ℓ_j)
```

Chaque véto produit une force `min(A_ij, ℓ_j)` et seule la plus grande compte ; les autres sont
dominées, donc invisibles. Un véto qui reste **partout sous le maximum** est donc retirable **sans
aucun test** — c'est démontrable. Une matrice, un `min`, un `max` :

```python
S = np.minimum(A[i][None, :], V)
liant = (S >= S.max(axis=1, keepdims=True) - eps).any(axis=0)
A[i, (A[i] > 0) & ~liant] = 0            # tous d'un coup
```

Le retrait **groupé** est valide parce que, sur chaque exemple, le maximum reste atteint par un véto
conservé : la propriété se compose.

> ⚠️ **L'erreur à ne pas faire.** Ma première version exigeait que le véto **gagne strictement** pour
> être déclaré liant. Or deux vétos **à égalité** au maximum n'y gagnent ni l'un ni l'autre : je les
> retirais tous les deux et le maximum s'effondrait. MONK-1 tombait à **0.509 avec une seule règle**.
> *Un critère valide pour retirer un élément ne l'est pas pour en retirer un ensemble.*

**Elle ne mord que sur du gradué**, et c'est structurel :

| jeu | vétos retirés gratuitement | gain de temps |
|---|---|---|
| MONK-1 | 637 | **×3.2** |
| BCW | 921 | ×1.4 |
| MONK-2 | **0** | ×1.0 |
| TTT | **0** | ×1.0 |

Sur MONK-2 et TTT les littéraux sont du one-hot et les poids valent 0 ou 1 : `min(A_ij, ℓ_nj)` ne
vaut que 0 ou 1, et tout véto à 1 **atteint** le max sur l'exemple où son littéral vaut 1. Aucun
n'est jamais dominé.

**Et la boucle reste nécessaire.** La passe rapide ne connaît que `u_i` ; or un véto peut changer
`u_i` sans changer la **sortie du réseau**, parce que le `max` de la tête ou la couche suivante le
masque. Ces vétos-là sont retirables et seule une passe avant complète le révèle. La passe rapide
fait le travail évident gratuitement ; la boucle fait le travail non local, et celui-là est
irréductible.

*(Effet de bord mesuré : sur BCW, partir d'une matrice déjà allégée mène le glouton — qui dépend de
l'ordre — vers un autre optimum. Les deux préservent le train, ils diffèrent ailleurs.)*

### 2.3 Pourquoi un élagage « gratuit sur le train » fait gagner en test

`exact` ne préserve le modèle **que sur les points d'entraînement**. Ailleurs, la fonction change —
et c'est exactement là que le gain se produit :

> Une règle avec moins d'exigences **s'applique à plus de cas**. Sur les données vues, rien ne bouge
> par construction. Sur les données nouvelles, la règle plus générale attrape ce que la règle trop
> pointue ratait.

Les vétos retirés ne servaient qu'à distinguer des exemples d'entraînement les uns des autres.
C'est la définition du surapprentissage.

### 2.4 Les variantes, mesurées (5 graines)

| variante | XNOR | MONK-1 | MONK-2 | TTT | BCW | **moy** | **règles** |
|---|---|---|---|---|---|---|---|
| **`score train`** *(défaut)* | **.998** | 1.000 | .912 | .996 | **.936** | **.968** | **4** |
| `exact`, sans passe rapide | .995 | 1.000 | .912 | .996 | .915 | .964 | 8 |
| `exact` + passe rapide | .995 | 1.000 | .912 | .996 | .906 | .962 | 8 |
| `exact` + support ≥ 3 | .997 | 1.000 | .898 | .973 | .909 | .956 | 9 |
| `exact` + support ≥ 10 | .997 | 1.000 | **.750** | .973 | .889 | .922 | 4 |

**`score train` est meilleur partout et donne moitié moins de règles.** C'est le défaut.

> ⚠️ Deux corrections successives sur cette ligne. (1) J'ai d'abord conclu qu'elle « n'apportait
> rien », à partir du seul MONK-2. (2) Puis son critère s'est révélé **faux en régression** : il
> seuillait à 0.5 même sur une cible continue, donc il mesurait le mauvais objectif sur XNOR. Corrigé
> — R² en régression, exactitude en classification — XNOR passe de .996 à **.998** et la variante
> devient la meilleure. La conclusion initiale était doublement fausse.

**La passe rapide coûte .002**, entièrement sur BCW (.906 contre .915) : en allégeant la matrice avant
le glouton, elle le mène vers un autre optimum local, un peu moins bon. Elle reste disponible
(`rapide=True`) quand le temps prime — ×3.2 sur MONK-1 — mais elle n'est pas le défaut.

**Les seuils de support ne servent pas** : à 3 c'est neutre, à 10 cela détruit MONK-2 (.898 → .750).
Ses règles peu couvrantes ne sont pas du bruit — ce sont les termes rares de « exactement deux ».

> ⚠️ **La monotonie n'existe pas.** J'ai voulu expliquer ces critères en disant que retirer un véto
> ne peut que faire *monter* la sortie. C'est vrai **dans une couche**, et faux dès qu'il y a de la
> profondeur : le vocabulaire de la couche 2 contient `1−U`, donc une unité qui vète sur `u_m` voit
> son activation **baisser** quand `u_m` monte. Mesuré : sur 120 retraits, la sortie baisse au moins
> une fois sur TTT et sur BCW.

---

## 3. La lecture — pourquoi l'élagage ne suffit pas

Après élagage, MONK-1 donne quatre règles… illisibles :

```
u7   ·   x11   ·   u22   ·   u31
```

`u7`, `u22`, `u31` renvoient à des unités de la couche 1, qui sont elles-mêmes des clauses. Il faut
**aplatir** sur les littéraux d'entrée. Deux cas, et ils ne sont pas symétriques :

| dans la clause | ce que ça impose | traitement |
|---|---|---|
| véto sur `¬u_m` | l'unité `m` doit **s'allumer** | une unité est une conjonction ⇒ **ET de ET, on substitue** |
| véto sur `u_m` | elle doit rester **éteinte** | par De Morgan c'est une **disjonction**, elle ne s'aplatit pas |

D'où des règles en forme d'arbre ET/OU sur les littéraux d'entrée. MONK-1 devient :

```
x0 ET x3   ·   x1 ET x4   ·   x2 ET x5   ·   x11
   a1=a2=1       a1=a2=2       a1=a2=3      a5=1
```

**Exactement les quatre termes de la formule vraie**, à toutes les graines (écart-type 0.000).

---

## 4. L'α-coupe — la lecture correcte, et le piège

Dans l'algèbre de Gödel, la lecture naturelle est par **α-coupes** : au niveau `α`, le modèle est
une formule **crisp**, exactement. Deux prédicats, mutuellement récursifs, et **duaux** :

```
u_m ≥ α      ⟺   ∀j tel que A_mj > 1−α :  v_j ≤ 1−α        une CONJONCTION
u_m ≤ 1−α    ⟺   ∃j tel que A_mj ≥ α   et  v_j ≥ α          une DISJONCTION
```

où `v_j` est un littéral d'entrée, un `u_p` (⇒ récursion sur le second prédicat) ou un `1−u_p`
(⇒ récursion sur le premier).

> ⚠️ **Le piège.** Les deux seuils sont différents — `> 1−α` contre `≥ α`, `≤ 1−α` contre `≥ α` — et
> ils **ne coïncident qu'à α = 1/2**. Une première version utilisait le même seuil des deux côtés.
> Elle donnait une fidélité de 1.000 à α = 0.5… et de 0.362 ailleurs. Le bug était invisible au
> niveau où l'on regarde par défaut.

La famille est emboîtée : plus `α` monte, plus les conditions sont strictes. Sur BCW, un conjonct
`(x20 ET x26)` n'apparaît qu'à partir de `α = 0.7` — il ne compte qu'au-dessus de ce niveau de
certitude. C'est ce que les « plafonds » d'une lecture à seuil unique cachaient.

---

## 5. Le contrôle de fidélité — `m.fidelite_lecture(X)`

**Une explication qu'on ne vérifie pas est une paraphrase.** On réévalue les règles telles qu'on les
lit, en logique crisp, et on compare aux décisions du modèle.

| jeu | α=0.3 | α=0.5 | α=0.7 | α=0.9 |
|---|---|---|---|---|
| XNOR · MONK-1 · MONK-2 · TTT · BCW | **1.000** | **1.000** | **1.000** | **1.000** |

C'est une **identité**, pas une approximation : la lecture *est* le modèle. Et ce contrôle a payé
immédiatement — c'est lui qui a révélé le piège du §4, sans lequel on aurait publié des règles
fausses sur deux tiers des exemples de BCW (fidélité 0.334) en croyant expliquer le modèle.

---

## 6. Couverture et précision — `m.couverture(X, y)`

Une règle lisible n'est pas encore une règle fiable. Pour chacune : combien d'exemples elle couvre,
et quelle part sont positifs. MONK-1 :

| couverture | précision | règle |
|---|---|---|
| 49 | 1.00 | `x11` |
| 26 | 1.00 | `x1 ET x4` |
| 25 | 1.00 | `x0 ET x3` |
| 24 | 1.00 | `x2 ET x5` |

Tri par couverture, pas par `B` — qui vaut 1.00 pour presque toutes les règles et ne discrimine
donc rien.

---

## 7. Ce que ça donne, jeu par jeu

**MONK-1** — `(a1=a2) OU (a5=1)`. Le modèle sort **exactement les quatre termes**, précision 1.00.

**MONK-2** — « exactement deux attributs à 1 ». Les règles l'écrivent comme un logicien le ferait —
*cette paire est allumée, et aucun troisième ne s'y joint* :

```
(a3_1 ET a6_1) ET (¬a1_1 OU ¬a6_1) ET (¬a2_1 OU ¬a3_1) ET (¬a3_1 OU ¬a5_1) ET (¬a4_1 OU ¬a6_1)
        couverture 19 · précision 1.00
```

**TTT** — les **huit** lignes gagnantes du morpion :

```
top-left_x    ET top-middle_x    ET top-right_x         ligne haute
middle-left_x ET middle-middle_x ET middle-right_x      ligne milieu
bottom-middle_x ET bottom-right_x SAUF SI …             ligne basse
bottom-left_x ET middle-left_x   ET top-left_x          colonne gauche
bottom-middle_x ET middle-middle_x ET top-middle_x      colonne milieu
bottom-right_x ET middle-right_x ET top-right_x         colonne droite
¬bottom-right_o ET ¬middle-middle_o ET ¬top-left_o      diagonale
¬bottom-left_o  ET ¬middle-middle_o ET ¬top-right_o     anti-diagonale
```

Les **diagonales sortent en négatif** — « aucun `o` sur la ligne » plutôt que « trois `x` ». C'est
une caractérisation plus large, correcte sur ce jeu parce qu'une case vaut `x`, `o` ou vide. Le
modèle a trouvé la formulation la moins chère, pas la plus canonique.

---

## 8. Limites connues

- L'élagage **double le temps d'ajustement**, et il est `O(nombre de vétos durs)` passes avant.
- Les règles s'affichent avec les indices `x0, x11…` si aucun nom de variable n'est fourni ;
  `benchmark.py` passe les vrais noms quand le modèle voit les mêmes colonnes que le jeu d'origine
  — ce n'est pas le cas de BCW, dont les 9 variables sont fuzzifiées en 27.
- Le critère d'élagage « score train » et le seuil de support n'apportent rien de mesuré ; le
  critère exact reste le défaut.
- La fidélité est vérifiée sur les cinq jeux du banc et quatre niveaux d'α, pas au-delà.
