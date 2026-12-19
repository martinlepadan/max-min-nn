# Le réseau final

> **Note (décembre 2026).** Document de conception rédigé pendant le stage, laissé tel quel. Les chemins qu'il cite datent d'avant la réorganisation du dépôt : `benchmark.py` est devenu `experiences/banc.py`, `banc_cv.py` → `experiences/banc_cv.py`, `piste_profondeur.py` → `experiences/interrupteur.py`. Ses chiffres sont en découpage 50/50 ; ceux du mémoire, en validation croisée, sont dans `resultats/BANC_CV.md`.

`models/v2/credit_delta.py` · `V2Delta.fit(X, y)`

> **Architecture `[2n, 32, 32, 1]`, `b = (0, 0, 1)` fixé par position, littéraux `[x, 1−x]` en
> entrée, entraînement par crédit sur `Δ`.**

Document unique de fin de stage. Il décrit le réseau obtenu, ce qu'il garde de l'article IPMU, ce
qu'il en remplace, et pourquoi chaque choix est celui-là — chaque fois avec la mesure qui le décide.

---

## 1. Le neurone

Celui de l'article, à tous les étages, sans exception :

```
z = equ( max_j min(A_j , v_j) , b )        equ(u, v) = max( min(u,v) , min(1−u, 1−v) )
```

`b` est fixé par **position** : `0` aux couches ET, `1` à la tête OU. Or

```
equ(s, 0) = 1 − s        equ(s, 1) = s        (vérifié : écart 0.0 sur 100 000 tirages)
```

de sorte que le réseau se lit :

```
u_i = 1 − max_j min(A_ij , v_j)        couche ET  (une conjonction floue)
ŷ   =     max_i min(B_i  , u_i)        tête OU    (une DNF floue)
```

`A_ij` est une **force de veto** sur le littéral `j` : un poids fort sur `1−x₁` éteint l'unité quand
`x₁` est bas, donc l'unité **exige `x₁`**. Une unité est une conjonction ; la tête en fait le OU.

Les poids de tête `B` ne sont pas un objet ajouté : c'est `A_L`, la dernière couche de l'article,
avec son `b_L = 1`.

---

## 2. La passe avant est celle de l'article, au bit près

20 tirages aléatoires, `V2Net` (`common/network_v2.py`) contre `V2Delta.predict_proba` :

```
écart max = 0.0e+00
```

Le vocabulaire de chaque couche au-delà de la première est `[littéraux, U, 1−U]` : les littéraux
sont **réinjectés** à chaque étage (§6 montre que c'est décisif).

---

## 3. L'entraînement : inverser la tête une seule fois

L'article propage une cible en arrière, couche par couche, par inversion de Sanchez de `equ`. Nous
ne propageons rien. On inverse la tête **une fois**, et chaque unité en reçoit un système
d'équations qu'elle résout en forme close.

`max_i min(B_i, u_i) = y_n` se scinde en deux moitiés qui n'ont pas la même nature :

| | qui est concerné | nature |
|---|---|---|
| `≤ y_n` | **toutes** les unités | **plafond** — universel, aucun crédit nécessaire |
| `≥ y_n` | **une** unité | **plancher** — il faut désigner un responsable |

C'est la seule décision de tout l'algorithme. En repassant en poids (`u ≥ y ⟺ mmp(A,ℓ) ≤ 1−y`),
chaque unité hérite d'un **système à deux côtés** :

```
mmp(A_i , ℓ_n) ≤ 1 − y_n      n ∈ sa grappe        plancher
mmp(A_i , ℓ_n) ≥ 1 − y_n      pour TOUT n          plafond
```

Les planchers poussent les poids vers le bas, les plafonds vers le haut.

### 3.1 Le meet résout le premier bloc

```
upper = min_{n ∈ grappe}  impl(ℓ_n , 1 − y_n)
```

C'est Sanchez : le plus grand `A` respectant tous les planchers ; tout candidat valide est `≤ upper`.

### 3.2 Le test de fidélité EST le test de cohérence

Le plafond en `n` exige un `j` avec `min(A_j, ℓ_nj) ≥ 1−y_n`, donc `upper_j ≥ 1−y_n` ; et
réciproquement `A = upper` convient. D'où

> **système cohérent ⟺ ∀n : `u_upper(n) ≤ y_n`**

Le test qu'on faisait à l'instinct est le test de cohérence du système. Quand il échoue, **aucun**
jeu de poids ne convient — et la cause est **nominative** : aucun littéral autorisé n'atteint
`1−y_n` sur `n`, parce que des membres précis de la grappe l'ont écrasé (`upper` est un meet).

**Le défaut de V2 en une image.** Le meet prend une intersection. Deux exemples sans exigence
commune donnent la **clause vide** et l'unité s'allume partout. Sur XOR, grappe `{(1,0), (0,1)}` :

```
upper = (0,0,0,0)      u = (1,1,1,1)      ← s'allume aussi sur les deux négatifs
```

### 3.3 Relâcher ou réparer — le choix est calculé

- **Réparer** : retirer les bloqueurs identifiés en 3.2. Ciblé, pas un balayage.
- **Relâcher** : ne demander que `y_n − Δ` ; l'unité se plafonne alors à `1 − Δ`.

Relâcher n'est admissible que si ce plafond reste au-dessus de ce que l'unité doit expliquer :

```
1 − Δ ≥ min y        ⟺        Δ ≤ 1 − min y
```

| | `min y` | borne sur `Δ` | conséquence |
|---|---|---|---|
| cible **binaire** | 1 | **0** | relâcher interdit ⇒ **réparer** |
| cible **graduée** | ≈ 0.7 | 0.3 | marge ⇒ **relâcher** |

Mesuré : XNOR **100 %** relâché / 0 % réparé · MONK-1 et TTT **0 %** / ~20 % · BCW, réel, mélange
les deux. **Sans aucun réglage** : le régime sort du niveau des cibles.

### 3.4 Le crédit — par Δ

L'exemple va à l'unité **dont il augmente le moins le relâchement nécessaire** :

```
cand = min( A_i , impl(ℓ_n , 1−y_n) )        la clause que i aurait en absorbant n
coût = max_m ( u_cand(m) − y_m )⁺            son pire débordement, sur TOUS les exemples
```

**Ce débordement est Δ.** Posons `E(Δ)` = débordement de la clause relâchée de `Δ`. `u(Δ)` décroît,
donc `E` décroît ; l'identité croît ; elles se croisent en un point unique, qui est exactement
`Δ* = min{Δ : E(Δ) ≤ Δ}`, le Δ de Chebyshev. Il en découle `E(0) ≥ Δ*` et `E(0) = 0 ⟺ Δ* = 0`.

Contrôle, 300 grappes tirées par jeu :

| | Spearman `E(0)` vs `Δ*` | `E(0) ≥ Δ*` | `E(0)=0 ⟺ Δ*=0` |
|---|---|---|---|
| MONK-1 · MONK-2 · TTT | **1.000** | OUI | OUI |
| XNOR | 0.548 | OUI | OUI |
| BCW | 0.609 | OUI | OUI |

L'ordre est **exact sur cible binaire**, partiel sur gradué ; le majorant et l'annulation tiennent
partout.

**Et le critère s'auto-limite** : une unité qui a beaucoup absorbé a une clause petite, donc
s'allume beaucoup, donc déborde davantage — son coût monte. Le mécanisme anti-concentration n'a pas
été ajouté, il découle de la mesure. Un crédit par *rétrécissement de clause* — une mesure
syntaxique — n'a pas cette propriété et laissait 27 unités sur 32 vides sur BCW.

### 3.5 La boucle complète

```
pour chaque couche ET :
    5 époques :
        ① matrice de coûts (P positifs × W unités)
        ② chaque positif → ses K = 2 unités les moins coûteuses
        ③ chaque unité   → relâcher-ou-réparer
    vocabulaire de l'étage suivant = [littéraux, U, 1−U]
tête : B = chebyshev(U, y)                     forme close
```

Aucune propagation de cible : **chaque couche est couverte contre la même `y`**. C'est ce qui évite
le mur d'homogénéisation de la résolution profonde.

Un seul objet, `Δ`, gouverne la tête, la réparation **et** le crédit.

### 3.6 Le principe, en une phrase

Les « quatre étapes » sont **un seul principe appliqué à deux endroits** :

> **Tout système max-min se résout par Chebyshev. Un `max` force un choix — on prend celui qui
> minimise `Δ`.**
>
> · le `max` de la tête → *quelle unité répond de quel positif* = **le crédit**
> · le `max` dans l'unité → *quels exemples garder* = **la réparation**

C'est le seul entraînement décrit ici. Les variantes essayées autour de lui — faire entrer `y` au
seul sommet, faire apprendre l'**erreur** à la couche cachée, amputer la règle de réparation d'une
branche, remplacer le crédit par du hasard ou de la géométrie — sont mesurées dans
**`md/V2_CREDIT.md`**, avec les deux résultats qui comptent : le glouton n'est *pas* nécessaire mais
reste meilleur de .011, et **le crédit fait à lui seul tout l'écart** (0.457 au hasard contre 0.931).
Les façons d'entraîner abandonnées plus tôt sont dans `md/PISTES_PASSE_ARRIERE.md`.

---

## 4. Le switch `b` : sept régimes, tout le reste identique

Architecture `[2n, 32, 32, 1]`, 5 graines. Contrôle préalable : le réseau **réécrit sans `equ`**
(couche ET = `1 − mmp`, tête OU = `mmp`) rend des prédictions identiques à `b` fixé par position —
**écart `0.0e+00` sur les 5 jeux**. « Sans switch » et « `b` par position » sont le même objet, la
comparaison est donc légitime.

| régime de `b` | XNOR | MONK-1 | MONK-2 | TTT | BCW | **moy** | pire | `b` méd |
|---|---|---|---|---|---|---|---|---|
| **position** (0 aux ET, 1 à la tête) = **sans switch** | 0.995 | 1.000 | 0.824 | 0.933 | 0.901 | **0.931** | 0.824 | 0.00 |
| appris, grille binaire `{0,1}`, objectif Δ | 0.995 | 1.000 | 0.815 | **0.958** | 0.868 | 0.927 | 0.815 | **0.00** |
| appris, grille `[0, .2, .4, .6, .8, 1]`, objectif Δ | 0.995 | 1.000 | 0.815 | **0.958** | 0.854 | 0.924 | 0.815 | **0.00** |
| règle de l'article (`_step1_weights`) | 0.995 | 1.000 | 0.773 | 0.925 | 0.819 | 0.902 | 0.773 | 1.00 |
| aléatoire binaire `{0,1}`, gelé | 0.995 | 1.000 | 0.773 | 0.925 | 0.819 | 0.902 | 0.773 | 1.00 |
| aléatoire `U[0,1]`, gelé | 0.133 | 0.991 | 0.699 | 0.877 | 0.886 | 0.717 | 0.133 | 0.54 |
| `b = 1/2` partout (zone morte de `equ`) | −0.001 | 0.514 | 0.685 | 0.355 | 0.667 | 0.444 | −0.001 | 0.50 |

Quatre lectures, dans l'ordre d'importance :

**① Aucun régime ne bat `b` fixé.** Le meilleur concurrent est à −0.004. Le switch n'apporte rien.

**② Laissé libre, `b` choisit 0 — et c'est robuste à l'initialisation.** En apprenant `b` aux
couches ET **et** à la tête, depuis cinq départs différents (0, ½, 1, `U[0,1]`, `{0,1}`), **toutes
les unités écrites retiennent `b = 0`** et la tête `b = 1`. L'alternance ET → OU est donc
**découverte, pas imposée** : `(0, 0, 1)` est un point fixe de l'apprentissage.

Le coût se décompose (5 graines) : avec `b` de tête choisi sur une **validation** (20 % du train),
il retrouve `1.0` sur les 5 jeux et la moyenne est 0.908 ; mais entraîner sur les mêmes 80 % avec
`b` **fixé** donne déjà 0.915. Donc **−0.016 = la retenue de validation, −0.007 = apprendre `b`.**

> ⚠️ Sélectionner le `b` de la tête sur le **train** ne marche pas, et il a fallu le diagnostiquer :
> le critère par **erreur moyenne** choisit `b = 0.8` sur BCW (0.4235 contre 0.4274 pour `b = 1`),
> alors que l'exactitude diffère de 0.25 — parce que `equ(·, 0.8)` a pour image `[0.2, 0.8]` et
> **comprime** la sortie, ce qui paie en L1 dès que le taux d'erreur dépasse ~20 %. Le critère par
> **pire cas** ne sauve pas non plus : sur un jeu bruité il sature et choisit `b = 0`. Seule une
> validation tranche.

**③ La règle de l'article est un no-op ici.** Elle donne **exactement** les mêmes chiffres que
« aléatoire binaire gelé », jeu par jeu. L'explication est mesurée : la règle ne tranche que si une
seule des deux familles `T(2)`/`T(4)` est possible, sinon elle **garde le `b` courant**. Or avec les
littéraux `xmax = max_j ℓ_j ≥ 1/2` toujours, donc les deux familles sont possibles —

| | XNOR | MONK-1 | MONK-2 | TTT | BCW |
|---|---|---|---|---|---|
| fraction des exemples où les deux familles sont possibles | 97.4 % | **100 %** | **100 %** | **100 %** | **100 %** |

— et la règle ne modifie jamais `b`. **Les littéraux désactivent la règle d'apprentissage de `b` de
l'article.**

> ⚠️ Une première implémentation tranchait « les deux possibles » systématiquement à `b = 1` et
> donnait 0.441, c'est-à-dire le prédicteur constant. C'était un artefact de mon code, pas la règle
> de l'article. Corrigé, elle vaut 0.902.

**④ Ce qui coûte, c'est le `b` continu, pas le `b` binaire.** Binaire aléatoire : 0.902.
Continu aléatoire : **0.717**, et l'essentiel de la chute est sur XNOR (0.995 → 0.133). À
`b = 1/2`, `equ(s, ½) ≡ ½` : le réseau est constant, comme prévu.

**Conclusion.** Avec `b ∈ {0,1}`, le switch **est** la négation ; et la négation, c'est ce que les
littéraux fournissent déjà. Le switch est donc **redondant, pas faux** : la thèse de l'article
(« *a switch that allows the neuron to take the value or the opposite, to modelize non-monotone
function* ») est correcte en principe, mais les littéraux occupent le rôle avant lui.

### Pourquoi on le garde quand même

Le cahier des charges, §E2 : *« UN SEUL type de neurone. Une seule formule pour toutes les unités de
toutes les couches. Un signe ou une constante **fixée par position** ne compte pas comme un second
type de neurone. »*

Avec `b`, on a une formule et une constante par position → conforme. Sans `b`, on a **deux**
formules (`1 − mmp` aux couches ET, `mmp` à la tête) → **deux types de neurone**, E2 violé. Et on
perd la phrase qui fonde tout le travail : *la passe avant est celle de l'article, écart `0.0e+00`.*

**Le switch ne fait pas de travail calculatoire, il fait du travail de conformité.** À fonction
strictement égale, on garde la formulation de l'article.

---

## 5. Les littéraux : indispensables

Sans eux, un réseau max-min est **monotone**, et `b` ne compense pas.

| configuration | XNOR | MONK-1 | MONK-2 | TTT | BCW | **moy** |
|---|---|---|---|---|---|---|
| **avec** littéraux, `[32,32]`, `b` position | 0.995 | 1.000 | 0.824 | 0.933 | 0.901 | **0.931** |
| sans littéraux, `[32]`, `b` appris | 0.249 | 1.000 | 0.778 | 0.896 | 0.667 | 0.718 |
| sans littéraux, `[32,16,8]`, `b` position | −0.035 | 1.000 | 0.838 | 0.877 | 0.392 | 0.614 |
| sans littéraux, `[32,16]`, `b` appris | −0.090 | 0.514 | 0.685 | 0.355 | 0.667 | 0.426 |
| sans littéraux, `[32,16,8]`, `b` appris | −0.001 | 0.514 | 0.685 | 0.355 | 0.667 | 0.444 |
| sans littéraux, `[16,32,16]`, `b` appris | 0.000 | 0.514 | 0.685 | 0.355 | 0.667 | 0.444 |
| sans littéraux, `[24,24,24,24]`, `b` appris | −0.005 | 0.514 | 0.685 | 0.355 | 0.667 | 0.443 |

Au-delà d'une couche sans littéraux, les scores se figent à `0.514 / 0.685 / 0.355 / 0.667` sur
**quatre architectures différentes** : c'est le **prédicteur constant**. Contrôle d'antitonie :
`signed=False` viole l'antitonie de `0.0e+00` sur les 5 jeux — c'est une impossibilité de
représentation, pas un défaut d'apprentissage, et la largeur ne la corrige pas.

**Réinjecter les littéraux à chaque étage est également nécessaire.** Avec littéraux mais
vocabulaire « pur » (`V = U` seulement), `[32,16,8]` tombe à **0.664** contre 0.931 en réinjectant.

---

## 6. La profondeur : deux couches, puis ça sature

| couches ET | 1 | **2** | 3 | 4 |
|---|---|---|---|---|
| moy | 0.916 | **0.931** | 0.931 | 0.931 |
| TTT | 0.904 | 0.933 | 0.933 | 0.942 |
| MONK-2 | 0.810 | 0.824 | 0.810 | 0.824 |

Les tailles **décroissantes** (`[32,16,8]`, `[16,32,16]`, `[24,24,24,24]`) n'apportent rien face à
`[32,32]` : ce qui compte est le nombre de couches, pas leur profil.

> ⚠️ **Le diagnostic D2 du dépôt est faux quand les poids sont résolus.** Il affirmait que
> `b ~ U[0,1]` contracte le signal et rend la sortie constante en profondeur. Mesuré, avec des poids
> résolus au lieu d'être tirés : l'écart-type des activations reste à **0.17–0.31 jusqu'à 4 couches**,
> et il est même *plus élevé* avec `b` aléatoire qu'avec `b` fixé. La contraction était un effet
> d'initialisation aléatoire des poids, pas du neurone. `b` aléatoire coûte bien 0.23, mais pour une
> autre raison que celle qui était écrite.

---

## 6bis. L'élagage — gratuit sur le train, et il fait gagner sur le test

`V2Delta.fit` élague par défaut (`prune=False` pour s'en passer). Quatre passes, **un seul critère,
conservateur** : *la prédiction sur le train ne doit pas changer*. Aucune décision n'est prise sur
des données de test, donc le gain de généralisation n'est pas une fuite — c'est de la
régularisation.

1. les unités dont `B` est nul : elles ne peuvent jamais gagner le `max` de la tête ;
2. **les vétos inutiles** — l'essentiel : 900 à 2300 littéraux retirés par modèle ;
3. les clauses devenues identiques après élagage ;
4. les unités devenues superflues.

10 graines :

| jeu | unités | littéraux/clause | test avant | **test après** |
|---|---|---|---|---|
| XNOR | 32 → **4** | 12.5 → **1.0** | 0.993 | 0.993 |
| MONK-1 | 8 → **4** | 14.9 → **1.5** | 1.000 | 1.000 |
| MONK-2 | 32 → **14** | 42.2 → **4.9** | 0.838 | **0.907** |
| TTT | 30 → **8** | 32.9 → **2.0** | 0.935 | **0.993** |
| BCW | 32 → **19** | 45.5 → **3.6** | 0.902 | **0.918** |
| **moyenne** | | | **0.934** | **0.962** |

Les vétos retirés étaient du surapprentissage. Prix : l'ajustement est deux fois plus long
(2 → 4 s sur MONK-1, 18 → 35 s sur TTT).

---

## 6ter. L'interprétabilité — aplatir les règles sur les littéraux d'entrée

L'élagage seul ne suffit pas : les règles restent en `u7 ET ¬u22`, des renvois opaques aux unités de
la couche cachée. `rules()` les **aplatit**, en distinguant les deux sens d'un véto :

| dans la clause | ce que ça exige | traitement |
|---|---|---|
| véto sur `¬u_m` | que l'unité `m` **s'allume** | **substitution** — un ET de ET s'aplatit |
| véto sur `u_m` | qu'elle reste **éteinte** | par De Morgan c'est une disjonction : gardée en **exception** |

D'où la forme `exigences SAUF SI (…) OU (…)`, exacte et lisible. Ce que ça donne :

**MONK-1** — la formule vraie est `(a1=a2) OU (a5=1)`, soit quatre termes en one-hot. Le modèle en
sort **exactement quatre**, à toutes les graines (écart-type 0.000) :

```
x0 ET x3   ·   x1 ET x4   ·   x2 ET x5   ·   x11
   a1=a2=1       a1=a2=2       a1=a2=3      a5=1
```

**MONK-2** — « exactement deux attributs à 1 ». Les règles l'écrivent comme un humain le ferait :
*deux sont allumés, sauf si un troisième l'est aussi.*

```
x0 ET x15 SAUF SI (x11 ET x15) OU (x15 ET x3) OU (x15 ET x6) OU (x0 ET x8)
```

**TTT** — des lignes gagnantes de morpion, trois littéraux chacune : `x2 ET x5 ET x8`,
`x11 ET x14 ET x17`.

---

## 7. Le banc

10 graines, split 50/50, médiane ± écart-type (`benchmark.py`, `md/RESULTATS_BANC.md`).

| jeu | **V2-Δ** | V2 minimal | Sugeno | V1 | V2 | CART |
|---|---|---|---|---|---|---|
| **XNOR** (R²) | **0.997** ±.002 | 0.996 | 0.997 | −1.213 | −0.437 | 0.964 |
| **MONK-1** | **1.000** ±.000 | 1.000 | 1.000 | 0.509 | 0.500 | 0.924 |
| **MONK-2** | **0.907** ±.041 | 0.850 | 0.683 | 0.317 | 0.317 | 0.812 |
| **TTT** | **0.998** ±.019 | 0.942 | 0.793 | 0.651 | 0.349 | 0.915 |
| **BCW** | **0.943** ±.016 | 0.918 | 0.879 | 0.344 | 0.355 | **0.943** |
| **moyenne** | **0.969** | 0.941 | 0.866 | | | 0.912 |

V2-Δ **égale ou bat CART sur les cinq jeux** — à égalité sur BCW (0.943), avec une *balanced
accuracy* meilleure (0.938 contre 0.933) — et les deux réseaux des articles **partout, largement**.

Il passe aussi devant `V2Simple` (0.969 contre 0.941), qui est pourtant **hors cahier des charges**
(une unité fondée par chaque exemple non couvert, donc une largeur déterminée par les données) et
servait de plafond de référence. Respecter le cahier des charges ne coûte rien ici : c'est
l'élagage, activé par défaut, qui a renversé l'écart (§6bis).

---

## 8. Conformité au cahier des charges

| | |
|---|---|
| **E1** architecture déclarée, indépendante des données, init aléatoire | ✅ `[2n, 32, 32, 1]`, `rng.random` |
| **E2** un seul type de neurone, poids dans `[0,1]` | ✅ `equ(mmp(A,v), b)`, `b` constante de position |
| **E3** aucune énumération | ✅ le support sort des valeurs de poids |
| **E4** lisibilité | ✅ `rules()` rend les clauses en clair |
| **E5** profondeur | ✅ 2 couches, gain mesuré |

---

## 9. Limites connues

- **BCW** : match nul avec CART (0.943), et c'est le seul jeu où le réseau ne prend pas l'avantage.
  Le réel bruité reste le point faible — le schéma « exceptions » y fait mieux (0.950, `V2_CREDIT.md`).
- **Coût** : le crédit est en `O(W·P·N·d)` par époque et par couche — et c'est aussi là qu'est toute
  la performance, donc ce coût n'est pas négociable en l'état. L'élagage **double** encore le temps
  d'ajustement ; il est activé par défaut, `prune=False` le désactive.
- L'ordre `E(0)` ↔ `Δ*` n'est **pas** exact sur cible graduée (Spearman 0.55–0.61). Que cela coûte
  peu est constaté, pas prouvé.
- **Redondance** : `rules()` sort parfois deux clauses identiques ; aucun élagage par subsomption
  n'est appliqué à la lecture.
- Les régimes de `b` (§4) et les littéraux (§5) sont mesurés à **5 graines**, et **avant que
  l'élagage ne devienne le défaut** — leur référence est 0.931, pas 0.969. Ce sont les écarts qui
  portent les conclusions, pas les niveaux. Le banc du §7 et la profondeur du §6 sont à jour.
- **L'entraînement n'est pas simplifiable** : les deux branches de la réparation sont chacune
  indispensable, sur des jeux disjoints (`md/V2_CREDIT.md` §2). Ce qui peut être simplifié, c'est
  l'exposé (§3.6).

---

## 10. Pour rejouer

```bash
python benchmark.py --seeds 10 --out md/RESULTATS_BANC.md   # le banc
python necessite_v2.py                                       # nécessité de chaque décision
python preuves_v2.py                                         # les deux défauts de V2, démontrés
python -m common.inversion_equ                               # l'inversion de l'équivalence
```

Les scripts qui ont produit §4, §5 et §6 ont été retirés au nettoyage et ne sont pas dans ce
dépôt.
