# Légendes des figures

> Note du 19 décembre 2026 — ces deux figures et ces légendes datent d'un état antérieur du
> projet et ne figurent pas dans le mémoire. Le script qui les produisait, `descriptives.py`, a
> été retiré ; le README dit où le retrouver.

*Texte à recopier tel quel sous chaque figure du mémoire. Les figures sont produites par
`descriptives.py` ; les fichiers `.pdf` sont vectoriels et doivent être préférés au `.png`.*

## Figure 1 — `fig1_perte_paliers.pdf`

**Figure 1 — La perte d'un réseau max-min est plate par morceaux : la dérivée est nulle sur 75 % de
l'intervalle et l'information est concentrée aux points de rupture.** Panneau supérieur : erreur
quadratique moyenne en fonction de la certitude $B$ d'une unité du réseau V2 minimal ajusté sur le jeu V1,
tous les autres paramètres étant gelés, mesurée sur 30 observations d'entraînement réelles. La courbe
comporte 2 paliers rigoureusement constants (surlignés en gris), séparés par des points de rupture
(traits verticaux) où elle cesse d'être dérivable. Elle n'est pas en escalier : elle est continue, et
entre deux paliers elle est lisse — sur la plage où la clause remporte le maximum avec $B$ inférieur à
son degré de satisfaction, la prédiction vaut $B$ et l'erreur vaut $(B-y)^2$, une parabole. Panneau
inférieur : la raison des paliers — le nombre d'observations pour lesquelles la clause remporte le
maximum de la tête. Une clause qui n'en remporte aucune n'influence pas la sortie, donc pas la perte.
La clause tracée est celle dont le profil comporte le plus de paliers parmi les 31 clauses
**candidates** de la tête : c'est donc le cas le plus **favorable** à une méthode de gradient. Sur l'ensemble des clauses,
la dérivée est nulle sur 100 % de l'intervalle en médiane. Un gradient est donc nul presque
partout, et là où il ne l'est pas il pointe vers un point de rupture plutôt que vers un point
stationnaire : l'optimisation porte sur une **configuration discrète**, non sur une direction continue.
C'est ce qui exclut la descente de gradient et justifie la résolution analytique retenue.

## Figure 2 — `fig2_bcw_distributions.pdf`

**Figure 2 — Distributions des neuf variables de BCW selon la classe : les variables sont
discriminantes, dissymétriques et riches en valeurs extrêmes.** Boîtes à moustaches (règle de Tukey :
moustaches à 1,5 × écart interquartile, points au-delà tracés individuellement) des neuf variables
cytologiques du jeu Breast Cancer Wisconsin, sur les 683 observations complètes, séparées entre tumeurs
bénignes (n = 444, boîtes blanches) et malignes (n = 239, boîtes grisées). Toutes les variables sont
mesurées sur la même échelle ordinale de 1 à 10. Les distributions bénignes sont fortement concentrées
sur la valeur 1 — d'où le grand nombre de points extrêmes au sens de Tukey, qui sont ici des
observations légitimes et non des erreurs de saisie —, tandis que les distributions malignes sont
étalées sur toute l'échelle. Le recouvrement entre classes est faible pour l'uniformité de taille et de
forme des cellules, et fort pour les mitoses.
