# Les tableaux des annexes, protocole 50/50

Produit par `experiences/tableaux_annexes.py`.

## Tableau 6 — les régimes de l'interrupteur

5 graines, découpage 50/50, SANS élagage. Médiane sur les graines, puis moyenne sur les cinq jeux.

| | XNOR | MONK-1 | MONK-2 | TTT | BCW | moyenne |
|---|---|---|---|---|---|---|
| fixé par position, (0, 0, 1) | 0.995 | 1.000 | 0.824 | 0.933 | 0.901 | **0.931** |
| appris, grille {0, 1} | 0.995 | 1.000 | 0.815 | 0.958 | 0.868 | **0.927** |
| appris, grille à six niveaux | 0.995 | 1.000 | 0.815 | 0.958 | 0.854 | **0.924** |
| règle de l'article | 0.992 | 1.000 | 0.819 | 0.871 | 0.819 | **0.900** |
| aléatoire binaire, gelé | 0.993 | 1.000 | 0.819 | 0.871 | 0.819 | **0.900** |
| aléatoire uniforme, gelé | 0.194 | 1.000 | 0.745 | 0.927 | 0.880 | **0.749** |
| b = 1/2 partout | -0.001 | 0.514 | 0.685 | 0.355 | 0.667 | **0.444** |

## Tableau 7 — la cible des couches cachées

5 graines, découpage 50/50, AVEC élagage. Médiane sur les graines, puis moyenne sur les cinq jeux.

| | XNOR | MONK-1 | MONK-2 | TTT | BCW | moyenne |
|---|---|---|---|---|---|---|
| y à chaque couche | 0.998 | 1.000 | 0.912 | 0.996 | 0.939 | **0.969** |
| demandes de la couche suivante | 0.998 | 1.000 | 0.907 | 1.000 | 0.942 | **0.969** |
| erreur de la couche précédente | 0.997 | 1.000 | 0.861 | 0.965 | 0.944 | **0.953** |

## Tableau 8 — balayage des réglages

5 graines, découpage 50/50, AVEC élagage. Médiane sur les graines, puis moyenne sur les cinq jeux.

| | XNOR | MONK-1 | MONK-2 | TTT | BCW | moyenne |
|---|---|---|---|---|---|---|
| K = 1 | 0.997 | 1.000 | 0.866 | 0.962 | 0.950 | **0.955** |
| K = 2 | 0.998 | 1.000 | 0.912 | 0.996 | 0.939 | **0.969** |
| K = 3 | 0.998 | 1.000 | 0.889 | 1.000 | 0.933 | **0.964** |
| K = 4 | 0.997 | 1.000 | 0.843 | 1.000 | 0.936 | **0.955** |
| époques = 1 | 0.998 | 1.000 | 0.634 | 0.802 | 0.936 | **0.874** |
| époques = 3 | 0.998 | 1.000 | 0.903 | 1.000 | 0.933 | **0.967** |
| époques = 5 | 0.998 | 1.000 | 0.912 | 0.996 | 0.939 | **0.969** |
| époques = 8 | 0.998 | 1.000 | 0.894 | 1.000 | 0.959 | **0.970** |
| couches ET = 1 | 0.998 | 1.000 | 0.847 | 0.985 | 0.930 | **0.952** |
| couches ET = 2 | 0.998 | 1.000 | 0.912 | 0.996 | 0.939 | **0.969** |
| couches ET = 3 | 0.997 | 1.000 | 0.921 | 0.956 | 0.942 | **0.963** |
| couches ET = 4 | 0.997 | 1.000 | 0.926 | 1.000 | 0.936 | **0.972** |
| couches ET = 5 | 0.997 | 1.000 | 0.921 | 0.987 | 0.942 | **0.970** |

