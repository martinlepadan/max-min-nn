"""Tables 6 to 8 of the report (appendices C, D, G), on their 50/50 split protocol.

    python -m experiences.tableaux_annexes                       # the three tables, 5 seeds
    python -m experiences.tableaux_annexes --tableaux regimes    # one table
    python -m experiences.tableaux_annexes --seeds 2 --jobs 4

    regimes    table 6 (appendix C)  regimes of the switch `b`         without pruning
    cibles     table 7 (appendix D)  target of the hidden layers       with pruning
    reglages   table 8 (appendix G)  K, epochs, number of AND layers   with pruning

Median over the seeds, then mean over the five datasets. The captions of tables 7 and 8 say
"without pruning" but their numbers are those of the pruned model, so they are pruned here;
`--avec-elagage` and `--sans-elagage` force pruning on or off for every table.
"""
import argparse
import os
import time

import numpy as np
from joblib import Parallel, delayed

from experiences.jeux import DATASETS, ORDER, score
from experiences.variantes import fit_demandes, fit_exceptions, fit_switch
from models.v2.credit_delta import V2Delta

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Rows of each table
# A row is (label, fit function). The fit function takes (Xtrain, ytrain, seed) and returns an
# unpruned model; pruning, if any, is done afterwards by `mesure`.

def _v2delta(**reglages):
    def ajuste(Xtr, ytr, graine):
        return V2Delta.fit(Xtr, ytr, prune=False, seed=graine, **reglages)
    return ajuste


def _regime(nom):
    def ajuste(Xtr, ytr, graine):
        modele, _ = fit_switch(Xtr, ytr, nom, seed=graine)
        return modele
    return ajuste


def _cible_demandes(Xtr, ytr, graine):
    return fit_demandes(Xtr, ytr, seed=graine)


def _cible_exceptions(Xtr, ytr, graine):
    return fit_exceptions(Xtr, ytr, seed=graine)


TABLEAUX = {
    "regimes": dict(
        titre="Tableau 6 — les régimes de l'interrupteur",
        elagage=False,
        lignes=[
            ("fixé par position, (0, 0, 1)", _regime("position")),
            ("appris, grille {0, 1}", _regime("appris01")),
            ("appris, grille à six niveaux", _regime("appris6")),
            ("règle de l'article", _regime("article")),
            ("aléatoire binaire, gelé", _regime("binaire")),
            ("aléatoire uniforme, gelé", _regime("uniforme")),
            ("b = 1/2 partout", _regime("demi")),
        ]),
    "cibles": dict(
        titre="Tableau 7 — la cible des couches cachées",
        elagage=True,
        lignes=[
            ("y à chaque couche", _v2delta()),
            ("demandes de la couche suivante", _cible_demandes),
            ("erreur de la couche précédente", _cible_exceptions),
        ]),
    "reglages": dict(
        titre="Tableau 8 — balayage des réglages",
        elagage=True,
        lignes=(
            [(f"K = {k}", _v2delta(k=k)) for k in (1, 2, 3, 4)]
            + [(f"époques = {e}", _v2delta(epochs=e)) for e in (1, 3, 5, 8)]
            + [(f"couches ET = {p}", _v2delta(sizes=[32] * p)) for p in (1, 2, 3, 4, 5)]
        )),
}


# Measurement

def mesure(ajuste, jeu, graine, elaguer):
    """Return the test score of one fit on the 50/50 split of seed `graine`.

    If `elaguer` is true and the model has a `prune` method, it is pruned on the training half
    before scoring."""
    _, chargeur, tache, _ = DATASETS[jeu]
    Xtr, ytr, Xte, yte = chargeur(graine)
    modele = ajuste(Xtr, ytr, graine)
    if elaguer and hasattr(modele, "prune"):
        modele.prune(Xtr, ytr, critere=V2Delta.CRITERE, rapide=False)
    return score(tache, yte, modele.predict_proba(Xte))


def calcule(nom, graines, elaguer, jobs):
    """Compute every cell of table `nom` on `jobs` processes.

    Returns a list of rows `(label, median per dataset, mean over the datasets)`."""
    lignes = TABLEAUX[nom]["lignes"]
    unites = [(i, jeu, g) for i in range(len(lignes)) for jeu in ORDER for g in range(graines)]
    scores = Parallel(n_jobs=jobs)(
        delayed(mesure)(lignes[i][1], jeu, g, elaguer) for i, jeu, g in unites)

    par_cellule = {}
    for (i, jeu, _), s in zip(unites, scores):
        par_cellule.setdefault((i, jeu), []).append(s)

    resultat = []
    for i, (libelle, _) in enumerate(lignes):
        medianes = [float(np.median(par_cellule[(i, jeu)])) for jeu in ORDER]
        resultat.append((libelle, medianes, float(np.mean(medianes))))
    return resultat


def en_markdown(nom, lignes, graines, elaguer):
    titre = TABLEAUX[nom]["titre"]
    sortie = [f"## {titre}", "",
              f"{graines} graines, découpage 50/50, {'AVEC' if elaguer else 'SANS'} élagage. "
              "Médiane sur les graines, puis moyenne sur les cinq jeux.", "",
              "| | " + " | ".join(DATASETS[j][0] for j in ORDER) + " | moyenne |",
              "|" + "---|" * (len(ORDER) + 2)]
    for libelle, medianes, moyenne in lignes:
        sortie.append(f"| {libelle} | " + " | ".join(f"{v:.3f}" for v in medianes)
                      + f" | **{moyenne:.3f}** |")
    return sortie + [""]


def main():
    ap = argparse.ArgumentParser(
        description="Tables 6, 7 and 8 of the report (appendices C, D, G), 50/50 protocol.")
    ap.add_argument("--tableaux", nargs="+", default=list(TABLEAUX), choices=list(TABLEAUX),
                    help="tables to compute (default: all three)")
    ap.add_argument("--seeds", type=int, default=5, help="seeds (default 5, as in the report)")
    ap.add_argument("--jobs", type=int, default=-1, help="processes (default -1: all cores)")
    groupe = ap.add_mutually_exclusive_group()
    groupe.add_argument("--avec-elagage", action="store_true",
                        help="prune in every table (ignored for `regimes`, whose "
                             "free-switch model has no pruning)")
    groupe.add_argument("--sans-elagage", action="store_true",
                        help="prune in no table")
    ap.add_argument("--out", default=os.path.join(RACINE, "resultats", "TABLEAUX_ANNEXES.md"),
                    help="output Markdown file (default: resultats/TABLEAUX_ANNEXES.md)")
    cfg = ap.parse_args()

    texte = ["# Les tableaux des annexes, protocole 50/50", "",
             "Produit par `experiences/tableaux_annexes.py`.", ""]
    for nom in cfg.tableaux:
        elaguer = TABLEAUX[nom]["elagage"]
        if cfg.avec_elagage:
            elaguer = True
        if cfg.sans_elagage:
            elaguer = False
        depart = time.time()
        lignes = calcule(nom, cfg.seeds, elaguer, cfg.jobs)
        bloc = en_markdown(nom, lignes, cfg.seeds, elaguer)
        print("\n".join(bloc) + f"({time.time() - depart:.0f} s)\n", flush=True)
        texte += bloc
        with open(cfg.out, "w", encoding="utf-8") as f:      # rewritten after each table
            f.write("\n".join(texte) + "\n")
    print(f"→ écrit dans {cfg.out}")


if __name__ == "__main__":
    main()
