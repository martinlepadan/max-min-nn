"""Compare two `banc_cv` stores cell by cell (regression check).

    python -m experiences.banc_cv --blocs banc --store /tmp/verif.json --out /tmp/verif.md
    python -m experiences.compare_magasins resultats/banc_cv.json /tmp/verif.json

Only cells present in both stores are compared. Timings (field `temps`, block `chrono`) are
ignored. Everything else must be equal, since every computation is seeded.
Exit code: 0 if all compared cells are equal, 1 otherwise.
"""
import argparse
import json
import sys

CHAMPS_IGNORES = {"temps"}
BLOCS_IGNORES = {"chrono"}


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)["cellules"]


def differences(a, b):
    """Return the names of the fields on which two cells differ."""
    if not (a.get("ok") and b.get("ok")):
        return [] if a.get("ok") == b.get("ok") else ["état (une des deux est en erreur)"]
    va, vb = a["v"], b["v"]
    if not isinstance(va, dict) or not isinstance(vb, dict):
        return [] if va == vb else ["valeur"]
    champs = sorted((set(va) | set(vb)) - CHAMPS_IGNORES)
    return [c for c in champs if va.get(c) != vb.get(c)]


def main():
    ap = argparse.ArgumentParser(description="Compare two banc_cv stores, ignoring timings.")
    ap.add_argument("reference", help="reference store (e.g. resultats/banc_cv.json)")
    ap.add_argument("candidat", help="store to check")
    cfg = ap.parse_args()

    reference, candidat = lire(cfg.reference), lire(cfg.candidat)
    communes = [c for c in candidat if c in reference and c.split("|")[1] not in BLOCS_IGNORES]
    absentes = [c for c in candidat if c not in reference]

    ecarts = 0
    for cle in communes:
        champs = differences(reference[cle], candidat[cle])
        if champs:
            ecarts += 1
            print(f"DIFFÈRE    {cle}   sur : {', '.join(champs)}")

    print(f"{len(communes)} cellule(s) comparée(s), {len(communes) - ecarts} identique(s), "
          f"{ecarts} différente(s)")
    if absentes:
        print(f"{len(absentes)} cellule(s) du candidat absente(s) de la référence (non comparées)")
    return 1 if ecarts else 0


if __name__ == "__main__":
    sys.exit(main())
