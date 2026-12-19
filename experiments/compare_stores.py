"""Compare two `cv_benchmark` stores cell by cell (regression check).

    python -m experiments.cv_benchmark --blocks banc --store /tmp/verif.json --out /tmp/verif.md
    python -m experiments.compare_stores results/cv_benchmark.json /tmp/verif.json

Only cells present in both stores are compared. Timings (field `times`, block `timing`) are
ignored. Everything else must be equal, since every computation is seeded.
Exit code: 0 if all compared cells are equal, 1 otherwise.
"""
import argparse
import json
import sys

IGNORED_FIELDS = {"times"}
IGNORED_BLOCKS = {"timing"}


def read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["cells"]


def differences(a, b):
    """Return the names of the fields on which two cells differ."""
    if not (a.get("ok") and b.get("ok")):
        return [] if a.get("ok") == b.get("ok") else ["état (une des deux est en erreur)"]
    va, vb = a["v"], b["v"]
    if not isinstance(va, dict) or not isinstance(vb, dict):
        return [] if va == vb else ["valeur"]
    fields = sorted((set(va) | set(vb)) - IGNORED_FIELDS)
    return [c for c in fields if va.get(c) != vb.get(c)]


def main():
    ap = argparse.ArgumentParser(description="Compare two cv_benchmark stores, ignoring timings.")
    ap.add_argument("reference", help="reference store (e.g. results/cv_benchmark.json)")
    ap.add_argument("candidate", help="store to check")
    cfg = ap.parse_args()

    reference, candidate = read(cfg.reference), read(cfg.candidate)
    shared = [c for c in candidate if c in reference and c.split("|")[1] not in IGNORED_BLOCKS]
    missing = [c for c in candidate if c not in reference]

    gaps = 0
    for key in shared:
        fields = differences(reference[key], candidate[key])
        if fields:
            gaps += 1
            print(f"DIFFÈRE    {key}   sur : {', '.join(fields)}")

    print(f"{len(shared)} cellule(s) comparée(s), {len(shared) - gaps} identique(s), "
          f"{gaps} différente(s)")
    if missing:
        print(f"{len(missing)} cellule(s) du candidat absente(s) de la référence (non comparées)")
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main())
