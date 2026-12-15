"""Crecimiento empírico del B&B exacto (sin límite de tiempo) para N pequeños.

Compara nodos explorados con N! (permutaciones) para cuantificar la poda.
Uso: python -m experiments.bb_scaling
"""
import csv
import math
import os

from common.problem import build_problem
from exact_bb.branch_and_bound import solve
from instances.generate import generate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    rows = []
    for n in (6, 7, 8, 9, 10):
        prob = build_problem(generate(n, 100 + n))
        for warm in (False, True):
            r = solve(prob, time_limit=600, warm_start=warm)
            total = sum(math.factorial(n) // math.factorial(n - k) for k in range(n + 1))
            rows.append({"N": n, "warm_start": warm, "time": round(r["time"], 3),
                         "nodes": r["nodes"], "tree_nodes": total,
                         "explored_pct": round(100 * r["nodes"] / total, 3),
                         "front": len(r["front"])})
            print(rows[-1], flush=True)
    with open(os.path.join(ROOT, "results", "bb_scaling.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
