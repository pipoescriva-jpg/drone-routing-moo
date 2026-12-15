"""Banco de experimentos.

Para cada instancia y algoritmo:
  - 5 réplicas cronometradas (time.perf_counter). En el recocido cada réplica
    usa una semilla distinta; B&B y heurística son deterministas.
  - 1 ejecución adicional con tracemalloc para medir la memoria pico (se
    separa porque tracemalloc ralentiza Python y falsearía los tiempos).
  - Frente de Pareto de cada réplica (distancia, riesgo, recargas).

Métricas (sobre objetivos normalizados con el ideal/nadir de la unión de
todos los frentes de la instancia; punto de referencia 1.1):
  - Hipervolumen (HV), diversidad (distancia media entre soluciones),
    spacing e IGD frente al mejor frente conocido.

Uso:  python -m experiments.run_experiments [--time-limit 20] [--reps 5]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import tracemalloc

from common.pareto import (hypervolume, mean_pairwise_distance, nondominated,
                           normalize, spacing)
from common.problem import load_problem
from main import SOLVERS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def igd(front, ref_front):
    import math
    if not front:
        return float("nan")
    return sum(min(math.dist(r, p) for p in front) for r in ref_front) / len(ref_front)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*", default=["n10", "n15", "n20", "n25"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=20.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    raw = {}
    for name in args.instances:
        prob = load_problem(os.path.join(ROOT, "instances", f"{name}.json"))
        raw[name] = {"n": prob.n_dest, "preprocess": prob.preprocess_time, "algos": {}}
        for alg, solver in SOLVERS.items():
            runs = []
            for rep in range(args.reps):
                r = solver(prob, time_limit=args.time_limit, seed=rep)
                runs.append({"time": r["time"], "front": [list(f) for f in r["front"]],
                             "complete": r.get("complete", True),
                             "nodes": r.get("nodes"), "pruned": r.get("pruned")})
                print(f"{name} {alg:14s} rep{rep} t={r['time']:7.2f}s |F|={len(r['front'])}"
                      f"{'' if r.get('complete', True) else ' (timeout)'}", flush=True)
            tracemalloc.start()
            solver(prob, time_limit=args.time_limit, seed=0)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            raw[name]["algos"][alg] = {"runs": runs, "peak_mem_kb": peak / 1024}
        with open(os.path.join(args.out, "raw_results.json"), "w") as fh:
            json.dump(raw, fh)

    # ------------------------- métricas -------------------------
    rows = []
    for name, data in raw.items():
        allpts = [tuple(f) for a in data["algos"].values() for r in a["runs"] for f in r["front"]]
        ref_front = nondominated(allpts)
        ideal = tuple(min(p[k] for p in allpts) for k in range(3))
        nadir = tuple(max(p[k] for p in allpts) for k in range(3))
        ref_norm = normalize(ref_front, ideal, nadir)
        hv_ref = hypervolume(ref_norm, (1.1, 1.1, 1.1))
        data["reference_front"] = ref_front
        for alg, a in data["algos"].items():
            hv, div, sp, ig, sizes, contrib = [], [], [], [], [], []
            for r in a["runs"]:
                fr = normalize([tuple(f) for f in r["front"]], ideal, nadir)
                hv.append(hypervolume(fr, (1.1, 1.1, 1.1)))
                div.append(mean_pairwise_distance(fr))
                sp.append(spacing(fr))
                ig.append(igd(fr, ref_norm))
                sizes.append(len(fr))
                own = set(tuple(round(x, 6) for x in f) for f in r["front"])
                contrib.append(sum(1 for p in ref_front if tuple(round(x, 6) for x in p) in own))
            times = [r["time"] for r in a["runs"]]
            sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0
            rows.append({
                "instance": name, "N": data["n"], "algorithm": alg,
                "time_mean": st.mean(times), "time_std": sd(times),
                "peak_mem_kb": a["peak_mem_kb"],
                "front_size": st.mean(sizes),
                "hv_mean": st.mean(hv), "hv_std": sd(hv), "hv_ratio": st.mean(hv) / hv_ref,
                "div_mean": st.mean(div), "div_std": sd(div),
                "spacing": st.mean(sp), "igd_mean": st.mean(ig), "igd_std": sd(ig),
                "ref_points": st.mean(contrib), "ref_size": len(ref_front),
                "complete": all(r["complete"] for r in a["runs"]),
            })
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "raw_results.json"), "w") as fh:
        json.dump(raw, fh)
    print(f"\nResumen en {args.out}/summary.csv")


if __name__ == "__main__":
    main()
