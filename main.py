"""Punto de entrada: resuelve una instancia JSON con uno o varios algoritmos.

Ejemplos:
    python main.py instances/n10.json                    # los tres algoritmos
    python main.py instances/n15.json --algo metaheuristic --seed 3
    python main.py instances/n20.json --algo exact_bb --time-limit 60 --out results/n20
"""
from __future__ import annotations

import argparse
import json
import os

from common.problem import load_problem
from common.scalar import scalar_value, scales
from exact_bb.branch_and_bound import solve as solve_bb
from geo_heuristic.heuristic import solve as solve_geo
from metaheuristic.simulated_annealing import solve as solve_sa

SOLVERS = {"exact_bb": solve_bb, "geo_heuristic": solve_geo, "metaheuristic": solve_sa}


def main():
    ap = argparse.ArgumentParser(description="Planificación multiobjetivo de rutas de drones")
    ap.add_argument("instance", help="fichero .json de la instancia")
    ap.add_argument("--algo", choices=[*SOLVERS, "all"], default="all")
    ap.add_argument("--time-limit", type=float, default=30.0, help="límite del B&B (s)")
    ap.add_argument("--seed", type=int, default=0, help="semilla del recocido")
    ap.add_argument("--out", default=None, help="carpeta para guardar JSON y gráficas")
    args = ap.parse_args()

    prob = load_problem(args.instance)
    print(f"Instancia {prob.name}: {prob.n_dest} destinos, {len(prob.stations)} estaciones, "
          f"{len(prob.polygons)} zonas no-fly, batería {prob.capacity}")
    print(f"Preprocesado (grafo de visibilidad + caminos mínimos): {prob.preprocess_time:.3f} s\n")

    algos = list(SOLVERS) if args.algo == "all" else [args.algo]
    results = {}
    for name in algos:
        res = SOLVERS[name](prob, time_limit=args.time_limit, seed=args.seed)
        results[name] = res
        status = "" if res.get("complete", True) else "  (límite de tiempo alcanzado)"
        print(f"== {name}: {len(res['front'])} soluciones no dominadas en {res['time']:.2f} s{status}")
        print(f"   {'distancia':>10} {'riesgo':>9} {'recargas':>8}")
        for f in res["front"]:
            print(f"   {f[0]:10.2f} {f[1]:9.2f} {f[2]:8d}")
        print()

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        from common.plotting import plot_fronts, plot_route
        import matplotlib.pyplot as plt

        dump = {k: {"time": r["time"], "complete": r.get("complete", True),
                    "front": [{"f": list(f), "perm": list(p)} for f, p in sorted(r["archive"].items.items())]}
                for k, r in results.items()}
        with open(os.path.join(args.out, f"{prob.name}_results.json"), "w") as fh:
            json.dump(dump, fh, indent=1)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        plot_fronts(ax, {k: r["front"] for k, r in results.items()}, f"Frentes - {prob.name}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{prob.name}_fronts.png"), dpi=150)
        # ruta de compromiso (pesos iguales) del primer algoritmo
        sc = scales(prob)
        arch = results[algos[0]]["archive"].items
        f, perm = min(arch.items(), key=lambda it: scalar_value(it[0], (1 / 3,) * 3, sc))
        _, route = prob.evaluate(perm, with_route=True)
        plot_route(prob, route, os.path.join(args.out, f"{prob.name}_route.png"),
                   f"{prob.name}: d={f[0]:.1f} km, riesgo={f[1]:.1f}, recargas={f[2]}")
        print(f"Resultados guardados en {args.out}/")


if __name__ == "__main__":
    main()
