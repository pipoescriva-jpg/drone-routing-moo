"""Genera las gráficas de la memoria a partir de results/summary.csv y raw_results.json.

Uso: python -m experiments.make_plots
"""
from __future__ import annotations

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.plotting import COLORS, LABELS, MARKERS, plot_fronts, plot_route  # noqa: E402
from common.problem import load_problem  # noqa: E402
from common.scalar import scalar_value, scales  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ALGS = ["exact_bb", "geo_heuristic", "metaheuristic"]
plt.rcParams.update({"font.size": 9})


def load_rows():
    with open(os.path.join(RES, "summary.csv")) as fh:
        return [dict(r, N=int(r["N"]), **{k: float(v) for k, v in r.items()
                if k not in ("instance", "algorithm", "complete", "N")}) for r in csv.DictReader(fh)]


def grouped_bars(ax, rows, key, err, ylabel):
    Ns = sorted({r["N"] for r in rows})
    width = 0.26
    for k, alg in enumerate(ALGS):
        vals = [next(r for r in rows if r["N"] == n and r["algorithm"] == alg) for n in Ns]
        xs = [i + (k - 1) * width for i in range(len(Ns))]
        ax.bar(xs, [v[key] for v in vals], width, yerr=[v[err] for v in vals] if err else None,
               color=COLORS[alg], label=LABELS[alg], capsize=2)
    ax.set_xticks(range(len(Ns)))
    ax.set_xticklabels([f"N={n}" for n in Ns])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)


def main():
    rows = load_rows()
    with open(os.path.join(RES, "raw_results.json")) as fh:
        raw = json.load(fh)

    # 1) tiempo vs N (escala log)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for alg in ALGS:
        rs = sorted((r for r in rows if r["algorithm"] == alg), key=lambda r: r["N"])
        ax.errorbar([r["N"] for r in rs], [r["time_mean"] for r in rs],
                    yerr=[r["time_std"] for r in rs], marker=MARKERS[alg], color=COLORS[alg],
                    label=LABELS[alg], capsize=3)
        for r in rs:
            if r["complete"] == "False":
                ax.annotate("límite", (r["N"], r["time_mean"]), textcoords="offset points",
                            xytext=(0, 5), ha="center", fontsize=7, color=COLORS[alg])
    ax.set_yscale("log")
    ax.set_ylim(top=60)
    ax.set_xlabel("N (destinos)")
    ax.set_ylabel("Tiempo medio (s, log)")
    ax.set_xticks([10, 15, 20, 25])
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "time_vs_n.png"), dpi=200)
    plt.close(fig)

    # 2) hipervolumen y 3) diversidad
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0))
    grouped_bars(axs[0], rows, "hv_mean", "hv_std", "Hipervolumen (normalizado)")
    axs[0].set_title("Hipervolumen dominado (ref. 1.1)", fontsize=9)
    grouped_bars(axs[1], rows, "div_mean", "div_std", "Distancia media entre soluciones")
    axs[1].set_title("Diversidad del frente", fontsize=9)
    axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "hv_diversity.png"), dpi=200)
    plt.close(fig)

    # 4) frentes de Pareto (réplica 0) de las 4 instancias
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.0))
    for ax, name in zip(axs.flat, raw):
        fronts = {alg: [tuple(f) for f in raw[name]["algos"][alg]["runs"][0]["front"]] for alg in ALGS}
        plot_fronts(ax, fronts, f"{name} (tamaño del marcador = nº recargas)")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "pareto_fronts.png"), dpi=200)
    plt.close(fig)

    # 5) mapa de la instancia N=20 con la ruta de compromiso del mejor frente
    name = "n20" if "n20" in raw else list(raw)[-1]
    prob = load_problem(os.path.join(ROOT, "instances", f"{name}.json"))
    ref = [tuple(f) for f in raw[name]["reference_front"]]
    sc = scales(prob)
    target = min(ref, key=lambda f: scalar_value(f, (1 / 3,) * 3, sc))
    from metaheuristic.simulated_annealing import solve
    perm = None
    for seed in range(5):
        arch = solve(prob, seed=seed)["archive"].items
        for f, p in arch.items():
            if all(abs(a - b) < 1e-4 for a, b in zip(f, target)):
                perm = p
        if perm:
            break
    if perm is None:  # no debería pasar; se usa la mejor del último archivo
        perm = min(arch.items(), key=lambda it: scalar_value(it[0], (1 / 3,) * 3, sc))[1]
    f, route = prob.evaluate(perm, with_route=True)
    plot_route(prob, route, os.path.join(RES, "route_map.png"),
               f"{name}: {f[0]:.1f} km, riesgo {f[1]:.1f}, {f[2]} recargas")
    print("Gráficas guardadas en", RES)


if __name__ == "__main__":
    main()
