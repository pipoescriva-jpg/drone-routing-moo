"""Visualizaciones: mapa de la instancia con la ruta y frentes de Pareto."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon as MplPolygon  # noqa: E402

COLORS = {"exact_bb": "#1f4e79", "geo_heuristic": "#d9822b", "metaheuristic": "#2e8b57"}
LABELS = {"exact_bb": "Branch & Bound", "geo_heuristic": "Heurística geométrica",
          "metaheuristic": "Recocido simulado"}
MARKERS = {"exact_bb": "o", "geo_heuristic": "s", "metaheuristic": "^"}


def draw_map(ax, prob, route=None, title=None):
    for z in prob.risk_zones:
        ax.add_patch(Circle(z["center"], z["radius"], color="#e15759",
                            alpha=0.06 + 0.04 * z["weight"], lw=0))
    for poly in prob.polygons:
        ax.add_patch(MplPolygon(poly, closed=True, fc="#555555", ec="black", alpha=0.75))
    if route:
        for a, b in zip(route, route[1:]):
            path = prob.paths[(a, b)]
            ax.plot([p[0] for p in path], [p[1] for p in path], "-", color="#1f77b4", lw=1.6)
    d = [prob.points[i] for i in prob.destinations]
    s = [prob.points[i] for i in prob.stations]
    ax.scatter(*zip(*d), s=22, c="#1f77b4", zorder=3, label="destino")
    ax.scatter(*zip(*s), s=60, marker="P", c="#2ca02c", zorder=3, label="estación")
    ax.scatter(*prob.points[0], s=110, marker="*", c="#d62728", zorder=4, label="hub")
    ax.set_aspect("equal")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def plot_route(prob, route, path, title=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    draw_map(ax, prob, route, title)
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_fronts(ax, fronts: dict, title=None):
    """fronts: {algoritmo: [(dist, riesgo, recargas), ...]}"""
    for alg, fr in fronts.items():
        if not fr:
            continue
        xs, ys, qs = zip(*fr)
        ax.scatter(xs, ys, s=[18 + 14 * q for q in qs], marker=MARKERS[alg],
                   facecolors="none", edgecolors=COLORS[alg], lw=1.2, label=LABELS[alg])
    ax.set_xlabel("Distancia total (km)")
    ax.set_ylabel("Riesgo acumulado")
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
