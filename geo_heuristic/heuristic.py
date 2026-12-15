"""Heurística geométrica constructiva (rápida, determinista).

Idea: la geometría hace casi todo el trabajo.

1. Grafo de visibilidad (common/geometry.py): cada arco es el camino más
   corto que no corta ningún polígono no-fly (test de intersección de
   segmentos). Con él todos los arcos del grafo dirigido son factibles.
2. Para cada vector de pesos w del símplex se construyen tres rutas con
   criterios geométricos sobre la matriz escalarizada M_w:
     a) Inserción desde la envolvente convexa de los destinos (convex hull
        insertion): se parte del contorno convexo y se insertan los puntos
        interiores con el criterio de mínimo incremento de coste.
     b) Barrido angular (*sweep*) alrededor del hub.
     c) Vecino más cercano.
3. Cada ruta se mejora con 2-opt + Or-opt sobre M_w (búsqueda local).
4. Las rutas se evalúan con la política de recarga real y se guardan en un
   archivo de Pareto.

Complejidad: O(|W| * (N^2 + I_ls * N^3)) con I_ls pasadas de búsqueda local.
"""
from __future__ import annotations

import math
import time
from typing import List, Sequence

from common import geometry as geo
from common.pareto import ParetoArchive
from common.problem import Problem
from common.scalar import scalar_matrix, scales, simplex_weights


# ---------------------------------------------------------------------- #
# Construcción
# ---------------------------------------------------------------------- #
def tour_cost(M, perm: Sequence[int]) -> float:
    seq = [0, *perm, 0]
    return sum(M[a][b] for a, b in zip(seq, seq[1:]))


def hull_insertion(prob: Problem, M) -> List[int]:
    dests = prob.destinations
    pts = [prob.points[d] for d in dests]
    hull = [dests[i] for i in geo.convex_hull(pts)]
    # el ciclo empieza en el hub: se inserta el hub donde menos cuesta
    cycle = hull[:]
    rest = [d for d in dests if d not in cycle]
    best_pos = min(range(len(cycle)), key=lambda i: M[cycle[i - 1]][0] + M[0][cycle[i]] - M[cycle[i - 1]][cycle[i]])
    cycle.insert(best_pos, 0)
    while rest:
        best = (math.inf, None, None)
        for v in rest:
            for i in range(len(cycle)):
                a, b = cycle[i], cycle[(i + 1) % len(cycle)]
                inc = M[a][v] + M[v][b] - M[a][b]
                if inc < best[0]:
                    best = (inc, v, i + 1)
        _, v, pos = best
        cycle.insert(pos, v)
        rest.remove(v)
    k = cycle.index(0)
    return cycle[k + 1:] + cycle[:k]


def angular_sweep(prob: Problem, M) -> List[int]:
    hx, hy = prob.points[0]
    order = sorted(prob.destinations,
                   key=lambda d: math.atan2(prob.points[d][1] - hy, prob.points[d][0] - hx))
    # se prueban todos los puntos de corte y ambos sentidos
    best, best_c = order, math.inf
    for k in range(len(order)):
        for cand in (order[k:] + order[:k], (order[k:] + order[:k])[::-1]):
            c = tour_cost(M, cand)
            if c < best_c:
                best, best_c = cand, c
    return best


def nearest_neighbour(prob: Problem, M) -> List[int]:
    rest = set(prob.destinations)
    cur, perm = 0, []
    while rest:
        nxt = min(rest, key=lambda v: M[cur][v])
        perm.append(nxt)
        rest.remove(nxt)
        cur = nxt
    return perm


# ---------------------------------------------------------------------- #
# Búsqueda local (grafo dirigido: se recalcula el coste del tramo invertido)
# ---------------------------------------------------------------------- #
def two_opt(M, perm: List[int], max_pass: int = 30) -> List[int]:
    seq = [0, *perm, 0]
    n = len(seq)
    for _ in range(max_pass):
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                # invertir seq[i..j]
                old = M[seq[i - 1]][seq[i]] + M[seq[j]][seq[j + 1]]
                new = M[seq[i - 1]][seq[j]] + M[seq[i]][seq[j + 1]]
                for k in range(i, j):
                    old += M[seq[k]][seq[k + 1]]
                    new += M[seq[k + 1]][seq[k]]
                if new < old - 1e-12:
                    seq[i:j + 1] = seq[i:j + 1][::-1]
                    improved = True
        if not improved:
            break
    return seq[1:-1]


def or_opt(M, perm: List[int], max_pass: int = 30) -> List[int]:
    """Mueve bloques de 1-3 nodos consecutivos a la mejor posición."""
    perm = perm[:]
    for _ in range(max_pass):
        improved = False
        base = tour_cost(M, perm)
        for L in (1, 2, 3):
            for i in range(len(perm) - L + 1):
                block = perm[i:i + L]
                rest = perm[:i] + perm[i + L:]
                for j in range(len(rest) + 1):
                    if j == i:
                        continue
                    cand = rest[:j] + block + rest[j:]
                    c = tour_cost(M, cand)
                    if c < base - 1e-12:
                        perm, base, improved = cand, c, True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return perm


def local_search(M, perm):
    prev = None
    while prev != perm:
        prev = perm
        perm = or_opt(M, two_opt(M, perm))
    return perm


# ---------------------------------------------------------------------- #
# Interfaz pública
# ---------------------------------------------------------------------- #
def solve(prob: Problem, h: int = 6, seed: int | None = None, **_) -> dict:
    """Ejecuta la heurística geométrica para |W| = (h+1)(h+2)/2 pesos."""
    t0 = time.perf_counter()
    sc = scales(prob)
    archive = ParetoArchive()
    evaluated = 0
    for w in simplex_weights(h):
        M = scalar_matrix(prob, w, sc)
        for build in (hull_insertion, angular_sweep, nearest_neighbour):
            perm = local_search(M, build(prob, M))
            f = prob.evaluate(perm)
            evaluated += 1
            if f is not None:
                archive.add(f, perm)
    return {"algorithm": "geo_heuristic", "front": archive.front(), "archive": archive,
            "time": time.perf_counter() - t0, "evaluations": evaluated, "complete": True}
