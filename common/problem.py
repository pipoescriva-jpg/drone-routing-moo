"""Modelo formal del problema y evaluación de rutas.

Una instancia JSON se transforma en un grafo dirigido completo
G = (V, A) sobre V = {hub} ∪ D ∪ S (destinos y estaciones de recarga).
Cada arco (i, j) es el camino libre de colisiones más corto en el grafo de
visibilidad y lleva un peso vectorial

    w(i, j) = < distancia, riesgo, consumo de batería >

- distancia: longitud del camino (simétrica).
- riesgo: sum_k  peso_k * longitud del camino dentro de la zona sensible k.
- consumo: longitud * (1 - u·viento) por tramo -> depende del sentido de
  vuelo, por eso el grafo es DIRIGIDO.

Una solución es una permutación de los destinos (circuito hamiltoniano que
sale y vuelve al hub). La política de recarga es determinista: si al ir de
u a v el dron no llegaría a v con reserva suficiente para alcanzar una
estación (o el hub), se desvía por la estación s que minimiza d(u,s)+d(s,v)
y recarga al 100 %.

Objetivos a minimizar: f = (distancia total, riesgo total, nº recargas).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import geometry as geo

Objectives = Tuple[float, float, int]


@dataclass
class Problem:
    name: str
    points: List[geo.Point]            # 0 = hub, 1..n = destinos, resto estaciones
    n_dest: int
    stations: List[int]                # índices de estaciones en `points`
    polygons: List[List[geo.Point]]
    risk_zones: List[dict]
    capacity: float
    wind: Tuple[float, float]
    D: List[List[float]] = field(default_factory=list)
    R: List[List[float]] = field(default_factory=list)
    C: List[List[float]] = field(default_factory=list)
    paths: Dict[Tuple[int, int], List[geo.Point]] = field(default_factory=dict)
    reserve: List[float] = field(default_factory=list)
    preprocess_time: float = 0.0
    refuel: List[int] = field(default_factory=list)   # estaciones + hub

    @property
    def hub(self) -> int:
        return 0

    @property
    def destinations(self) -> List[int]:
        return list(range(1, self.n_dest + 1))

    # ------------------------------------------------------------------ #
    # Evaluación
    # ------------------------------------------------------------------ #
    def best_detour(self, u: int, v: int, battery: float) -> Optional[int]:
        """Estación por la que desviarse entre u y v (None si no hay ninguna)."""
        best, best_d = None, math.inf
        need_after = self.reserve[v]
        for s in self.refuel:
            if s == u:
                continue
            if self.C[u][s] <= battery and self.C[s][v] + need_after <= self.capacity:
                d = self.D[u][s] + self.D[s][v]
                if d < best_d:
                    best, best_d = s, d
        return best

    def evaluate(self, perm: Sequence[int], with_route: bool = False):
        """Calcula f(perm). Devuelve None si la ruta es infactible.

        Si `with_route` es True devuelve también la secuencia real de nodos
        visitados (incluyendo las estaciones de recarga insertadas).
        """
        D, R, C, cap = self.D, self.R, self.C, self.capacity
        bat = cap
        cur = 0
        dist = risk = 0.0
        rech = 0
        route = [0]
        for nxt in list(perm) + [0]:
            need = C[cur][nxt] + self.reserve[nxt]
            if bat + 1e-9 >= need:
                dist += D[cur][nxt]
                risk += R[cur][nxt]
                bat -= C[cur][nxt]
            else:
                s = self.best_detour(cur, nxt, bat)
                if s is None:
                    return None
                dist += D[cur][s] + D[s][nxt]
                risk += R[cur][s] + R[s][nxt]
                bat = cap - C[s][nxt]
                rech += 1
                route.append(s)
            route.append(nxt)
            cur = nxt
        f = (dist, risk, rech)
        return (f, route) if with_route else f


# ---------------------------------------------------------------------- #
# Carga de instancias y preprocesado geométrico
# ---------------------------------------------------------------------- #
def _path_risk(path: Sequence[geo.Point], zones: Sequence[dict]) -> float:
    r = 0.0
    for a, b in zip(path, path[1:]):
        for z in zones:
            r += z["weight"] * geo.chord_length_in_circle(a, b, tuple(z["center"]), z["radius"])
    return r


def _path_consumption(path: Sequence[geo.Point], wind, rate: float) -> float:
    c = 0.0
    for a, b in zip(path, path[1:]):
        L = geo.dist(a, b)
        if L < 1e-12:
            continue
        ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        # viento a favor (u·w > 0) reduce el consumo; en contra lo aumenta
        c += L * rate * (1.0 - (ux * wind[0] + uy * wind[1]))
    return c


def load_problem(path: str) -> Problem:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return build_problem(data)


def build_problem(data: dict) -> Problem:
    t0 = time.perf_counter()
    hub = tuple(data["hub"])
    dests = [tuple(p) for p in data["destinations"]]
    stats = [tuple(p) for p in data["stations"]]
    points = [hub] + dests + stats
    polys = [[tuple(v) for v in poly] for poly in data["no_fly"]]
    for p in points:
        if any(geo.point_in_polygon(p, poly) for poly in polys):
            raise ValueError(f"El punto {p} está dentro de una zona no-fly")

    nodes, adj = geo.visibility_graph(points, polys, margin=data.get("margin", 0.6))
    n = len(points)
    wind = tuple(data.get("wind", [0.0, 0.0]))
    rate = data["battery"].get("rate", 1.0)
    D = [[0.0] * n for _ in range(n)]
    R = [[0.0] * n for _ in range(n)]
    C = [[0.0] * n for _ in range(n)]
    paths = {}
    for i in range(n):
        d, pred = geo.dijkstra(adj, i, len(nodes))
        for j in range(n):
            if i == j:
                continue
            if math.isinf(d[j]):
                raise ValueError(f"No hay camino factible entre {i} y {j}")
            p = [nodes[k] for k in geo.rebuild_path(pred, i, j)]
            paths[(i, j)] = p
            D[i][j] = d[j]
            R[i][j] = _path_risk(p, data.get("risk_zones", []))
            C[i][j] = _path_consumption(p, wind, rate)

    prob = Problem(
        name=data.get("name", "instancia"), points=points, n_dest=len(dests),
        stations=list(range(1 + len(dests), n)), polygons=polys,
        risk_zones=data.get("risk_zones", []), capacity=data["battery"]["capacity"],
        wind=wind, D=D, R=R, C=C, paths=paths)
    # reserva: batería mínima para poder llegar desde v a alguna estación/hub
    refuel = [0] + prob.stations          # el hub también permite recargar
    prob.refuel = refuel
    prob.reserve = [0.0 if (v == 0 or v in prob.stations) else
                    min(C[v][s] for s in refuel) for v in range(n)]
    prob.preprocess_time = time.perf_counter() - t0
    return prob
