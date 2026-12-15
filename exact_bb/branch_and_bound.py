"""Branch-and-Bound multiobjetivo con poda por dominancia de cotas.

Exploración en profundidad (DFS) del árbol de permutaciones: el nivel k fija
el k-ésimo destino de la ruta. En cada nodo se conoce el coste exacto del
prefijo (distancia, riesgo, recargas y batería restante, aplicando la misma
política de recarga que `Problem.evaluate`) y se calcula un vector de cotas
inferiores LB = (LB_dist, LB_riesgo, LB_recargas) del coste de cualquier
ruta completa que extienda el prefijo:

  LB_obj  = coste_prefijo + sum_{v en U ∪ {hub}} min_{u ∈ U ∪ {actual} ∪ S} w_obj(u, v)
            (cada nodo pendiente tiene que recibir al menos un arco entrante;
             incluir las estaciones S hace la cota válida aunque haya desvíos)
  LB_rec  = recargas + ceil( (LB_consumo - batería) / capacidad )

Poda: si alguna solución del archivo de Pareto domina débilmente a LB, el
subárbol no puede aportar ninguna solución no dominada nueva -> se poda.
El archivo se inicializa con las soluciones de la heurística geométrica
(cotas superiores heurísticas), lo que acelera mucho la poda.

Si termina sin agotar el tiempo, el frente obtenido es el frente de Pareto
EXACTO del modelo. Si se alcanza el límite de tiempo, devuelve el mejor
frente encontrado (algoritmo *anytime*) y marca complete=False.

Peor caso: O(N!) nodos; cada nodo cuesta O(N * |V|) por el cálculo de cotas.
"""
from __future__ import annotations

import math
import time

from common.pareto import ParetoArchive
from common.problem import Problem
from common.scalar import scalar_matrix, scales


class _Timeout(Exception):
    pass


def solve(prob: Problem, time_limit: float = 30.0, warm_start: bool = True,
          seed: int | None = None, **_) -> dict:
    t0 = time.perf_counter()
    n = len(prob.points)
    D, R, C = prob.D, prob.R, prob.C
    cap = prob.capacity
    dests = prob.destinations
    refuel = prob.refuel
    reserve = prob.reserve
    archive = ParetoArchive()

    if warm_start:  # cotas superiores iniciales
        from geo_heuristic.heuristic import solve as geo_solve
        for f, perm in geo_solve(prob, h=4)["archive"].items.items():
            archive.add(f, perm)

    # Para cada destino/hub v: fuentes ordenadas por coste entrante, por objetivo
    def incoming_sorted(M):
        return {v: sorted((M[u][v], u) for u in range(n) if u != v) for v in [0] + dests}

    inD, inR, inC = incoming_sorted(D), incoming_sorted(R), incoming_sorted(C)
    refuel_set = set(refuel)

    def min_in(lst, allowed):
        for c, u in lst:
            if u in allowed or u in refuel_set:
                return c
        return 0.0

    # orden de los hijos: suma ponderada equilibrada (heurística de guía)
    M = scalar_matrix(prob, (1 / 3, 1 / 3, 1 / 3), scales(prob))

    stats = {"nodes": 0, "pruned": 0, "leaves": 0}
    deadline = t0 + time_limit

    def step(cur, nxt, bat):
        """Aplica la política de recarga. Devuelve (dD, dR, dQ, bat') o None."""
        if bat + 1e-9 >= C[cur][nxt] + reserve[nxt]:
            return D[cur][nxt], R[cur][nxt], 0, bat - C[cur][nxt]
        s = prob.best_detour(cur, nxt, bat)
        if s is None:
            return None
        return D[cur][s] + D[s][nxt], R[cur][s] + R[s][nxt], 1, cap - C[s][nxt]

    def dfs(cur, remaining, perm, dist, risk, rech, bat):
        stats["nodes"] += 1
        if stats["nodes"] % 2000 == 0 and time.perf_counter() > deadline:
            raise _Timeout
        if not remaining:
            st = step(cur, 0, bat)
            if st is not None:
                stats["leaves"] += 1
                archive.add((dist + st[0], risk + st[1], rech + st[2]), perm)
            return
        # ---- cotas inferiores ----
        allowed = remaining | {cur}
        lbD = lbR = lbC = 0.0
        for v in list(remaining) + [0]:
            al = allowed - {v}
            lbD += min_in(inD[v], al)
            lbR += min_in(inR[v], al)
            lbC += min_in(inC[v], al)
        lbQ = rech + max(0, math.ceil((lbC - bat) / cap - 1e-9))
        if archive.is_dominated((dist + lbD, risk + lbR, lbQ)):
            stats["pruned"] += 1
            return
        # ---- ramificación ----
        for v in sorted(remaining, key=lambda v: M[cur][v]):
            st = step(cur, v, bat)
            if st is None:
                continue
            perm.append(v)
            dfs(v, remaining - {v}, perm, dist + st[0], risk + st[1], rech + st[2], st[3])
            perm.pop()

    complete = True
    try:
        dfs(0, frozenset(dests), [], 0.0, 0.0, 0, cap)
    except _Timeout:
        complete = False
    return {"algorithm": "exact_bb", "front": archive.front(), "archive": archive,
            "time": time.perf_counter() - t0, "complete": complete, **stats}
