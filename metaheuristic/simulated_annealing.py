"""Recocido simulado multiobjetivo (MOSA) con archivo de Pareto.

Esquema:
  - Se generan K vectores de pesos: los 3 extremos del símplex más K-3
    aleatorios (Dirichlet(1,1,1)), distintos en cada réplica (semilla).
  - Para cada peso w se lanza un recocido simulado sobre la permutación de
    destinos minimizando la suma ponderada normalizada de f(perm), donde f
    se calcula con la política de recarga real (no un *proxy*).
  - Vecindarios: 2-opt (inversión de tramo), intercambio de dos destinos y
    Or-opt (mover un bloque de 1-3 destinos).
  - Aceptación de Metropolis: exp(-Δ/T); enfriamiento geométrico desde T0
    (calibrada para aceptar ~50 % de los empeoramientos al principio) hasta
    T0·1e-3.
  - Toda solución factible aceptada se ofrece al archivo de Pareto, que se
    trunca con la distancia de *crowding* de NSGA-II si supera `max_archive`.
  - Cada recocido arranca de la mejor solución del archivo para ese peso
    (o de una permutación aleatoria en el primero).

Coste: O(K · iters · N) evaluaciones elementales. Es estocástico: la
robustez se mide repitiendo con 5 semillas.
"""
from __future__ import annotations

import math
import random
import time

from common.pareto import ParetoArchive
from common.problem import Problem
from common.scalar import scalar_value, scales


def _neighbour(rng: random.Random, perm):
    n = len(perm)
    p = perm[:]
    r = rng.random()
    i, j = sorted(rng.sample(range(n), 2))
    if r < 0.45:                      # 2-opt
        p[i:j + 1] = p[i:j + 1][::-1]
    elif r < 0.7:                     # swap
        p[i], p[j] = p[j], p[i]
    else:                             # or-opt
        L = rng.randint(1, min(3, n - 1))
        i = rng.randrange(0, n - L + 1)
        block = p[i:i + L]
        del p[i:i + L]
        k = rng.randrange(0, len(p) + 1)
        p[k:k] = block
    return p


def _weights(rng: random.Random, K: int):
    ws = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    while len(ws) < K:
        g = [rng.gammavariate(1.0, 1.0) for _ in range(3)]
        s = sum(g)
        ws.append(tuple(x / s for x in g))
    # un pequeño peso en todos evita soluciones débilmente dominadas
    return [tuple(0.95 * x + 0.05 / 3 for x in w) for w in ws]


def solve(prob: Problem, seed: int = 0, K: int = 12, iters: int | None = None,
          max_archive: int = 60, **_) -> dict:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    sc = scales(prob)
    n = prob.n_dest
    iters = iters or (4000 + 300 * n)
    archive = ParetoArchive(max_size=max_archive)
    evals = 0

    def cost(perm, w):
        nonlocal evals
        evals += 1
        f = prob.evaluate(perm)
        if f is None:
            return math.inf, None
        return scalar_value(f, w, sc), f

    for k, w in enumerate(_weights(rng, K)):
        if archive.items:   # arranque desde la mejor solución conocida para w
            perm = list(min(archive.items.items(), key=lambda it: scalar_value(it[0], w, sc))[1])
        else:
            perm = prob.destinations[:]
            rng.shuffle(perm)
        c, f = cost(perm, w)
        tries = 0
        while f is None and tries < 200:          # busca un inicio factible
            rng.shuffle(perm)
            c, f = cost(perm, w)
            tries += 1
        if f is None:
            continue
        archive.add(f, perm)
        # calibración de T0 (aceptar ~50 % de los empeoramientos)
        deltas = []
        for _ in range(40):
            c2, _f = cost(_neighbour(rng, perm), w)
            if c < c2 < math.inf:
                deltas.append(c2 - c)
        T = (sum(deltas) / len(deltas) / math.log(2)) if deltas else 1e-3
        alpha = (1e-3) ** (1.0 / iters)
        best_c, best_p = c, perm
        for _ in range(iters):
            cand = _neighbour(rng, perm)
            c2, f2 = cost(cand, w)
            if f2 is None:
                T *= alpha
                continue
            d = c2 - c
            if d <= 0 or rng.random() < math.exp(-d / T):
                perm, c = cand, c2
                archive.add(f2, cand)
                if c < best_c:
                    best_c, best_p = c, cand
            T *= alpha
    return {"algorithm": "metaheuristic", "front": archive.front(), "archive": archive,
            "time": time.perf_counter() - t0, "evaluations": evals, "complete": True}
