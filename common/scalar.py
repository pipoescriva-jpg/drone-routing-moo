"""Escalarización de objetivos (suma ponderada normalizada).

Los tres objetivos tienen escalas muy distintas (km, unidades de riesgo,
nº entero de recargas), así que antes de ponderarlos se dividen por una
escala típica de la instancia.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from .problem import Problem


def simplex_weights(h: int, m: int = 3) -> List[Tuple[float, ...]]:
    """Retícula uniforme de pesos en el símplex (Das & Dennis)."""
    out = []
    if m == 3:
        for i in range(h + 1):
            for j in range(h + 1 - i):
                out.append((i / h, j / h, (h - i - j) / h))
    else:
        for i in range(h + 1):
            out.append((i / h, (h - i) / h))
    return out


def scales(prob: Problem) -> Tuple[float, float, float]:
    """Escala típica de cada objetivo para una ruta completa."""
    n = len(prob.points)
    k = prob.n_dest + 1
    avg = lambda M: sum(M[i][j] for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    sD = avg(prob.D) * k * 0.5
    sR = max(avg(prob.R) * k * 0.5, 1e-6)
    sQ = max(avg(prob.C) * k * 0.5 / prob.capacity, 1.0)
    return sD, sR, sQ


def scalar_matrix(prob: Problem, w: Sequence[float], sc=None) -> List[List[float]]:
    """Matriz de costes de arco escalarizada.

    Las recargas no son un coste de arco, así que se usan como *proxy* el
    consumo relativo C/capacidad (cuanta más batería gasta un arco, más
    probable es que obligue a recargar).
    """
    sD, sR, sQ = sc or scales(prob)
    n = len(prob.points)
    cap = prob.capacity
    return [[w[0] * prob.D[i][j] / sD + w[1] * prob.R[i][j] / sR +
             w[2] * prob.C[i][j] / cap / sQ for j in range(n)] for i in range(n)]


def scalar_value(f, w, sc) -> float:
    return w[0] * f[0] / sc[0] + w[1] * f[1] / sc[1] + w[2] * f[2] / sc[2]
