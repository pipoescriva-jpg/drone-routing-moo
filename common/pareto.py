"""Herramientas de optimización multiobjetivo.

- Dominancia de Pareto y archivo de soluciones no dominadas.
- Ordenación rápida no dominada y distancia de *crowding* (NSGA-II, Deb 2002),
  usadas para truncar el archivo cuando crece demasiado.
- Métricas de calidad: hipervolumen (exacto en 3D por cortes) y diversidad.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

Vec = Tuple[float, ...]


def dominates(a: Vec, b: Vec) -> bool:
    """a domina a b (minimización): a <= b en todo y < en alguno."""
    better = False
    for x, y in zip(a, b):
        if x > y + 1e-9:
            return False
        if x < y - 1e-9:
            better = True
    return better


def weakly_dominates(a: Vec, b: Vec) -> bool:
    return all(x <= y + 1e-9 for x, y in zip(a, b))


class ParetoArchive:
    """Archivo de soluciones no dominadas {objetivos: permutación}."""

    def __init__(self, max_size: int | None = None):
        self.items: Dict[Vec, Tuple[int, ...]] = {}
        self.max_size = max_size

    def add(self, f: Vec, perm: Sequence[int]) -> bool:
        """Inserta si no está dominada. Devuelve True si entra en el archivo."""
        f = tuple(round(x, 6) for x in f)
        if f in self.items:
            return False
        for g in self.items:
            if weakly_dominates(g, f):
                return False
        for g in [g for g in self.items if dominates(f, g)]:
            del self.items[g]
        self.items[f] = tuple(perm)
        if self.max_size and len(self.items) > self.max_size:
            self._truncate()
        return True

    def is_dominated(self, lb: Vec) -> bool:
        """¿Alguna solución del archivo domina débilmente el vector `lb`?"""
        for g in self.items:
            if weakly_dominates(g, lb):
                return True
        return False

    def _truncate(self) -> None:
        """Elimina la solución con menor distancia de crowding (NSGA-II)."""
        keys = list(self.items)
        cd = crowding_distance(keys)
        worst = min(range(len(keys)), key=lambda i: cd[i])
        del self.items[keys[worst]]

    def front(self) -> List[Vec]:
        return sorted(self.items)

    def __len__(self) -> int:
        return len(self.items)


def fast_non_dominated_sort(points: Sequence[Vec]) -> List[List[int]]:
    """Frentes F1, F2, ... de NSGA-II en O(M N^2)."""
    n = len(points)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(points[p], points[q]):
                S[p].append(q)
            elif dominates(points[q], points[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(points: Sequence[Vec]) -> List[float]:
    """Distancia de crowding de NSGA-II (extremos = infinito)."""
    n = len(points)
    if n <= 2:
        return [math.inf] * n
    m = len(points[0])
    cd = [0.0] * n
    for k in range(m):
        order = sorted(range(n), key=lambda i: points[i][k])
        lo, hi = points[order[0]][k], points[order[-1]][k]
        cd[order[0]] = cd[order[-1]] = math.inf
        if hi - lo < 1e-12:
            continue
        for a in range(1, n - 1):
            cd[order[a]] += (points[order[a + 1]][k] - points[order[a - 1]][k]) / (hi - lo)
    return cd


def nondominated(points: Sequence[Vec]) -> List[Vec]:
    pts = list(dict.fromkeys(tuple(p) for p in points))
    return [p for p in pts if not any(dominates(q, p) for q in pts if q != p)]


# ---------------------------------------------------------------------- #
# Métricas
# ---------------------------------------------------------------------- #
def normalize(front: Sequence[Vec], ideal: Vec, nadir: Vec) -> List[Vec]:
    out = []
    for p in front:
        out.append(tuple((x - lo) / (hi - lo) if hi - lo > 1e-12 else 0.0
                         for x, lo, hi in zip(p, ideal, nadir)))
    return out


def hv2d(points: Sequence[Tuple[float, float]], ref: Tuple[float, float]) -> float:
    pts = sorted(p for p in points if p[0] < ref[0] and p[1] < ref[1])
    area, best_y = 0.0, ref[1]
    for x, y in pts:
        if y < best_y:
            area += (ref[0] - x) * (best_y - y)
            best_y = y
    return area


def hypervolume(front: Sequence[Vec], ref: Vec) -> float:
    """Hipervolumen exacto en 2D o 3D (3D por cortes sobre el 3er objetivo).

    En este problema el 3er objetivo (nº recargas) es entero, así que el
    barrido por cortes es exacto y muy barato.
    """
    pts = [p for p in front if all(x < r for x, r in zip(p, ref))]
    if not pts:
        return 0.0
    if len(ref) == 2:
        return hv2d(pts, ref)
    zs = sorted(set(p[2] for p in pts))
    vol = 0.0
    for i, z in enumerate(zs):
        z_next = zs[i + 1] if i + 1 < len(zs) else ref[2]
        slab = [(p[0], p[1]) for p in pts if p[2] <= z]
        vol += hv2d(slab, (ref[0], ref[1])) * (z_next - z)
    return vol


def mean_pairwise_distance(front: Sequence[Vec]) -> float:
    """Diversidad: distancia euclídea media entre pares de soluciones."""
    if len(front) < 2:
        return 0.0
    ds = [math.dist(a, b) for a, b in combinations(front, 2)]
    return sum(ds) / len(ds)


def spacing(front: Sequence[Vec]) -> float:
    """Métrica de Schott: desviación de la distancia al vecino más cercano."""
    n = len(front)
    if n < 2:
        return 0.0
    d = [min(sum(abs(x - y) for x, y in zip(front[i], front[j]))
             for j in range(n) if j != i) for i in range(n)]
    m = sum(d) / n
    return math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
