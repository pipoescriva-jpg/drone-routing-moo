"""Primitivas de geometría computacional (tema 7).

Contiene los tests clásicos de orientación e intersección de segmentos,
punto-en-polígono, y la construcción del grafo de visibilidad que se usa
para obtener caminos factibles que esquivan las zonas *no-fly*.

Todas las funciones trabajan con tuplas (x, y) de floats.
"""
from __future__ import annotations

import heapq
import math
from typing import List, Sequence, Tuple

Point = Tuple[float, float]
Polygon = Sequence[Point]

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Tests básicos
# --------------------------------------------------------------------------- #
def orientation(p: Point, q: Point, r: Point) -> int:
    """Signo del producto vectorial (q-p) x (r-p).

    Devuelve 1 si el giro p->q->r es antihorario, -1 si es horario y 0 si
    los tres puntos son colineales (con tolerancia EPS).
    """
    val = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if val > EPS:
        return 1
    if val < -EPS:
        return -1
    return 0


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """¿El punto q (colineal con p y r) está dentro del segmento pr?"""
    return (min(p[0], r[0]) - EPS <= q[0] <= max(p[0], r[0]) + EPS and
            min(p[1], r[1]) - EPS <= q[1] <= max(p[1], r[1]) + EPS)


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Test de intersección de dos segmentos cerrados p1p2 y q1q2.

    Implementación estándar basada en orientaciones (Cormen et al., cap. 33),
    incluyendo los casos degenerados colineales.
    """
    o1 = orientation(p1, p2, q1)
    o2 = orientation(p1, p2, q2)
    o3 = orientation(q1, q2, p1)
    o4 = orientation(q1, q2, p2)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(p1, q1, p2):
        return True
    if o2 == 0 and on_segment(p1, q2, p2):
        return True
    if o3 == 0 and on_segment(q1, p1, q2):
        return True
    if o4 == 0 and on_segment(q1, p2, q2):
        return True
    return False


def point_in_polygon(pt: Point, poly: Polygon) -> bool:
    """Ray casting: número de cruces de una semirrecta horizontal (par/impar)."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xint > x:
                inside = not inside
    return inside


def segment_hits_polygon(a: Point, b: Point, poly: Polygon) -> bool:
    """¿El segmento ab invade el polígono `poly` (borde o interior)?

    Se comprueba la intersección con cada lado y, para cubrir el caso de un
    segmento totalmente contenido, si el punto medio cae dentro.
    """
    n = len(poly)
    for i in range(n):
        if segments_intersect(a, b, poly[i], poly[(i + 1) % n]):
            return True
    mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    return point_in_polygon(mid, poly)


def bbox(poly: Polygon) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def segment_is_free(a: Point, b: Point, polys: Sequence[Polygon],
                    boxes: Sequence[Tuple[float, float, float, float]]) -> bool:
    """True si ab no toca ninguna zona no-fly. Usa *bounding boxes* como filtro."""
    minx, maxx = min(a[0], b[0]), max(a[0], b[0])
    miny, maxy = min(a[1], b[1]), max(a[1], b[1])
    for poly, (bx0, by0, bx1, by1) in zip(polys, boxes):
        if maxx < bx0 or minx > bx1 or maxy < by0 or miny > by1:
            continue  # descarte rápido
        if segment_hits_polygon(a, b, poly):
            return False
    return True


def inflate_polygon(poly: Polygon, margin: float) -> List[Point]:
    """Desplaza cada vértice `margin` unidades hacia fuera desde el centroide.

    Los vértices inflados se usan como *waypoints* del grafo de visibilidad:
    así un camino que rodea un obstáculo no roza su frontera.
    """
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    out = []
    for x, y in poly:
        dx, dy = x - cx, y - cy
        d = math.hypot(dx, dy) or 1.0
        out.append((x + margin * dx / d, y + margin * dy / d))
    return out


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# --------------------------------------------------------------------------- #
# Grafo de visibilidad + Dijkstra
# --------------------------------------------------------------------------- #
def visibility_graph(points: Sequence[Point], polys: Sequence[Polygon],
                     margin: float = 0.6):
    """Construye el grafo de visibilidad.

    Nodos: `points` (hub, destinos y estaciones) seguidos de los vértices
    inflados de cada polígono. Arista (i, j) si el segmento no invade
    ninguna zona no-fly. Coste O(V^2 * E_poly).

    Devuelve (nodos, lista de adyacencia {i: [(j, longitud), ...]}).
    """
    boxes = [bbox(p) for p in polys]
    waypoints = [v for poly in polys for v in inflate_polygon(poly, margin)]
    # descarta waypoints que, por concavidad, caen dentro de otro obstáculo
    waypoints = [w for w in waypoints
                 if not any(point_in_polygon(w, p) for p in polys)]
    nodes = list(points) + waypoints
    adj = {i: [] for i in range(len(nodes))}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if segment_is_free(nodes[i], nodes[j], polys, boxes):
                d = dist(nodes[i], nodes[j])
                adj[i].append((j, d))
                adj[j].append((i, d))
    return nodes, adj


def dijkstra(adj, src: int, n: int):
    """Caminos mínimos desde `src`. Devuelve (dist, predecesor)."""
    d = [math.inf] * n
    pred = [-1] * n
    d[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        du, u = heapq.heappop(pq)
        if du > d[u]:
            continue
        for v, w in adj[u]:
            nd = du + w
            if nd < d[v]:
                d[v] = nd
                pred[v] = u
                heapq.heappush(pq, (nd, v))
    return d, pred


def rebuild_path(pred, src: int, dst: int) -> List[int]:
    path = [dst]
    while path[-1] != src:
        p = pred[path[-1]]
        if p < 0:
            return []
        path.append(p)
    return path[::-1]


def chord_length_in_circle(a: Point, b: Point, c: Point, r: float) -> float:
    """Longitud del tramo del segmento ab que queda dentro del círculo (c, r).

    Se resuelve |a + t(b-a) - c|^2 = r^2 y se recorta t a [0, 1].
    """
    dx, dy = b[0] - a[0], b[1] - a[1]
    fx, fy = a[0] - c[0], a[1] - c[1]
    A = dx * dx + dy * dy
    if A < EPS:
        return 0.0
    B = 2 * (fx * dx + fy * dy)
    C = fx * fx + fy * fy - r * r
    disc = B * B - 4 * A * C
    if disc <= 0:
        return 0.0
    s = math.sqrt(disc)
    t1 = max(0.0, (-B - s) / (2 * A))
    t2 = min(1.0, (-B + s) / (2 * A))
    if t2 <= t1:
        return 0.0
    return (t2 - t1) * math.sqrt(A)


def convex_hull(pts: Sequence[Point]) -> List[int]:
    """Envolvente convexa (Andrew monotone chain). Devuelve índices en CCW."""
    idx = sorted(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))
    if len(idx) <= 2:
        return idx

    def build(order):
        h = []
        for i in order:
            while len(h) >= 2 and orientation(pts[h[-2]], pts[h[-1]], pts[i]) <= 0:
                h.pop()
            h.append(i)
        return h

    lower = build(idx)
    upper = build(idx[::-1])
    return lower[:-1] + upper[:-1]
