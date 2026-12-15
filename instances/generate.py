"""Generador reproducible de instancias JSON.

Uso:
    python -m instances.generate                 # genera n10, n15, n20, n25
    python -m instances.generate --n 30 --seed 7 # una instancia concreta

Ciudad cuadrada de 20 x 20 km con el hub en el centro, >= 3 polígonos
no-fly convexos, estaciones de recarga en anillo, zonas sensibles (riesgo)
circulares y un viento constante que hace asimétrico el consumo.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random

from common import geometry as geo

SIZE = 20.0


def _random_convex_polygon(rng, cx, cy, r, k):
    pts = []
    for _ in range(k * 3):
        a = rng.uniform(0, 2 * math.pi)
        rr = r * rng.uniform(0.55, 1.0)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    hull = geo.convex_hull(pts)
    return [pts[i] for i in hull]


def _free(p, polys, others, min_sep, margin=0.8):
    if not (0.5 <= p[0] <= SIZE - 0.5 and 0.5 <= p[1] <= SIZE - 0.5):
        return False
    for poly in polys:
        if geo.point_in_polygon(p, geo.inflate_polygon(poly, margin)):
            return False
    return all(geo.dist(p, q) >= min_sep for q in others)


def generate(n: int, seed: int, n_poly: int | None = None) -> dict:
    rng = random.Random(seed)
    hub = (SIZE / 2, SIZE / 2)
    n_poly = n_poly or (3 + n // 10)

    polys = []
    while len(polys) < n_poly:
        cx, cy = rng.uniform(3, SIZE - 3), rng.uniform(3, SIZE - 3)
        r = rng.uniform(1.4, 2.8)
        if geo.dist((cx, cy), hub) < r + 1.5:
            continue
        if any(geo.dist((cx, cy), tuple(map(lambda v: sum(v) / len(p), zip(*p)))) < r + 3.0
               for p in polys):
            continue
        polys.append(_random_convex_polygon(rng, cx, cy, r, rng.randint(5, 7)))

    placed = [hub]
    stations = []
    n_st = 4 + n // 10
    base = rng.uniform(0, 2 * math.pi)
    while len(stations) < n_st:
        a = base + 2 * math.pi * len(stations) / n_st + rng.uniform(-0.3, 0.3)
        rr = rng.uniform(5.0, 7.5)
        p = (hub[0] + rr * math.cos(a), hub[1] + rr * math.sin(a))
        if _free(p, polys, placed, 1.0):
            stations.append(p)
            placed.append(p)
        else:
            base += 0.07

    dests = []
    while len(dests) < n:
        p = (rng.uniform(0.8, SIZE - 0.8), rng.uniform(0.8, SIZE - 0.8))
        if _free(p, polys, placed, 1.0):
            dests.append(p)
            placed.append(p)

    zones = []
    for _ in range(max(4, n // 3)):
        zones.append({"center": [round(rng.uniform(1, SIZE - 1), 3), round(rng.uniform(1, SIZE - 1), 3)],
                      "radius": round(rng.uniform(1.0, 2.6), 3),
                      "weight": round(rng.uniform(1.0, 5.0), 2),
                      "label": rng.choice(["hospital", "colegio", "parque", "estadio", "residencial"])})

    ang = rng.uniform(0, 2 * math.pi)
    mag = rng.uniform(0.12, 0.25)
    # capacidad: ~40 % de una ruta típica, pero suficiente para ir y volver
    # desde cualquier destino a su punto de recarga más cercano
    refuel = [hub] + stations
    worst = max(min(geo.dist(d, s) for s in refuel) for d in dests)
    tour_est = 0.75 * math.sqrt(n * SIZE * SIZE) + 8
    cap = max(0.40 * tour_est, 2.6 * worst * (1 + mag) + 2.0)

    r3 = lambda p: [round(p[0], 3), round(p[1], 3)]
    return {
        "name": f"n{n}",
        "seed": seed,
        "units": "km",
        "hub": r3(hub),
        "destinations": [r3(p) for p in dests],
        "stations": [r3(p) for p in stations],
        "no_fly": [[r3(v) for v in poly] for poly in polys],
        "risk_zones": zones,
        "battery": {"capacity": round(cap, 2), "rate": 1.0},
        "wind": [round(mag * math.cos(ang), 3), round(mag * math.sin(ang), 3)],
        "margin": 0.4,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, nargs="*", default=[10, 15, 20, 25])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    for i, n in enumerate(args.n):
        inst = generate(n, args.seed + i)
        path = os.path.join(args.out, f"n{n}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(inst, fh, indent=1)
        print(f"-> {path}  ({len(inst['no_fly'])} no-fly, {len(inst['stations'])} estaciones, "
              f"batería {inst['battery']['capacity']} )")


if __name__ == "__main__":
    main()
