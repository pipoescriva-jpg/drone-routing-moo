"""Juego de pruebas (CE2). Ejecutar con:  python -m unittest discover tests"""
import itertools
import os
import unittest

from common import geometry as geo
from common.pareto import ParetoArchive, dominates, hypervolume, nondominated
from common.problem import build_problem, load_problem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestGeometry(unittest.TestCase):
    def test_segments_cross(self):
        self.assertTrue(geo.segments_intersect((0, 0), (2, 2), (0, 2), (2, 0)))

    def test_segments_parallel(self):
        self.assertFalse(geo.segments_intersect((0, 0), (2, 0), (0, 1), (2, 1)))

    def test_segments_collinear_overlap(self):
        self.assertTrue(geo.segments_intersect((0, 0), (2, 0), (1, 0), (3, 0)))

    def test_segments_touch_endpoint(self):
        self.assertTrue(geo.segments_intersect((0, 0), (1, 1), (1, 1), (2, 0)))

    def test_point_in_polygon(self):
        sq = [(0, 0), (2, 0), (2, 2), (0, 2)]
        self.assertTrue(geo.point_in_polygon((1, 1), sq))
        self.assertFalse(geo.point_in_polygon((3, 1), sq))

    def test_segment_inside_polygon_detected(self):
        sq = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertTrue(geo.segment_hits_polygon((1, 1), (3, 3), sq))

    def test_chord(self):
        self.assertAlmostEqual(geo.chord_length_in_circle((-5, 0), (5, 0), (0, 0), 1), 2.0)
        self.assertAlmostEqual(geo.chord_length_in_circle((0, 0), (5, 0), (0, 0), 1), 1.0)

    def test_hull(self):
        pts = [(0, 0), (1, 1), (2, 0), (2, 2), (0, 2)]
        self.assertEqual(sorted(geo.convex_hull(pts)), [0, 2, 3, 4])


class TestPareto(unittest.TestCase):
    def test_dominance(self):
        self.assertTrue(dominates((1, 1, 1), (1, 2, 1)))
        self.assertFalse(dominates((1, 1, 1), (1, 1, 1)))
        self.assertFalse(dominates((0, 2, 1), (1, 1, 1)))

    def test_archive(self):
        a = ParetoArchive()
        a.add((2, 2, 0), [1])
        a.add((1, 3, 0), [2])
        self.assertFalse(a.add((3, 3, 0), [3]))
        a.add((1, 1, 0), [4])
        self.assertEqual(a.front(), [(1, 1, 0)])

    def test_hypervolume(self):
        self.assertAlmostEqual(hypervolume([(0, 0)], (1, 1)), 1.0)
        self.assertAlmostEqual(hypervolume([(0.5, 0), (0, 0.5)], (1, 1)), 0.75)
        self.assertAlmostEqual(hypervolume([(0, 0, 0)], (1, 1, 1)), 1.0)


def tiny_instance():
    return {"name": "tiny", "hub": [10, 10],
            "destinations": [[4, 10], [16, 10], [10, 4], [10, 16], [5, 5]],
            "stations": [[3, 16], [17, 4]],
            "no_fly": [[[6.5, 8], [8, 8], [8, 12], [6.5, 12]],
                       [[12, 12], [14, 12], [14, 14], [12, 14]],
                       [[12, 6], [14, 6], [14, 7], [12, 7]]],
            "risk_zones": [{"center": [10, 13], "radius": 2, "weight": 3}],
            "battery": {"capacity": 22, "rate": 1.0}, "wind": [0.2, 0.0], "margin": 0.3}


class TestProblem(unittest.TestCase):
    def setUp(self):
        self.prob = build_problem(tiny_instance())

    def test_paths_avoid_no_fly(self):
        for (i, j), path in self.prob.paths.items():
            for a, b in zip(path, path[1:]):
                for poly in self.prob.polygons:
                    self.assertFalse(geo.segment_hits_polygon(a, b, poly), (i, j))

    def test_detour_longer_than_direct(self):
        # el hub (10,10) y el destino (4,10) están separados por un no-fly
        self.assertGreater(self.prob.D[0][1], 6.0)

    def test_wind_makes_graph_directed(self):
        self.assertNotAlmostEqual(self.prob.C[1][2], self.prob.C[2][1])

    def test_battery_feasibility(self):
        f, route = self.prob.evaluate(self.prob.destinations, with_route=True)
        # se recorre la ruta real y la batería nunca baja de 0
        bat = self.prob.capacity
        for k, (a, b) in enumerate(zip(route, route[1:])):
            if k > 0 and a in self.prob.refuel:   # parada de recarga
                bat = self.prob.capacity
            bat -= self.prob.C[a][b]
            self.assertGreaterEqual(bat, -1e-6)
        self.assertEqual(f[2], sum(1 for v in route[1:-1] if v in self.prob.refuel))

    def test_bb_matches_brute_force(self):
        from exact_bb.branch_and_bound import solve
        pts = [self.prob.evaluate(p) for p in itertools.permutations(self.prob.destinations)]
        brute = sorted({tuple(round(x, 6) for x in f) for f in nondominated([f for f in pts if f])})
        bb = solve(self.prob, time_limit=60, warm_start=False)
        self.assertTrue(bb["complete"])
        self.assertEqual(sorted(bb["front"]), brute)

    def test_heuristics_return_feasible(self):
        from geo_heuristic.heuristic import solve as g
        from metaheuristic.simulated_annealing import solve as s
        for res in (g(self.prob), s(self.prob, seed=1, iters=500)):
            self.assertTrue(res["front"])
            for f, perm in res["archive"].items.items():
                self.assertEqual(sorted(perm), self.prob.destinations)


class TestExactOnGenerated(unittest.TestCase):
    def test_bb_equals_brute_force_n7(self):
        """B&B (con poda) == enumeración exhaustiva de las 7! permutaciones."""
        from exact_bb.branch_and_bound import solve
        from instances.generate import generate
        for seed in (1, 2):
            prob = build_problem(generate(7, seed))
            pts = [prob.evaluate(p) for p in itertools.permutations(prob.destinations)]
            brute = sorted({tuple(round(x, 6) for x in f) for f in nondominated([f for f in pts if f])})
            self.assertEqual(sorted(solve(prob, time_limit=120)["front"]), brute)


class TestInstances(unittest.TestCase):
    def test_instances_load(self):
        for n in (10, 15, 20, 25):
            p = load_problem(os.path.join(ROOT, "instances", f"n{n}.json"))
            self.assertEqual(p.n_dest, n)
            self.assertGreaterEqual(len(p.polygons), 3)


if __name__ == "__main__":
    unittest.main()
