"""Reference oracle: Floyd-Warshall followed by enumeration of all group choices."""
from itertools import product
from math import inf
import random
import unittest
from sptp import Graph

METHODS = ("stage", "global", "layered", "multiheap")


def oracle(n, edges, s, t, groups):
    d = [[0 if i == j else inf for j in range(n)] for i in range(n)]
    for u, v, w in edges:
        d[u][v] = min(d[u][v], w)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    def cost(picks):
        route = (s,) + picks + (t,)
        return sum(d[u][v] for u, v in zip(route, route[1:]))
    return min(map(cost, product(*groups)))


def check_walk(n, edges, s, t, groups, result):
    if result.cost == inf:
        assert result.path == ()
        return
    walk = result.path
    assert walk[0] == s and walk[-1] == t
    weights = {}
    for u, v, w in edges:
        weights[u, v] = min(weights.get((u, v), inf), w)
    assert sum(weights[u, v] for u, v in zip(walk, walk[1:])) == result.cost
    i = 0
    for v in walk:
        while i < len(groups) and v in groups[i]:
            i += 1
    assert i == len(groups)


class Tests(unittest.TestCase):
    def case(self, n, edges, s, t, groups):
        graph = Graph(n, edges)
        optimum = oracle(n, edges, s, t, groups)
        for method in METHODS:
            result = graph.solve(s, t, groups, method)
            self.assertEqual(result.cost, optimum, (method, edges, groups))
            check_walk(n, edges, s, t, groups, result)

    def test_discovery_is_not_finalization(self):
        self.case(4, [(0, 1, 10), (0, 2, 1), (2, 1, 1), (1, 3, 1)], 0, 3, [[1]])

    def test_disconnected_candidates(self):
        self.case(4, [(0, 1, 1), (1, 3, 1)], 0, 3, [[1, 2]])
        self.case(4, [(0, 3, 1)], 0, 3, [[1, 2]])

    def test_zero_cost_and_revisits(self):
        self.case(3, [(0, 1, 0), (1, 0, 0), (0, 2, 1)], 0, 2, [[1], [0]])
        self.case(1, [], 0, 0, [])
        self.case(2, [(0, 1, 0)], 0, 1, [[0], [1], [1]])

    def test_parallel_and_invalid_inputs(self):
        self.case(2, [(0, 1, 3), (0, 1, 5)], 0, 1, [])
        for w in (-1, inf, float("nan")):
            with self.assertRaises(ValueError):
                Graph(2, [(0, 1, w)])
        for groups in ([[]], [[-1]], [[2]]):
            with self.assertRaises(ValueError):
                Graph(2, []).solve(0, 1, groups)

    def test_random(self):
        rng = random.Random(4321)
        for _ in range(1000):
            n = rng.randrange(2, 9)
            vertices = range(n)
            edges = [(i, j, rng.randrange(6)) for i in vertices for j in vertices
                     if rng.random() < 0.27]
            groups = [rng.sample(vertices, rng.randint(1, min(n, 3)))
                      for _ in range(rng.randrange(5))]
            self.case(n, edges, rng.randrange(n), rng.randrange(n), groups)


if __name__ == "__main__":
    unittest.main()
