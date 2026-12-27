import random
import unittest
from sptp import Graph
from paper import distance
from test_sptp import oracle


class CostTests(unittest.TestCase):
    def test_cost_variants(self):
        rng = random.Random(1234)
        for _ in range(1000):
            n = rng.randint(2, 8)
            edges = [(i, j, rng.randint(0, 9)) for i in range(n) for j in range(n)
                     if rng.random() < 0.32]
            groups = [rng.sample(range(n), rng.randint(1, min(n, 3)))
                      for _ in range(rng.randint(0, 4))]
            g = Graph(n, edges)
            val = oracle(n, edges, 0, n - 1, groups)
            for name in ("stage", "global", "dfts", "first_hit", "explicit", "dfts_dense"):
                self.assertEqual(distance(g, 0, n - 1, groups, name), val,
                                 (name, edges, groups))
