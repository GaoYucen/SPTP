from pathlib import Path
import tempfile
import unittest
from benchmark import METHODS, road_queries, run, synthetic


class InputTests(unittest.TestCase):
    def test_links(self):
        with tempfile.TemporaryDirectory() as folder:
            roads = Path(folder, "roads.txt")
            orders = Path(folder, "orders.txt")
            roads.write_text("11,12 90 91 A 4\n13 91 92 B 3\n14 92 90 C 2\n")
            orders.write_text("a\tb\t12;13;14\n")
            g, cases = road_queries(roads, orders, 1, 1234)
            self.assertEqual(cases, [(0, 3, [[1, 2], [2, 0]])])
            result = next(run(g, cases, verify=True, methods=METHODS + ("explicit",)))
            self.assertEqual(result["cost"], 7)

    def test_generated_queries(self):
        g, cases = synthetic(40, 4, 5, 8, 4321)
        self.assertEqual(len(list(run(g, cases, verify=True))), 8)
        with self.assertRaises(ValueError):
            synthetic(10, 6, 5, 1, 4321)
