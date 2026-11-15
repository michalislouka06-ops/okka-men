"""Representative test cases for mst.py (run: python3 -m unittest -v)."""
import random
import unittest
from mst import (LOCATIONS, EDGES, kruskal, prim, dfs_spanning_tree,
                 all_spanning_trees, is_spanning_tree, total, shortest_path_tree)

V, E = list(LOCATIONS), EDGES


class TestMST(unittest.TestCase):
    def test_1_campus_kruskal_cost(self):
        t = kruskal(V, E)
        self.assertTrue(is_spanning_tree(V, t))
        self.assertEqual(total(t), 49)

    def test_2_prim_equals_kruskal(self):
        k = {frozenset(e[:2]) for e in kruskal(V, E)}
        for root in V:                      # every starting building
            self.assertEqual({frozenset(e[:2]) for e in prim(V, E, root)}, k)

    def test_3_matches_exhaustive_search(self):
        trees = all_spanning_trees(V, E)
        self.assertEqual(len(trees), 1872)
        self.assertEqual(min(total(t) for t in trees), 49)

    def test_4_dfs_tree_valid_not_minimal(self):
        t = dfs_spanning_tree(V, E, "DC")
        self.assertTrue(is_spanning_tree(V, t))
        self.assertEqual(total(t), 58)

    def test_5_disconnected_graph_rejected(self):
        with self.assertRaises(ValueError):
            kruskal(["A", "B", "C"], [("A", "B", 1)])
        with self.assertRaises(ValueError):
            prim(["A", "B", "C"], [("A", "B", 1)], "A")

    def test_6_equal_weights_any_tree_is_minimal(self):
        # K4 with all costs 1: 16 spanning trees, every one costs 3
        v4 = list("ABCD")
        e4 = [(a, b, 1) for i, a in enumerate(v4) for b in v4[i + 1:]]
        self.assertEqual(len(all_spanning_trees(v4, e4)), 16)   # Cayley: 4^(4-2)
        self.assertEqual(total(kruskal(v4, e4)), 3)

    def test_7_tree_input_returns_itself(self):
        path = [("A", "B", 5), ("B", "C", 2), ("C", "D", 9)]
        self.assertEqual(total(kruskal(list("ABCD"), path)), 16)

    def test_8_random_graphs_against_brute_force(self):
        rng = random.Random(221)
        for _ in range(50):
            n = rng.randint(3, 6)
            vs = [str(i) for i in range(n)]
            es = [(vs[i], vs[i + 1], rng.randint(1, 20)) for i in range(n - 1)]  # ensure connected
            for i in range(n):
                for j in range(i + 2, n):
                    if rng.random() < 0.5:
                        es.append((vs[i], vs[j], rng.randint(1, 20)))
            best = min(total(t) for t in all_spanning_trees(vs, es))
            self.assertEqual(total(kruskal(vs, es)), best)
            self.assertEqual(total(prim(vs, es, vs[0])), best)

    def test_9_shortest_path_tree_is_spanning_but_costlier(self):
        spt, _ = shortest_path_tree(V, E, "DC")
        self.assertTrue(is_spanning_tree(V, spt))
        self.assertEqual(total(spt), 75)


if __name__ == "__main__":
    unittest.main()
