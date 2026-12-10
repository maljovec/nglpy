"""This module will test the NumPy edge array returned by the graphs"""

import unittest

import numpy as np

import nglpy


def expected_edges(graph):
    """Edges from full_graph, each undirected edge once, sorted."""
    pairs = {(min(i, j), max(i, j)) for i, js in graph.full_graph().items() for j in js}
    return sorted(pairs)


class TestEdges(unittest.TestCase):
    """Class for testing the edges method"""

    def setUp(self):
        self.points = np.random.default_rng(0).uniform(size=(200, 3))

    def check_edges(self, graph):
        edges = graph.edges()
        self.assertEqual(edges.dtype, np.int64)
        self.assertEqual(edges.ndim, 2)
        self.assertEqual(edges.shape[1], 2)
        self.assertTrue(edges.flags.c_contiguous)
        self.assertEqual(
            [tuple(edge) for edge in edges.tolist()], expected_edges(graph)
        )

    def test_empty_region_graph(self):
        """edges() matches full_graph() for strict and relaxed graphs"""
        for relaxed in (False, True):
            for max_neighbors in (-1, 10):
                with self.subTest(relaxed=relaxed, max_neighbors=max_neighbors):
                    graph = nglpy.EmptyRegionGraph(
                        max_neighbors=max_neighbors, relaxed=relaxed
                    )
                    graph.build(self.points)
                    self.check_edges(graph)
                    self.assertGreater(len(graph.edges()), 0)

    def test_prebuilt_graph(self):
        """edges() matches full_graph() and drops repeated input edges"""
        graph = nglpy.PrebuiltGraph(edges=[(0, 1), (1, 2), (2, 1), (4, 1), (2, 3)])
        graph.build(self.points[:5])
        self.check_edges(graph)
        self.assertEqual(graph.edges().tolist(), [[0, 1], [1, 2], [1, 4], [2, 3]])

    def test_empty(self):
        """An empty graph has an empty (0, 2) edge array"""
        graph = nglpy.EmptyRegionGraph(max_neighbors=4)
        graph.build([])
        self.assertEqual(graph.edges().shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
