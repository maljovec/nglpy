"""This module will test how the graphs convert their inputs for C++"""

import unittest

import numpy as np

import nglpy


class TestInputs(unittest.TestCase):
    """Class for testing input validation and conversion"""

    def setUp(self):
        self.points = np.random.default_rng(0).uniform(size=(5, 2))

    def test_list_and_array_inputs_match(self):
        """Lists of lists and NumPy arrays build the same graph"""
        from_list = nglpy.EmptyRegionGraph(max_neighbors=3)
        from_list.build(self.points.tolist())
        from_array = nglpy.EmptyRegionGraph(max_neighbors=3)
        from_array.build(np.asfortranarray(self.points.astype(np.float32)))
        self.assertEqual(from_list.full_graph(), from_array.full_graph())

    def test_unique_edges(self):
        """Repeated undirected edges keep their first occurrence"""
        edges = np.array([[0, 1], [2, 1], [1, 0], [1, 2], [3, 3], [3, 3]])
        unique = nglpy.utils.unique_edges(edges)
        self.assertEqual(unique.tolist(), [[0, 1], [2, 1], [3, 3]])
        self.assertEqual(unique.dtype, np.int64)

    def test_prebuilt_without_edges(self):
        """A prebuilt graph with no edges prunes nothing from the complete
        graph, as before
        """
        graph = nglpy.PrebuiltGraph(edges=[])
        graph.build(self.points[:4])
        expected = {i: tuple(j for j in range(4) if j != i) for i in range(4)}
        self.assertEqual(graph.full_graph(), expected)

    def test_out_of_range_edge(self):
        """Edges that do not index into X are rejected"""
        graph = nglpy.PrebuiltGraph(edges=[(0, 1), (1, 5)])
        with self.assertRaises(IndexError):
            graph.build(self.points)

    def test_bad_shape(self):
        """X must be a two-dimensional matrix"""
        graph = nglpy.EmptyRegionGraph()
        with self.assertRaises(ValueError):
            graph.build(np.zeros((2, 2, 2)))


if __name__ == "__main__":
    unittest.main()
