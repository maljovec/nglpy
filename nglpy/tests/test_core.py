"""This module will test that the standalone pruning core builds exactly the
same graphs as nglGraph, which it is meant to replace
"""

import itertools
import unittest

import numpy as np

import nglpy
from nglpy import utils
from nglpy._ngl import _prune


def candidates(X, max_neighbors):
    """Returns the candidate edges EmptyRegionGraph.build prunes"""
    if max_neighbors <= 0 or max_neighbors >= len(X) - 1:
        return utils.as_edges([])
    return utils.knn_edges(X, max_neighbors)


def datasets(rng, count, dimensions):
    """Yields uniform points plus two degenerate variants: points on a coarse
    grid (ties and points exactly on region boundaries) and points that all
    have a duplicate (zero-length edges)"""
    X = rng.uniform(size=(count, dimensions))
    yield "uniform", X
    yield "grid", np.floor(X * 4)
    half = count // 2
    yield "duplicates", np.vstack((X[:half], X[:half]))


class TestCore(unittest.TestCase):
    def test_empty_region_graphs(self):
        rng = np.random.default_rng(0)
        for count, dimensions in itertools.product((40, 150), (1, 2, 3, 5)):
            for name, X in datasets(rng, count, dimensions):
                for k, relaxed, beta in itertools.product(
                    (4, 15, -1, 1000), (False, True), (0.3, 0.8, 1.0, 1.5, 2.0)
                ):
                    with self.subTest(
                        data=name,
                        count=count,
                        dimensions=dimensions,
                        k=k,
                        relaxed=relaxed,
                        beta=beta,
                    ):
                        graph = nglpy.EmptyRegionGraph(
                            max_neighbors=k, relaxed=relaxed, beta=beta
                        )
                        graph.build(X)
                        mode = "relaxed beta skeleton" if relaxed else "beta skeleton"
                        actual = _prune(X, candidates(X, k), mode, beta)
                        np.testing.assert_array_equal(actual, graph.edges())

    def test_prebuilt_graphs(self):
        rng = np.random.default_rng(1)
        for name, X in datasets(rng, 60, 3):
            # Repeats, both orientations, and a self loop
            edges = rng.integers(0, len(X), size=(300, 2))
            edges[0] = (5, 5)
            for given in (edges, edges[:0]):
                with self.subTest(data=name, edges=len(given)):
                    graph = nglpy.PrebuiltGraph(given)
                    graph.build(X)
                    actual = _prune(
                        X,
                        utils.unique_edges(utils.as_edges(given)),
                        "none",
                        0.0,
                    )
                    np.testing.assert_array_equal(actual, graph.edges())

    def test_rejects_bad_input(self):
        X = np.zeros((3, 2))
        with self.assertRaises(IndexError):
            _prune(X, utils.as_edges([(0, 3)]), "beta skeleton", 1.0)
        with self.assertRaises(ValueError):
            _prune(X, utils.as_edges([(0, 1)]), "diamond graph", 1.0)


if __name__ == "__main__":
    unittest.main()
