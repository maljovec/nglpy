"""This module will test that the standalone pruning core builds exactly the
same graphs as nglGraph, which it is meant to replace
"""

import numpy as np
import pytest

import nglpy
from nglpy import utils
from nglpy._ngl import _prune


def candidates(X, max_neighbors):
    """Returns the candidate edges EmptyRegionGraph.build prunes"""
    if max_neighbors <= 0 or max_neighbors >= len(X) - 1:
        return utils.as_edges([])
    return utils.knn_edges(X, max_neighbors)


def make_points(kind, count, dimensions, seed=0):
    """Returns uniform points or one of two degenerate variants: points on a
    coarse grid (ties and points exactly on region boundaries), or points
    that all have a duplicate (zero-length edges)"""
    X = np.random.default_rng([seed, count, dimensions]).uniform(
        size=(count, dimensions)
    )
    if kind == "grid":
        return np.floor(X * 4)
    if kind == "duplicates":
        half = count // 2
        return np.vstack((X[:half], X[:half]))
    return X


KINDS = ["uniform", "grid", "duplicates"]


@pytest.mark.parametrize("beta", [0.3, 0.8, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
@pytest.mark.parametrize("max_neighbors", [4, 15, -1, 1000])
@pytest.mark.parametrize("dimensions", [1, 2, 3, 5])
@pytest.mark.parametrize("count", [40, 150])
@pytest.mark.parametrize("kind", KINDS)
def test_empty_region_graph(kind, count, dimensions, max_neighbors, relaxed, beta):
    X = make_points(kind, count, dimensions)
    graph = nglpy.EmptyRegionGraph(
        max_neighbors=max_neighbors, relaxed=relaxed, beta=beta
    )
    graph.build(X)
    mode = "relaxed beta skeleton" if relaxed else "beta skeleton"
    actual = _prune(X, candidates(X, max_neighbors), mode, beta)
    np.testing.assert_array_equal(actual, graph.edges())


@pytest.mark.parametrize("empty", [False, True], ids=["edges", "no-edges"])
@pytest.mark.parametrize("kind", KINDS)
def test_prebuilt_graph(kind, empty):
    X = make_points(kind, 60, 3, seed=1)
    # Repeats, both orientations, and a self loop
    edges = np.random.default_rng(1).integers(0, len(X), size=(300, 2))
    edges[0] = (5, 5)
    if empty:
        edges = edges[:0]
    graph = nglpy.PrebuiltGraph(edges)
    graph.build(X)
    actual = _prune(X, utils.unique_edges(utils.as_edges(edges)), "none", 0.0)
    np.testing.assert_array_equal(actual, graph.edges())


def test_rejects_edges_outside_the_points():
    with pytest.raises(IndexError):
        _prune(np.zeros((3, 2)), utils.as_edges([(0, 3)]), "beta skeleton", 1.0)


def test_rejects_unknown_graph_types():
    with pytest.raises(ValueError):
        _prune(np.zeros((3, 2)), utils.as_edges([(0, 1)]), "diamond graph", 1.0)
