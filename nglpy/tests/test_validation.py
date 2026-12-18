"""Checks that the graphs reject inputs they can't build a meaningful graph from,
instead of silently building something wrong"""

import numpy as np
import pytest

import nglpy

X = np.random.default_rng(0).uniform(size=(8, 2))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("max_neighbors", [-1, 3], ids=["every-point", "knn"])
def test_points_must_be_finite(bad, max_neighbors):
    points = X.copy()
    points[2, 0] = bad
    graph = nglpy.EmptyRegionGraph(max_neighbors=max_neighbors)
    with pytest.raises(ValueError, match="NaN or infinite"):
        graph.build(points)


def test_points_must_be_a_matrix():
    with pytest.raises(ValueError, match="two-dimensional"):
        nglpy.EmptyRegionGraph().build(np.zeros((2, 0, 3)))


@pytest.mark.parametrize(
    "points, dimensions",
    [([], 0), (np.zeros((0, 3)), 3)],
    ids=["empty-list", "no-rows"],
)
def test_empty_points_keep_their_dimensions(points, dimensions):
    graph = nglpy.EmptyRegionGraph()
    graph.build(points)
    assert graph.size() == 0
    assert graph.dimension() == dimensions


@pytest.mark.parametrize("beta", [0, -1, np.nan, np.inf])
def test_beta_must_be_positive_and_finite(beta):
    with pytest.raises(ValueError, match="beta must be a positive, finite number"):
        nglpy.EmptyRegionGraph(beta=beta)


def test_prebuilt_graph_needs_edges():
    with pytest.raises(ValueError, match="pass edges=\\[\\]"):
        nglpy.PrebuiltGraph().build(X)


@pytest.mark.parametrize(
    "edges, message",
    [
        ([[0, 1, 2], [1, 2, 3]], "must be an \\(E, 2\\) array"),
        ([0, 1, 2, 3], "must be an \\(E, 2\\) array"),
        ([[0, 1.7]], "must hold integer indices"),
        ([[True, False]], "must hold integer indices"),
    ],
    ids=["three-columns", "flat", "float", "bool"],
)
def test_prebuilt_edges_must_be_integer_pairs(edges, message):
    graph = nglpy.PrebuiltGraph(edges=edges)
    with pytest.raises(ValueError, match=message):
        graph.build(X)


@pytest.mark.parametrize(
    "edges",
    [[], [(0, 1), (1, 2)], np.array([[0, 1], [1, 2]], dtype=np.int32)],
    ids=["empty", "list-of-pairs", "int32-array"],
)
def test_prebuilt_edges_accepted(edges):
    graph = nglpy.PrebuiltGraph(edges=edges)
    graph.build(X)
    assert len(graph.edges()) == len(edges)
