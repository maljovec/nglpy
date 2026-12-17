"""This module will test how max_neighbors limits the candidate edges of an
EmptyRegionGraph
"""

import numpy as np
import pytest
import sklearn.neighbors

import nglpy


def build(X, **kwargs):
    graph = nglpy.EmptyRegionGraph(**kwargs)
    graph.build(X)
    return graph.edges()


def test_default_tests_every_pair():
    # Points 1 and 2 are each other's farthest point, and the Gabriel
    # circle on (1, 2) is empty
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.4, 2.0]])
    np.testing.assert_array_equal(build(X), [[0, 1], [0, 2], [1, 2]])


@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
def test_default_matches_every_point_as_a_neighbor(relaxed):
    X = np.random.default_rng(0).uniform(size=(200, 3))
    np.testing.assert_array_equal(
        build(X, relaxed=relaxed),
        build(X, relaxed=relaxed, max_neighbors=len(X)),
    )


def test_neighbors_exclude_the_point_itself():
    # With one neighbor per point, the candidates are the nearest
    # neighbor pairs, all of which belong to the Gabriel graph
    X = np.random.default_rng(1).uniform(size=(200, 2))
    nearest = sklearn.neighbors.NearestNeighbors(n_neighbors=2).fit(X)
    neighbor = nearest.kneighbors(X, return_distance=False)[:, 1]
    pairs = np.sort(np.column_stack((np.arange(len(X)), neighbor)), axis=1)
    expected = np.unique(pairs, axis=0)
    np.testing.assert_array_equal(build(X, max_neighbors=1), expected)


def test_build_leaves_max_neighbors_unchanged():
    X = np.random.default_rng(2).uniform(size=(100, 2))
    graph = nglpy.EmptyRegionGraph()
    graph.build(X[:5])
    graph.build(X)
    assert graph.max_neighbors == -1
    np.testing.assert_array_equal(graph.edges(), build(X))
