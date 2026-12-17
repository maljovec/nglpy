"""This module will test the NumPy edge array returned by the graphs"""

import numpy as np
import pytest

import nglpy


@pytest.fixture
def points():
    return np.random.default_rng(0).uniform(size=(200, 3))


def expected_edges(graph):
    """Edges from full_graph, each undirected edge once, sorted."""
    pairs = {(min(i, j), max(i, j)) for i, js in graph.full_graph().items() for j in js}
    return sorted(pairs)


def check_edges(graph):
    edges = graph.edges()
    assert edges.dtype == np.int64
    assert edges.ndim == 2
    assert edges.shape[1] == 2
    assert edges.flags.c_contiguous
    assert [tuple(edge) for edge in edges.tolist()] == expected_edges(graph)


@pytest.mark.parametrize("max_neighbors", [-1, 10], ids=["k-1", "k10"])
@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
def test_empty_region_graph(points, relaxed, max_neighbors):
    """edges() matches full_graph() for strict and relaxed graphs"""
    graph = nglpy.EmptyRegionGraph(max_neighbors=max_neighbors, relaxed=relaxed)
    graph.build(points)
    check_edges(graph)
    assert len(graph.edges()) > 0


def test_prebuilt_graph(points):
    """edges() matches full_graph() and drops repeated input edges"""
    graph = nglpy.PrebuiltGraph(edges=[(0, 1), (1, 2), (2, 1), (4, 1), (2, 3)])
    graph.build(points[:5])
    check_edges(graph)
    assert graph.edges().tolist() == [[0, 1], [1, 2], [1, 4], [2, 3]]


def test_empty():
    """An empty graph has an empty (0, 2) edge array"""
    graph = nglpy.EmptyRegionGraph(max_neighbors=4)
    graph.build([])
    assert graph.edges().shape == (0, 2)
