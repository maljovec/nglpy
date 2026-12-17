"""This module will test how the graphs convert their inputs for C++"""

import numpy as np
import pytest

import nglpy
from nglpy import utils


@pytest.fixture
def points():
    return np.random.default_rng(0).uniform(size=(5, 2))


def test_list_and_array_inputs_match(points):
    """Lists of lists and NumPy arrays build the same graph"""
    from_list = nglpy.EmptyRegionGraph(max_neighbors=3)
    from_list.build(points.tolist())
    from_array = nglpy.EmptyRegionGraph(max_neighbors=3)
    from_array.build(np.asfortranarray(points.astype(np.float32)))
    assert from_list.full_graph() == from_array.full_graph()


def test_unique_edges():
    """Repeated undirected edges keep their first occurrence"""
    edges = np.array([[0, 1], [2, 1], [1, 0], [1, 2], [3, 3], [3, 3]])
    unique = utils.unique_edges(edges)
    assert unique.tolist() == [[0, 1], [2, 1], [3, 3]]
    assert unique.dtype == np.int64


def test_prebuilt_without_edges(points):
    """A prebuilt graph with no edges has no edges, not the complete
    graph
    """
    graph = nglpy.PrebuiltGraph(edges=[])
    graph.build(points[:4])
    assert len(graph.edges()) == 0
    assert graph.full_graph() == {i: () for i in range(4)}


def test_out_of_range_edge(points):
    """Edges that do not index into X are rejected"""
    graph = nglpy.PrebuiltGraph(edges=[(0, 1), (1, 5)])
    with pytest.raises(IndexError):
        graph.build(points)


def test_bad_shape():
    """X must be a two-dimensional matrix"""
    graph = nglpy.EmptyRegionGraph()
    with pytest.raises(ValueError):
        graph.build(np.zeros((2, 2, 2)))
