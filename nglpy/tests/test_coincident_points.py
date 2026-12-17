"""Checks edges between points at the same coordinates"""

import numpy as np

import nglpy

# Points 0 and 1 coincide
X = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])


def test_prebuilt_graph_keeps_edges_between_coincident_points():
    graph = nglpy.PrebuiltGraph(edges=[(0, 1), (1, 2)])
    graph.build(X)
    assert graph.edges().tolist() == [[0, 1], [1, 2]]


def test_empty_region_graph_never_connects_coincident_points():
    for relaxed in (False, True):
        graph = nglpy.EmptyRegionGraph(relaxed=relaxed)
        graph.build(X)
        assert [0, 1] not in graph.edges().tolist()
