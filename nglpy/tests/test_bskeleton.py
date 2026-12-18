"""This module will test the functionality of nglpy.EmptyRegionGraph
when using the beta skeleton graph type

The test points, with the edges between them before pruning:

 3----2
     /
    1
  /  |
0     4

The relaxed version should look like:

 3----2
 |   /
|   1
| /  |
0     4
"""

import pytest

import nglpy

GRAPH = {0: (1,), 1: (0, 2, 4), 2: (1, 3), 3: (2,), 4: (1,)}
RELAXED_GRAPH = {0: (1, 3), 1: (0, 2, 4), 2: (1, 3), 3: (0, 2), 4: (1,)}


@pytest.fixture
def points():
    return [
        [0.360502, 0.535494],
        [0.476489, 0.560185],
        [0.503125, 0.601218],
        [0.462382, 0.666667],
        [0.504702, 0.5],
    ]


@pytest.mark.parametrize(
    "max_neighbors, relaxed, expected_graph",
    [(4, False, GRAPH), (0, True, RELAXED_GRAPH)],
    ids=["strict", "relaxed"],
)
def test_neighbors(points, max_neighbors, relaxed, expected_graph):
    """Tests the neighbors function in both settings, that is where
    an index is supplied and when it is not. This does not use
    an input neighborhood graph, thus NGL must prune the
    complete graph in this case.
    """
    graph_rep = nglpy.EmptyRegionGraph(
        max_neighbors=max_neighbors, beta=1, relaxed=relaxed, p=2.0
    )
    graph_rep.build(points)

    actual = {i: sorted(graph_rep.neighbors(i)) for i in range(len(points))}
    assert actual == {i: list(js) for i, js in expected_graph.items()}
    assert graph_rep.neighbors() == expected_graph


def test_empty():
    """Tests handling of empty data, we just want to make sure nothing
    breaks terribly.
    """
    graph_rep = nglpy.EmptyRegionGraph(max_neighbors=4, beta=1, relaxed=True, p=2.0)
    graph_rep.build([])

    assert graph_rep.neighbors() == {}


def test_rebuild(points):
    """Tests that one graph object can be built on several datasets,
    with each build replacing the previous graph.
    """
    graph_rep = nglpy.EmptyRegionGraph(max_neighbors=4, beta=1, relaxed=False, p=2.0)
    graph_rep.build(points[:2])
    assert graph_rep.neighbors() == {0: (1,), 1: (0,)}

    graph_rep.build(points)
    assert graph_rep.neighbors() == GRAPH
