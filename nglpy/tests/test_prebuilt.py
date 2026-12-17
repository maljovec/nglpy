"""This module will test the functionality of nglpy.PrebuiltGraph

The test points, with the edges of the prebuilt graph:

 3----2
     /
    1
  /  |
0     4
"""

import nglpy

POINTS = [
    [0.360502, 0.535494],
    [0.476489, 0.560185],
    [0.503125, 0.601218],
    [0.462382, 0.666667],
    [0.504702, 0.5],
]


def test_neighbors():
    """Tests the neighbors function in both settings, that is where
    an index is supplied and when it is not.
    """
    graph_rep = nglpy.PrebuiltGraph(edges=[(0, 1), (1, 2), (1, 4), (2, 3)])
    graph_rep.build(POINTS)
    expected_graph = {0: (1,), 1: (0, 2, 4), 2: (1, 3), 3: (2,), 4: (1,)}

    actual = {i: sorted(graph_rep.neighbors(i)) for i in range(len(POINTS))}
    assert actual == {i: list(js) for i, js in expected_graph.items()}
    assert graph_rep.neighbors() == expected_graph
