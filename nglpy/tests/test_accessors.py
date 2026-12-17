"""Checks the accessors that read a built graph's points back out, and how they
handle indices outside the graph"""

import numpy as np
import pytest

import nglpy

X = np.array([[0.0, 5.0], [2.0, -1.0], [-3.0, 4.0], [1.0, 1.0]])


@pytest.fixture
def graph():
    built = nglpy.PrebuiltGraph(edges=[(0, 1), (1, 2)])
    built.build(X)
    return built


def test_shape(graph):
    assert graph.size() == 4
    assert graph.dimension() == 2


@pytest.mark.parametrize("dim", [0, 1])
def test_bounds_per_dimension(graph, dim):
    assert graph.min(dim) == X[:, dim].min()
    assert graph.max(dim) == X[:, dim].max()
    assert graph.range(dim) == np.ptp(X[:, dim])


def test_get_x_reads_dimension_i_of_point_j(graph):
    for j, point in enumerate(X):
        for i, value in enumerate(point):
            assert graph.get_x(i, j) == value


@pytest.mark.parametrize("method", ["min", "max", "range"])
@pytest.mark.parametrize("dim", [-1, 2])
def test_bounds_reject_dimensions_outside_the_points(graph, method, dim):
    with pytest.raises(IndexError, match="dimension out of range"):
        getattr(graph, method)(dim)


def test_bounds_reject_an_empty_graph():
    empty = nglpy.PrebuiltGraph(edges=[])
    empty.build(np.zeros((0, 2)))
    with pytest.raises(IndexError, match="dimension out of range"):
        empty.min(0)


@pytest.mark.parametrize(
    "i, j, message",
    [
        (-1, 0, "dimension out of range"),
        (2, 0, "dimension out of range"),
        (0, -1, "point index out of range"),
        (0, 4, "point index out of range"),
    ],
)
def test_get_x_rejects_indices_outside_the_points(graph, i, j, message):
    with pytest.raises(IndexError, match=message):
        graph.get_x(i, j)


@pytest.mark.parametrize("index", [-1, 4, 100])
def test_get_neighbors_outside_the_graph_is_empty(graph, index):
    # As GraphStructure did, an index outside the graph has no neighbors
    assert graph.get_neighbors(index) == ()
