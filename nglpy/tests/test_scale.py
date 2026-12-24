"""Checks that the graphs don't depend on the scale of the coordinates, even
where squared lengths would underflow or overflow (#116)"""

import numpy as np
import pytest

import nglpy

X = np.random.default_rng(1).random((30, 2))
SCALES = [1e-300, 1e-170, 1e160, 1e300]


@pytest.mark.parametrize(
    "make",
    [
        lambda: nglpy.EmptyRegionGraph(),
        lambda: nglpy.EmptyRegionGraph(relaxed=True),
        lambda: nglpy.EmptyRegionGraph(max_neighbors=5),
        lambda: nglpy.EmptyRegionGraph(beta=0.5, p=1.0),
        lambda: nglpy.EmptyRegionGraph(beta=2.0, p=np.inf),
        lambda: nglpy.ConeGraph(),
        lambda: nglpy.ConeGraph(kind="theta"),
        lambda: nglpy.PrebuiltGraph(edges=[(0, 1), (1, 2), (2, 3)]),
    ],
    ids=["strict", "relaxed", "knn", "p1", "pinf", "yao", "theta", "prebuilt"],
)
@pytest.mark.parametrize("scale", SCALES)
def test_graph_does_not_depend_on_scale(make, scale):
    expected = make()
    expected.build(X)
    graph = make()
    graph.build(X * scale)
    np.testing.assert_array_equal(graph.edges(), expected.edges())


@pytest.mark.parametrize("scale", SCALES)
def test_blocking_scales_do_not_depend_on_scale(scale):
    expected = nglpy.ProbabilisticEmptyRegionGraph()
    expected.build(X)
    graph = nglpy.ProbabilisticEmptyRegionGraph()
    graph.build(X * scale)
    pairs, scales = graph.blocking_scales()
    expected_pairs, expected_scales = expected.blocking_scales()
    np.testing.assert_array_equal(pairs, expected_pairs)
    # Multiplying by scale rounds the coordinates, and where a blocker is
    # nearly on the edge only the scale's absolute error (~1e-10) matters, as
    # in test_probabilistic
    np.testing.assert_allclose(scales, expected_scales, rtol=1e-9, atol=1e-9)


def test_points_keep_their_scale():
    graph = nglpy.EmptyRegionGraph()
    graph.build(X * 1e300)
    assert graph.get_x(0, 3) == X[3, 0] * 1e300
    assert graph.get_x(1, 3) == X[3, 1] * 1e300
