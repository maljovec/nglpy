"""Checks the Yao and Theta cone graphs against a brute-force reference written
from their definitions"""

import warnings

import numpy as np
import pytest

import nglpy
from nglpy import utils
from nglpy._ngl import nglGraph


def reference(X, axes, per_cone, theta, candidates=None):
    """Each point keeps up to per_cone neighbors in each cone, the nearest (Yao)
    or the shortest projection onto the cone's axis (Theta); a neighbor
    belongs to the cone whose axis is closest in angle, ties to the lower
    axis. Points in a cone tie by index. The graph keeps an edge if either
    endpoint kept it."""
    edges = set()
    for i in range(len(X)):
        others = range(len(X)) if candidates is None else candidates[i]
        cones = {}
        for j in others:
            offset = X[j] - X[i]
            if j == i or not offset.any():
                continue
            along = axes @ offset
            cone = int(np.argmax(along))
            key = along[cone] if theta else offset @ offset
            cones.setdefault(cone, []).append((key, j))
        for members in cones.values():
            for _, j in sorted(members)[:per_cone]:
                edges.add((min(i, j), max(i, j)))
    return edges


def knn_candidates(X, k):
    """Each point's candidates: its k nearest neighbors and the points that
    have it among theirs, as nglpy pairs them"""
    candidates = [set() for _ in X]
    for i, j in utils.knn_edges(X, k):
        candidates[i].add(j)
        candidates[j].add(i)
    return candidates


def graph_edges(graph, X):
    graph.build(X)
    return set(map(tuple, graph.edges().tolist()))


def random_axes(count, dims, rng):
    axes = rng.normal(size=(count, dims))
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


@pytest.mark.parametrize("dims", [2, 3, 5])
@pytest.mark.parametrize("per_cone", [1, 2, 3])
@pytest.mark.parametrize("kind", ["yao", "theta"])
def test_matches_the_reference(dims, per_cone, kind):
    rng = np.random.default_rng([dims, per_cone])
    X = rng.uniform(size=(60, dims))
    axes = random_axes(2 * dims + 2, dims, rng)
    theta = kind == "theta"

    graph = nglpy.ConeGraph(axes=axes, per_cone=per_cone, kind=kind)
    assert graph_edges(graph, X) == reference(X, axes, per_cone, theta)

    graph = nglpy.ConeGraph(axes=axes, per_cone=per_cone, kind=kind, max_neighbors=8)
    expected = reference(X, axes, per_cone, theta, knn_candidates(X, 8))
    assert graph_edges(graph, X) == expected


def test_cones_keep_more_than_one_point():
    # Two axes split the plane in half, so with every point in one half,
    # per_cone points survive from it
    X = np.array([[0.0, 0.0], [1.0, 0.1], [2.0, -0.1], [3.0, 0.2], [4.0, 0.0]])
    axes = [[1.0, 0.0], [-1.0, 0.0]]
    graph = nglpy.ConeGraph(axes=axes, per_cone=3)
    with pytest.warns(UserWarning, match="2 cones in 2 dimensions"):
        graph.build(X)
    assert sorted(graph.neighbors(0)) == [1, 2, 3]


def test_neighbors_of_every_point():
    X = np.random.default_rng(5).uniform(size=(40, 2))
    graph = nglpy.ConeGraph(cones=4)
    graph.build(X)
    assert graph.neighbors() == graph.full_graph()


def test_yao_and_theta_differ():
    X = np.random.default_rng(1).uniform(size=(200, 2))
    yao = graph_edges(nglpy.ConeGraph(cones=6), X)
    theta = graph_edges(nglpy.ConeGraph(cones=6, kind="theta"), X)
    assert yao != theta


def test_the_same_seed_gives_the_same_graph():
    X = np.random.default_rng(2).uniform(size=(150, 3))
    first = graph_edges(nglpy.ConeGraph(cones=10, seed=7), X)
    again = graph_edges(nglpy.ConeGraph(cones=10, seed=7), X)
    other = graph_edges(nglpy.ConeGraph(cones=10, seed=8), X)
    assert first == again
    assert first != other


def test_generated_axes_are_unit_vectors():
    axes = nglpy.ConeGraph(cones=12).cone_axes(4)
    assert axes.shape == (12, 4)
    np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1)


def test_given_axes_are_scaled_to_unit_length():
    X = np.random.default_rng(3).uniform(size=(80, 2))
    axes = random_axes(5, 2, np.random.default_rng(4))
    assert graph_edges(nglpy.ConeGraph(axes=axes), X) == graph_edges(
        nglpy.ConeGraph(axes=axes * [[1], [2], [3], [4], [5]]), X
    )
    assert nglpy.ConeGraph(axes=axes).cones == 5


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"kind": "delta"}, "kind must be"),
        ({"per_cone": 0}, "per_cone must be at least 1"),
        ({"cones": 0}, "cones must be at least 1"),
        ({"axes": [1.0, 0.0]}, "axes must be a"),
        ({"axes": [[0.0, 0.0]]}, "finite and nonzero"),
        ({"axes": [[np.nan, 1.0]]}, "finite and nonzero"),
    ],
)
def test_rejects_bad_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        nglpy.ConeGraph(**kwargs)


def test_axes_must_match_the_data():
    graph = nglpy.ConeGraph(axes=[[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="axes have 3 dimensions"):
        graph.build(np.zeros((4, 2)))


def test_one_dimensional_data_gets_one_cone_each_way():
    graph = nglpy.ConeGraph()
    np.testing.assert_allclose(np.sort(graph.cone_axes(1).ravel()), [-1, 1])
    graph.build(np.array([[0.0], [1.0], [3.0], [-2.0]]))
    assert graph.neighbors(0) == [1, 3]


def test_generating_axes_needs_a_dimension():
    with pytest.raises(ValueError, match="at least one dimension"):
        nglpy.ConeGraph().cone_axes(0)


def test_one_dimensional_data_works_with_given_axes():
    graph = nglpy.ConeGraph(axes=[[-1.0], [1.0]])
    graph.build(np.array([[0.0], [1.0], [3.0], [-2.0]]))
    assert graph.neighbors(0) == [1, 3]


@pytest.mark.parametrize(
    "axes, per_cone, edges, error, message",
    [
        (np.zeros((0, 2)), 1, [], ValueError, "axes must be"),
        (np.ones((2, 3)), 1, [], ValueError, "axes must be"),
        (np.ones((2, 2)), 0, [], ValueError, "per_cone must be"),
        (np.ones((2, 2)), 1, [(0, 9)], IndexError, "edge index"),
    ],
)
def test_the_binding_checks_its_inputs(axes, per_cone, edges, error, message):
    with pytest.raises(error, match=message):
        nglGraph()._build_cones(
            np.zeros((3, 2)), axes, per_cone, False, utils.as_edges(edges)
        )


@pytest.mark.parametrize("dims", [2, 3, 5])
def test_cones_default_to_twice_the_dimensions(dims):
    assert nglpy.ConeGraph().cone_axes(dims).shape == (2 * dims, dims)


@pytest.mark.parametrize("cones, warns", [(3, True), (4, False)])
def test_warns_when_cones_cannot_surround_a_point(cones, warns):
    graph = nglpy.ConeGraph(cones=cones)
    if warns:
        with pytest.warns(UserWarning, match="3 cones in 3 dimensions"):
            graph.cone_axes(3)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            graph.cone_axes(3)


def test_seeds_rotate_the_same_evenly_spread_axes():
    axes = [nglpy.ConeGraph(cones=16, seed=seed).cone_axes(4) for seed in range(3)]
    # A rotation keeps every angle between axes, so every seed's cones are
    # the same sizes
    for other in axes[1:]:
        np.testing.assert_allclose(other @ other.T, axes[0] @ axes[0].T, atol=1e-12)
        assert not np.allclose(other, axes[0])
    np.testing.assert_array_equal(
        nglpy.ConeGraph(cones=16, seed=1).cone_axes(4), axes[1]
    )


def test_the_spread_axes_are_computed_once_per_configuration():
    from nglpy.ConeGraph import _spread_axes

    _spread_axes.cache_clear()
    nglpy.ConeGraph(cones=7, seed=0).cone_axes(3)
    nglpy.ConeGraph(cones=7, seed=1).cone_axes(3)
    assert _spread_axes.cache_info().misses == 1
