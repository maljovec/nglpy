"""Checks the probabilistic empty region graph: its blocking scales against
closed-form geometry, its probabilities, and its draws"""

import itertools
import math

import numpy as np
import pytest

import nglpy
from nglpy import utils
from nglpy._ngl import _blocking_scales

# The region's half-width at u (distance from the edge's midpoint), in
# half-lengths of the edge, for shapes with a simple closed form
HALF_WIDTHS = {
    "circle (beta=1, p=2)": ({"beta": 1}, lambda u: math.sqrt(1 - u * u)),
    "lune (beta=2, p=2)": ({"beta": 2}, lambda u: math.sqrt(4 - (u + 1) ** 2)),
    "diamond (p=1)": ({"p": 1}, lambda u: 1 - u),
}


def reference_scales(X, half_width, candidates=None):
    """For each pair i < j, the larger over its endpoints of the smallest
    h / D(u) among that endpoint's other candidates"""
    n = len(X)
    rows = [range(n) if candidates is None else sorted(candidates[i]) for i in range(n)]

    def smallest(i, j, blockers):
        a, b = X[i], X[j]
        half = np.linalg.norm(b - a) / 2
        best = math.inf
        for q in blockers:
            if q in (i, j):
                continue
            t = (X[q] - a) @ (b - a) / ((b - a) @ (b - a))
            u = abs(2 * t - 1)
            if u >= 1:
                continue
            h = np.linalg.norm(X[q] - (a + t * (b - a))) / half
            best = min(best, h / half_width(u))
        return best

    scales = {}
    for i in range(n):
        for j in rows[i]:
            if j > i:
                scales[(i, j)] = max(smallest(i, j, rows[i]), smallest(i, j, rows[j]))
    return scales


def knn_candidates(X, k):
    candidates = [set() for _ in X]
    for i, j in utils.knn_edges(X, k):
        candidates[i].add(j)
        candidates[j].add(i)
    return candidates


def built(X, **kwargs):
    graph = nglpy.ProbabilisticEmptyRegionGraph(**kwargs)
    graph.build(X)
    return graph


@pytest.mark.parametrize("k", [-1, 6], ids=["every-pair", "knn"])
@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize("shape", HALF_WIDTHS)
def test_blocking_scales_match_closed_form_geometry(shape, dims, k):
    kwargs, half_width = HALF_WIDTHS[shape]
    X = np.random.default_rng(dims).uniform(size=(40, dims))
    pairs, scales = built(X, max_neighbors=k, **kwargs).blocking_scales()
    candidates = None if k < 0 else knn_candidates(X, k)
    expected = reference_scales(X, half_width, candidates)

    assert set(map(tuple, pairs.tolist())) == set(expected)
    for (i, j), value in zip(pairs.tolist(), scales, strict=True):
        # nglpy finds the distance from the edge by Pythagoras, which loses
        # relative precision for points almost on the edge's line; there the
        # scale is tiny and only its absolute error (~1e-10) matters
        assert value == pytest.approx(expected[(i, j)], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    "kwargs",
    [{"beta": 1}, {"beta": 0.7}, {"beta": 2, "p": 1}, {"p": math.inf}],
    ids=["gabriel", "beta-0.7", "beta-2-p-1", "p-inf"],
)
@pytest.mark.parametrize("k", [-1, 10], ids=["every-pair", "knn"])
def test_scales_of_at_least_one_are_the_open_graph(kwargs, k):
    X = np.random.default_rng(0).uniform(size=(150, 3))
    pairs, scales = built(X, max_neighbors=k, **kwargs).blocking_scales()
    deterministic = nglpy.EmptyRegionGraph(open_regions=True, max_neighbors=k, **kwargs)
    deterministic.build(X)
    assert {
        tuple(e) for e, s in zip(pairs.tolist(), scales, strict=True) if s >= 1
    } == set(map(tuple, deterministic.edges().tolist()))


def test_unblockable_edges_have_infinite_scale_and_probability_one():
    # No third point projects between the two
    graph = built(np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]]))
    pairs, scales = graph.blocking_scales()
    assert (
        dict(zip(map(tuple, pairs.tolist()), scales, strict=True))[(0, 1)] == math.inf
    )
    probabilities = dict(
        zip(map(tuple, graph.edges().tolist()), graph.probabilities(), strict=True)
    )
    assert probabilities[(0, 1)] == 1


def test_a_region_without_width_never_blocks():
    # For beta < 1 and p = inf the box through both endpoints leaves no room
    X = np.random.default_rng(5).uniform(size=(30, 2))
    pairs, scales = built(X, beta=0.5, p=math.inf).blocking_scales()
    assert np.isinf(scales).all()


def test_coincident_points_are_never_paired():
    X = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    pairs, _ = built(X).blocking_scales()
    assert [0, 1] not in pairs.tolist()


def test_a_point_on_the_edge_blocks_it_at_every_width():
    graph = built(np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]]))
    pairs, scales = graph.blocking_scales()
    assert dict(zip(map(tuple, pairs.tolist()), scales, strict=True))[(0, 1)] == 0
    assert [0, 1] not in graph.edges().tolist()


@pytest.mark.parametrize(
    "kwargs, probability",
    [
        ({"model": "ramp", "low": 0.5, "high": 1.5}, lambda s: min(max(s - 0.5, 0), 1)),
        (
            {"model": "logistic", "steepness": 4},
            lambda s: 1 / (1 + math.exp(-4 * (s - 1))),
        ),
    ],
    ids=["ramp", "logistic"],
)
def test_probabilities_follow_the_model(kwargs, probability):
    X = np.random.default_rng(1).uniform(size=(60, 2))
    graph = built(X, **kwargs)
    pairs, scales = graph.blocking_scales()
    expected = {
        tuple(e): probability(s)
        for e, s in zip(pairs.tolist(), scales, strict=True)
        if probability(s) > 0
    }
    edges = [tuple(e) for e in graph.edges().tolist()]
    assert edges == list(expected)
    np.testing.assert_allclose(graph.probabilities(), [expected[e] for e in edges])


def test_shared_draws_are_nested_empty_region_graphs():
    X = np.random.default_rng(2).uniform(size=(120, 2))
    graph = built(X)
    draws = sorted(
        (set(map(tuple, graph.draw(seed=s).edges().tolist())) for s in range(30)),
        key=len,
    )
    assert all(smaller <= larger for smaller, larger in itertools.pairwise(draws))
    assert len(draws[0]) < len(draws[-1])


def test_independent_draws_keep_each_edge_with_its_probability():
    X = np.random.default_rng(3).uniform(size=(60, 2))
    graph = built(X)
    edges = [tuple(e) for e in graph.edges().tolist()]
    counts = dict.fromkeys(edges, 0)
    draws = 2000
    for seed in range(draws):
        for edge in map(
            tuple, graph.draw(seed=seed, independent=True).edges().tolist()
        ):
            counts[edge] += 1
    frequencies = np.array([counts[e] / draws for e in edges])
    # Within five standard errors of each edge's probability
    p = graph.probabilities()
    assert np.all(np.abs(frequencies - p) <= 5 * np.sqrt(p * (1 - p) / draws) + 1e-12)


def test_draws_are_reproducible_and_built():
    X = np.random.default_rng(4).uniform(size=(80, 2))
    graph = built(X, model="logistic")
    first, again = graph.draw(seed=11), graph.draw(seed=11)
    np.testing.assert_array_equal(first.edges(), again.edges())
    assert first.size() == len(X)
    assert first.full_graph() == again.full_graph()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"beta": 0}, "beta must be"),
        ({"p": 0}, "p must be"),
        ({"model": "step"}, "model must be"),
        ({"low": 1.5, "high": 1.0}, "need 0 <= low < high"),
        ({"low": -0.1}, "need 0 <= low < high"),
        ({"steepness": 0}, "steepness must be"),
    ],
)
def test_rejects_bad_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        nglpy.ProbabilisticEmptyRegionGraph(**kwargs)


def test_binding_checks_edges():
    with pytest.raises(IndexError, match="edge index"):
        _blocking_scales(np.zeros((3, 2)), 1.0, 2.0, utils.as_edges([(0, 7)]))
