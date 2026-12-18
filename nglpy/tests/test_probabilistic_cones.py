"""Checks the probabilistic cone graph against cone graphs built one
realization at a time"""

import numpy as np
import pytest

import nglpy


def built(X, **kwargs):
    graph = nglpy.ProbabilisticConeGraph(**kwargs)
    graph.build(X)
    return graph


def edge_set(graph):
    return set(map(tuple, graph.edges().tolist()))


@pytest.mark.parametrize("kind", ["yao", "theta"])
@pytest.mark.parametrize("max_neighbors", [-1, 8], ids=["every-point", "knn"])
def test_probabilities_are_the_fraction_of_realizations(kind, max_neighbors):
    X = np.random.default_rng(0).uniform(size=(80, 2))
    graph = built(X, cones=5, kind=kind, realizations=4, max_neighbors=max_neighbors)

    counts = {}
    for seed in graph.seeds():
        realization = nglpy.ConeGraph(
            cones=5, kind=kind, seed=seed, max_neighbors=max_neighbors
        )
        realization.build(X)
        for edge in edge_set(realization):
            counts[edge] = counts.get(edge, 0) + 1

    edges = [tuple(e) for e in graph.edges().tolist()]
    assert edges == sorted(counts)
    np.testing.assert_allclose(graph.probabilities(), [counts[e] / 4 for e in edges])


def test_the_same_seed_gives_the_same_probabilities():
    X = np.random.default_rng(1).uniform(size=(60, 3))
    first, again = built(X, seed=3, realizations=3), built(X, seed=3, realizations=3)
    other = built(X, seed=4, realizations=3)
    assert first.seeds() == again.seeds() != other.seeds()
    np.testing.assert_array_equal(first.edges(), again.edges())
    np.testing.assert_array_equal(first.probabilities(), again.probabilities())


def test_probabilities_vary_across_realizations():
    X = np.random.default_rng(2).uniform(size=(80, 2))
    p = built(X, cones=4, realizations=6).probabilities()
    assert p.min() > 0 and p.max() == 1
    assert (p < 1).any()


def test_a_draw_is_one_realization():
    X = np.random.default_rng(3).uniform(size=(50, 2))
    graph = built(X, cones=6, per_cone=2, realizations=1)
    drawn = graph.draw(seed=9)
    direct = nglpy.ConeGraph(cones=6, per_cone=2, seed=9)
    direct.build(X)
    assert isinstance(drawn, nglpy.ConeGraph)
    assert edge_set(drawn) == edge_set(direct)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"realizations": 0}, "realizations must be at least 1"),
        ({"kind": "delta"}, "kind must be"),
        ({"per_cone": 0}, "per_cone must be at least 1"),
    ],
)
def test_rejects_bad_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        nglpy.ProbabilisticConeGraph(**kwargs)
