"""Checks the both_endpoints option: testing each strict edge against the other
endpoint's candidates too, instead of only its own"""

import numpy as np
import pytest

import nglpy


def edges(X, **kwargs):
    graph = nglpy.EmptyRegionGraph(**kwargs)
    graph.build(X)
    return set(map(tuple, graph.edges().tolist()))


@pytest.fixture(scope="module")
def X():
    """5-D points, where k-nearest neighbor candidates miss the most blockers"""
    return np.random.default_rng(0).uniform(size=(600, 5))


def test_off_by_default():
    assert nglpy.EmptyRegionGraph().both_endpoints is False


@pytest.mark.parametrize("beta", [1.0, 2.0])
def test_only_removes_edges_the_exact_graph_rejects(X, beta):
    symmetric = edges(X, beta=beta, max_neighbors=10)
    both = edges(X, beta=beta, max_neighbors=10, both_endpoints=True)
    exact = edges(X, beta=beta)

    assert both <= symmetric
    # Removing an edge takes a point inside its region, so exact edges stay
    assert symmetric & exact <= both


def test_keeps_fewer_edges_the_exact_graph_rejects(X):
    symmetric = edges(X, beta=2.0, max_neighbors=10)
    both = edges(X, beta=2.0, max_neighbors=10, both_endpoints=True)
    exact = edges(X, beta=2.0)
    assert len(both - exact) < len(symmetric - exact)


@pytest.mark.parametrize(
    "kwargs",
    [{"max_neighbors": -1}, {"max_neighbors": 10, "relaxed": True}],
    ids=["every-point-a-candidate", "relaxed"],
)
def test_no_effect_where_it_does_not_apply(X, kwargs):
    assert edges(X[:200], **kwargs) == edges(X[:200], both_endpoints=True, **kwargs)
