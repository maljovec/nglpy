"""Checks that EmptyRegionGraph passes n_jobs to the k-nearest neighbor search
and that the number of jobs doesn't change the graph"""

import numpy as np
import pytest
import sklearn.neighbors

import nglpy


@pytest.fixture
def X():
    return np.random.default_rng(0).uniform(size=(500, 3))


@pytest.fixture
def requested_jobs(monkeypatch):
    """Records the n_jobs of every neighbor search"""
    jobs = []
    original = sklearn.neighbors.NearestNeighbors

    def recording(*args, **kwargs):
        jobs.append(kwargs.get("n_jobs"))
        return original(*args, **kwargs)

    monkeypatch.setattr(sklearn.neighbors, "NearestNeighbors", recording)
    return jobs


def test_default_uses_every_core(X, requested_jobs):
    graph = nglpy.EmptyRegionGraph(max_neighbors=10)
    graph.build(X)

    assert graph.n_jobs == -1
    assert requested_jobs == [-1]


@pytest.mark.parametrize("n_jobs", [1, 2, None])
def test_n_jobs_reaches_the_search(X, requested_jobs, n_jobs):
    nglpy.EmptyRegionGraph(max_neighbors=10, n_jobs=n_jobs).build(X)

    assert requested_jobs == [n_jobs]


def test_n_jobs_does_not_change_the_graph(X):
    graphs = []
    for n_jobs in (1, -1):
        graph = nglpy.EmptyRegionGraph(max_neighbors=10, n_jobs=n_jobs)
        graph.build(X)
        graphs.append(graph.edges())

    np.testing.assert_array_equal(graphs[0], graphs[1])
