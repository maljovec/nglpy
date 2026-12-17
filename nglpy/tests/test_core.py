"""This module will test that the pruning core builds exactly the graphs the
vendored NGL code built before it was removed

core_gold.npz holds NGL's edges for a representative set of cases, generated
from the last build that still had NGL (commit b5a204c, nglpy#49).
Twelve grid and duplicate cases with beta = 0.3 were updated in #53, which
removed edges that NGL's rounding kept although a point lay exactly on the
region's boundary.
The prebuilt grid and duplicate cases gained the edges between coincident
points that NGL dropped, although a prebuilt graph keeps every edge it's given.
It also holds the kNN candidate edges each case was pruned from, so the check
does not depend on how a scikit-learn version breaks distance ties.
"""

import pathlib

import numpy as np
import pytest

import nglpy
from nglpy import utils
from nglpy._ngl import nglGraph


@pytest.fixture(scope="module")
def gold():
    with np.load(pathlib.Path(__file__).with_name("core_gold.npz")) as data:
        return dict(data)


def make_points(kind, count, dimensions, seed=0):
    """Returns uniform points or one of two degenerate variants: points on a
    coarse grid (ties and points exactly on region boundaries), or points
    that all have a duplicate (zero-length edges)"""
    X = np.random.default_rng([seed, count, dimensions]).uniform(
        size=(count, dimensions)
    )
    if kind == "grid":
        return np.floor(X * 4)
    if kind == "duplicates":
        half = count // 2
        return np.vstack((X[:half], X[:half]))
    return X


KINDS = ["uniform", "grid", "duplicates"]


def empty_region_cases():
    """Every dimension, neighbor limit and beta regime on small inputs, plus
    larger inputs where kNN candidates overlap more"""
    cases = []
    for kind in KINDS:
        for relaxed in (False, True):
            for dimensions in (1, 2, 3, 5):
                for max_neighbors in (4, 15, -1):
                    for beta in (0.3, 1.0, 2.0):
                        cases.append(
                            (kind, 40, dimensions, max_neighbors, relaxed, beta)
                        )
            for beta in (0.8, 1.5):
                cases.append((kind, 150, 3, 15, relaxed, beta))
    return cases


def case_id(kind, count, dimensions, max_neighbors, relaxed, beta):
    mode = "relaxed" if relaxed else "strict"
    return f"{kind}-{count}-d{dimensions}-k{max_neighbors}-{mode}-b{beta}"


def prebuilt_cases():
    return [(kind, empty) for kind in KINDS for empty in (False, True)]


def prebuilt_id(kind, empty):
    return f"prebuilt-{kind}-{'no-edges' if empty else 'edges'}"


def prebuilt_input(kind, empty):
    X = make_points(kind, 60, 3, seed=1)
    # Repeats, both orientations, and a self loop
    edges = np.random.default_rng(1).integers(0, len(X), size=(300, 2))
    edges[0] = (5, 5)
    if empty:
        edges = edges[:0]
    return X, edges


def build(X, graph, beta, candidates):
    result = nglGraph()
    result._build(X, graph, beta, utils.as_edges(candidates))
    return result.edges()


@pytest.mark.parametrize(
    "case", empty_region_cases(), ids=[case_id(*c) for c in empty_region_cases()]
)
def test_empty_region_graph(gold, case):
    kind, count, dimensions, max_neighbors, relaxed, beta = case
    key = case_id(*case)
    X = make_points(kind, count, dimensions)
    mode = "relaxed beta skeleton" if relaxed else "beta skeleton"
    actual = build(X, mode, beta, gold[f"{key}/candidates"])
    np.testing.assert_array_equal(actual, gold[f"{key}/edges"])


@pytest.mark.parametrize(
    "case", empty_region_cases(), ids=[case_id(*c) for c in empty_region_cases()]
)
def test_empty_region_graph_prunes_its_knn(case):
    """EmptyRegionGraph prunes the kNN candidates the gold cases describe"""
    kind, count, dimensions, max_neighbors, relaxed, beta = case
    X = make_points(kind, count, dimensions)
    graph = nglpy.EmptyRegionGraph(
        max_neighbors=max_neighbors, relaxed=relaxed, beta=beta
    )
    graph.build(X)
    if max_neighbors <= 0 or max_neighbors >= count - 1:
        candidates = utils.as_edges([])
    else:
        candidates = utils.knn_edges(X, max_neighbors)
    mode = "relaxed beta skeleton" if relaxed else "beta skeleton"
    np.testing.assert_array_equal(graph.edges(), build(X, mode, beta, candidates))


@pytest.mark.parametrize(
    "case", prebuilt_cases(), ids=[prebuilt_id(*c) for c in prebuilt_cases()]
)
def test_prebuilt_graph(gold, case):
    X, edges = prebuilt_input(*case)
    graph = nglpy.PrebuiltGraph(edges)
    graph.build(X)
    if len(edges) == 0:
        # Unlike NGL, which built the complete graph, an empty edge list now
        # builds no edges (#55)
        assert len(graph.edges()) == 0
        return
    np.testing.assert_array_equal(graph.edges(), gold[f"{prebuilt_id(*case)}/edges"])


def test_rejects_edges_outside_the_points():
    with pytest.raises(IndexError):
        build(np.zeros((3, 2)), "beta skeleton", 1.0, [(0, 3)])


def test_rejects_unknown_graph_types():
    with pytest.raises(ValueError):
        build(np.zeros((3, 2)), "diamond graph", 1.0, [(0, 1)])
