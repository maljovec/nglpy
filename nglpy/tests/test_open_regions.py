"""Checks the open_regions option: whether points exactly on an empty region's
boundary block the edge (closed, the default) or not (open)"""

import numpy as np
import pytest

import nglpy

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
DIAGONALS = [(0, 2), (1, 3)]


def placements(count):
    """Random rotations, scales over six orders of magnitude, and shifts"""
    rng = np.random.default_rng(1)
    for _ in range(count):
        angle = rng.uniform(0, 2 * np.pi)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        yield (SQUARE @ rotation.T) * 10 ** rng.uniform(-3, 3) + rng.uniform(
            -100, 100, 2
        )


def edges(X, **kwargs):
    graph = nglpy.EmptyRegionGraph(**kwargs)
    graph.build(X)
    return sorted(map(tuple, graph.edges().tolist()))


def test_regions_are_closed_by_default():
    assert nglpy.EmptyRegionGraph().open_regions is False


@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
@pytest.mark.parametrize("open_regions", [False, True], ids=["closed", "open"])
def test_square_diagonals(relaxed, open_regions):
    # Each diagonal of a square has the other two corners exactly on its
    # Gabriel circle, so only an open region keeps it
    for X in placements(200):
        kept = edges(X, relaxed=relaxed, open_regions=open_regions)
        diagonals = [edge for edge in kept if edge in DIAGONALS]
        assert diagonals == (DIAGONALS if open_regions else []), X


@pytest.mark.parametrize("open_regions", [False, True], ids=["closed", "open"])
def test_corners_strictly_inside_block_either_way(open_regions):
    # For beta = 2 the other corners lie strictly inside each diagonal's lune
    kept = edges(SQUARE, beta=2, open_regions=open_regions)
    assert [edge for edge in kept if edge in DIAGONALS] == []


@pytest.fixture
def duplicated():
    """Random points with the first one repeated at the end"""
    X = np.random.default_rng(0).uniform(size=(40, 2))
    return X, np.vstack([X, X[:1]])


def test_closed_strict_isolates_a_duplicated_point(duplicated):
    # The copy lies on the boundary of every region of the point's edges
    _, X = duplicated
    kept = edges(X)
    copy = len(X) - 1
    assert [edge for edge in kept if {0, copy} & set(edge)] == []


@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
def test_open_ignores_a_duplicate(duplicated, relaxed):
    # The copy is only ever on boundaries, so the original points keep exactly
    # the graph they have without it
    X, X_dup = duplicated
    without = edges(X, relaxed=relaxed, open_regions=True)
    with_copy = edges(X_dup, relaxed=relaxed, open_regions=True)
    copy = len(X)
    assert [edge for edge in with_copy if copy not in edge] == without


@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
def test_generic_data_does_not_depend_on_the_option(relaxed):
    X = np.random.default_rng(2).uniform(size=(300, 3))
    assert edges(X, relaxed=relaxed, max_neighbors=15) == edges(
        X, relaxed=relaxed, max_neighbors=15, open_regions=True
    )
