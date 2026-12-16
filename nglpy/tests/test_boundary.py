"""Checks that points exactly on an empty region's boundary block the edge,
however the points are scaled, rotated or shifted"""

import numpy as np
import pytest

import nglpy

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def placements(count):
    """Random rotations, scales over six orders of magnitude, and shifts"""
    rng = np.random.default_rng(0)
    for _ in range(count):
        angle = rng.uniform(0, 2 * np.pi)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        yield (SQUARE @ rotation.T) * 10 ** rng.uniform(-3, 3) + rng.uniform(
            -100, 100, 2
        )


@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
@pytest.mark.parametrize("beta", [1.0, 2.0])
def test_square_keeps_no_diagonal(beta, relaxed):
    # Each diagonal of a square has the other two corners exactly on the
    # boundary of its region for beta >= 1, so neither diagonal is kept
    for X in placements(500):
        graph = nglpy.EmptyRegionGraph(beta=beta, relaxed=relaxed)
        graph.build(X)
        diagonals = [(i, j) for i, j in graph.edges() if abs(i - j) == 2]
        assert diagonals == [], X
