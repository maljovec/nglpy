"""Checks the p parameter of EmptyRegionGraph: the empty region of the
beta_p-skeleton (dissertation section 7.1), measured around the edge as in
section 7.3.1"""

import math

import numpy as np
import pytest

import nglpy


def blocks(q, a, b, **kwargs):
    """Whether point q blocks the edge from a to b"""
    graph = nglpy.EmptyRegionGraph(**kwargs)
    graph.build(np.array([a, b, q]))
    return [0, 1] not in graph.edges().tolist()


# Each region, written independently of nglpy in the edge's own frame: u is
# how far a point projects from the midpoint and h how far it lies from the
# edge, both in half-lengths of the edge
SHAPES = {
    "diamond (p=1, beta=0.5)": ({"p": 1, "beta": 0.5}, lambda u, h: u + h < 1),
    "diamond (p=1, beta=1)": ({"p": 1, "beta": 1}, lambda u, h: u + h < 1),
    "diamond (p=1, beta=3)": ({"p": 1, "beta": 3}, lambda u, h: u + h < 1),
    "box (p=inf, beta=1)": ({"p": math.inf}, lambda u, h: u < 1 and h < 1),
    "box (p=inf, beta=2)": ({"p": math.inf, "beta": 2}, lambda u, h: u < 1 and h < 2),
    # The box through both endpoints leaves nothing between them and the edge
    "nothing (p=inf, beta=0.5)": ({"p": math.inf, "beta": 0.5}, lambda u, h: False),
}


def edge_frame_points(count, rng):
    """Points around the edge, as (u, h) and away from every boundary above"""
    while count:
        u, h = rng.uniform(0, 2.5), rng.uniform(0, 2.5)
        if min(abs(u + h - 1), abs(u - 1), abs(h - 1), abs(h - 2)) > 1e-6:
            count -= 1
            yield u, h


def random_rotation(dims, rng):
    q, r = np.linalg.qr(rng.normal(size=(dims, dims)))
    return q * np.sign(np.diag(r))


@pytest.mark.parametrize("dims", [2, 3, 5])
@pytest.mark.parametrize("name", SHAPES)
def test_regions_with_known_boundaries(name, dims):
    kwargs, inside = SHAPES[name]
    rng = np.random.default_rng(dims)
    rotation = random_rotation(dims, rng)
    scale, shift = 10 ** rng.uniform(-2, 2), rng.uniform(-5, 5, dims)

    def place(along, away):
        point = np.zeros(dims)
        point[0], point[1] = along, away
        return point @ rotation.T * scale + shift

    a, b = place(-1, 0), place(1, 0)
    for u, h in edge_frame_points(200, rng):
        sign = rng.choice([-1, 1])
        assert blocks(place(sign * u, h), a, b, **kwargs) == inside(u, h), (u, h)


@pytest.mark.parametrize("p", [0.5, 1, 3, math.inf])
@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
def test_rotating_the_data_keeps_the_graph(p, relaxed):
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(150, 3))
    rotated = X @ random_rotation(3, rng).T

    def edges(points):
        graph = nglpy.EmptyRegionGraph(p=p, relaxed=relaxed)
        graph.build(points)
        return graph.edges().tolist()

    assert edges(X) == edges(rotated)


@pytest.mark.parametrize("beta", [0.5, 1, 2])
@pytest.mark.parametrize("relaxed", [False, True], ids=["strict", "relaxed"])
def test_p_near_two_matches_the_classic_skeleton(beta, relaxed):
    # p = 2 keeps the classic region tests; just off 2, the general profile
    # takes over and must agree with them
    X = np.random.default_rng(1).uniform(size=(200, 3))

    def edges(p):
        graph = nglpy.EmptyRegionGraph(p=p, beta=beta, relaxed=relaxed)
        graph.build(X)
        return graph.edges().tolist()

    assert edges(2 - 1e-9) == edges(2) == edges(2 + 1e-9)


@pytest.mark.parametrize("p", [0, -1, math.nan])
def test_p_must_be_positive(p):
    with pytest.raises(ValueError, match="p must be a positive number"):
        nglpy.EmptyRegionGraph(p=p)
