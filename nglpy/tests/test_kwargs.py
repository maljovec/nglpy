"""Checks that the graph constructors warn about keyword arguments they don't
accept, instead of silently ignoring them"""

import pytest

import nglpy


@pytest.mark.parametrize("cls", [nglpy.EmptyRegionGraph, nglpy.PrebuiltGraph])
def test_unknown_keyword_argument_warns(cls):
    with pytest.warns(UserWarning, match="max_neigbors") as record:
        cls(max_neigbors=10)

    # The warning points at the caller, not at nglpy
    assert record[0].filename == __file__


def test_unknown_keyword_argument_is_ignored():
    with pytest.warns(UserWarning):
        graph = nglpy.EmptyRegionGraph(max_neigbors=10)

    assert graph.max_neighbors == -1
