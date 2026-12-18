"""Checks utils.unique_edges, which drops repeated undirected edges"""

import numpy as np

from nglpy import utils


def test_keeps_the_first_of_each_pair_in_order():
    edges = np.array([[2, 1], [0, 1], [1, 2], [1, 0], [3, 2]])
    np.testing.assert_array_equal(utils.unique_edges(edges), [[2, 1], [0, 1], [3, 2]])


def test_empty_input_gives_an_empty_edge_array():
    result = utils.unique_edges(np.empty((0, 2), dtype=np.int64))
    assert result.shape == (0, 2)
    assert result.dtype == np.int64
