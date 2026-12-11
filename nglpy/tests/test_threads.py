"""This module will test building graphs from several Python threads, which
run concurrently because graph construction releases the GIL
"""

import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import nglpy


def build(X, relaxed):
    graph = nglpy.EmptyRegionGraph(max_neighbors=15, relaxed=relaxed)
    graph.build(X)
    return graph.full_graph(), graph.edges()


class TestThreads(unittest.TestCase):
    """Class for testing concurrent graph construction"""

    def test_concurrent_builds_match_serial(self):
        """Concurrent builds, mixing dimensions, match serial builds"""
        rng = np.random.default_rng(0)
        jobs = [
            (rng.uniform(size=(10000, dims)), relaxed)
            for dims in (2, 3, 4, 5)
            for relaxed in (False, True)
        ]
        serial = [build(X, relaxed) for X, relaxed in jobs]

        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            concurrent = list(pool.map(lambda job: build(*job), jobs))

        for (full, edges), (expected_full, expected_edges) in zip(concurrent, serial):
            self.assertEqual(full, expected_full)
            np.testing.assert_array_equal(edges, expected_edges)


if __name__ == "__main__":
    unittest.main()
