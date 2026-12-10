"""This module will test that pruning gives the same graph however many
OpenMP threads it runs on (if nglpy was built without OpenMP, every run is
serial and this trivially holds)
"""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

BUILD_GRAPHS = """
import sys

import numpy as np

import nglpy

X = np.random.default_rng(0).uniform(size=(5000, 3))
graphs = {}
for relaxed in (False, True):
    for beta in (0.8, 1.0, 1.5):
        graph = nglpy.EmptyRegionGraph(max_neighbors=20, relaxed=relaxed, beta=beta)
        graph.build(X)
        graphs[f"relaxed={relaxed},beta={beta}"] = graph.edges()
graph = nglpy.EmptyRegionGraph(max_neighbors=-1)
graph.build(X[:300])
graphs["complete"] = graph.edges()
np.savez(sys.argv[1], **graphs)
"""


def build_graphs(num_threads, path):
    env = dict(os.environ, OMP_NUM_THREADS=str(num_threads))
    subprocess.run([sys.executable, "-c", BUILD_GRAPHS, path], env=env, check=True)
    with np.load(path) as graphs:
        return {name: graphs[name] for name in graphs.files}


class TestOpenMP(unittest.TestCase):
    """Class for testing parallel pruning"""

    def test_threads_match_serial(self):
        """Graphs built on 4 threads equal graphs built on 1"""
        with tempfile.TemporaryDirectory() as tmp:
            serial = build_graphs(1, os.path.join(tmp, "serial.npz"))
            parallel = build_graphs(4, os.path.join(tmp, "parallel.npz"))

        self.assertEqual(serial.keys(), parallel.keys())
        for name in serial:
            with self.subTest(name):
                self.assertGreater(len(serial[name]), 0)
                np.testing.assert_array_equal(parallel[name], serial[name])


if __name__ == "__main__":
    unittest.main()
