"""This module will test that pruning gives the same graph however many
OpenMP threads it runs on (if nglpy was built without OpenMP, every run is
serial and this trivially holds)
"""

import os
import subprocess
import sys

import numpy as np
import pytest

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

# The graphs BUILD_GRAPHS saves
NAMES = [
    f"relaxed={relaxed},beta={beta}"
    for relaxed in (False, True)
    for beta in (0.8, 1.0, 1.5)
] + ["complete"]


def build_graphs(num_threads, path):
    env = dict(os.environ, OMP_NUM_THREADS=str(num_threads))
    subprocess.run([sys.executable, "-c", BUILD_GRAPHS, path], env=env, check=True)
    with np.load(path) as graphs:
        return {name: graphs[name] for name in graphs.files}


@pytest.fixture(scope="module")
def graphs(tmp_path_factory):
    """Graphs built on 1 thread and on 4, built once for every test"""
    tmp = tmp_path_factory.mktemp("openmp")
    serial = build_graphs(1, str(tmp / "serial.npz"))
    parallel = build_graphs(4, str(tmp / "parallel.npz"))
    return serial, parallel


def test_threads_build_the_same_graphs(graphs):
    serial, parallel = graphs
    assert serial.keys() == parallel.keys()
    assert sorted(serial) == sorted(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_threads_match_serial(graphs, name):
    """Graphs built on 4 threads equal graphs built on 1"""
    serial, parallel = graphs
    assert len(serial[name]) > 0
    np.testing.assert_array_equal(parallel[name], serial[name])
