"""Time EmptyRegionGraph construction and graph retrieval.

Not run in CI. Example:

    python benchmarks/bench_build.py --points 100000 --dims 3 --neighbors 10

Reports the wall time of ``build`` split into the C++ ``_build`` call and
everything else (kNN search, input conversion), followed by the time to read
the graph back out through ``full_graph`` and, where available, ``edges``.
"""

import argparse
import time

import numpy as np

import nglpy


def best_of(repeats, func):
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = func()
        times.append(time.perf_counter() - start)
    return min(times), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=100_000)
    parser.add_argument("--dims", type=int, default=3)
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--relaxed", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    X = np.random.default_rng(args.seed).uniform(size=(args.points, args.dims))
    graph = nglpy.EmptyRegionGraph(
        max_neighbors=args.neighbors, beta=args.beta, relaxed=args.relaxed
    )

    # Time the C++ call separately by wrapping it on the instance
    cpp_times = []
    native_build = graph._build

    def timed_build(*build_args, **build_kwargs):
        start = time.perf_counter()
        native_build(*build_args, **build_kwargs)
        cpp_times.append(time.perf_counter() - start)

    graph._build = timed_build

    build_time, _ = best_of(args.repeats, lambda: graph.build(X))
    cpp_time = min(cpp_times)
    full_graph_time, adjacency = best_of(args.repeats, graph.full_graph)
    num_edges = sum(len(js) for js in adjacency.values()) // 2

    print(
        f"nglpy {nglpy.__version__}: {args.points} points, {args.dims} dims, "
        f"{args.neighbors} neighbors, beta={args.beta}, relaxed={args.relaxed}"
    )
    print(f"  edges in graph        {num_edges}")
    print(f"  build (total)         {build_time:8.3f} s")
    print(f"    _build (C++ call)   {cpp_time:8.3f} s")
    print(f"    rest (kNN, inputs)  {build_time - cpp_time:8.3f} s")
    print(f"  full_graph()          {full_graph_time:8.3f} s")
    if hasattr(graph, "edges"):
        edges_time, _ = best_of(args.repeats, graph.edges)
        print(f"  edges()               {edges_time:8.3f} s")


if __name__ == "__main__":
    main()
