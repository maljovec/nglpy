"""Time every graph class on uniform random points, for the docs' timing table.

Not run in CI. Example:

    python benchmarks/bench_graphs.py --points 1000 10000 100000 --dims 2 5 10

Prints a reStructuredText table, ready for docs/choosing.rst, with the best
wall time of ``--repeats`` builds of each graph. Every
graph uses ``--neighbors`` nearest neighbors as candidates; the k-nearest
neighbor search alone is timed too, since every graph pays for it.
``--every-pair`` instead times the default of every pair as candidates, on
smaller inputs.
"""

import argparse
import os
import platform
import time

import numpy as np

import nglpy
from nglpy import utils


def best_of(repeats, func):
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = func()
        times.append(time.perf_counter() - start)
    return min(times), result


def edge_count(graph):
    return len(graph.edges())


def built(graph, X):
    graph.build(X)
    return graph


def cases(neighbors):
    """(name, function of X returning the number of edges), in table order"""
    k = {"max_neighbors": neighbors}

    def graph(cls, **kwargs):
        return lambda X: edge_count(built(cls(**k, **kwargs), X))

    return [
        ("kNN search only", lambda X: len(utils._knn_pairs(X, neighbors))),
        ("EmptyRegionGraph", graph(nglpy.EmptyRegionGraph)),
        ("EmptyRegionGraph, relaxed", graph(nglpy.EmptyRegionGraph, relaxed=True)),
        ("EmptyRegionGraph, p=1", graph(nglpy.EmptyRegionGraph, p=1)),
        ("ProbabilisticEmptyRegionGraph", graph(nglpy.ProbabilisticEmptyRegionGraph)),
        ("ConeGraph (Yao)", graph(nglpy.ConeGraph)),
        ("ConeGraph (Theta)", graph(nglpy.ConeGraph, kind="theta")),
        ("ProbabilisticConeGraph", graph(nglpy.ProbabilisticConeGraph)),
    ]


def every_pair_cases():
    def graph(cls, **kwargs):
        return lambda X: edge_count(built(cls(**kwargs), X))

    return [
        ("EmptyRegionGraph", graph(nglpy.EmptyRegionGraph)),
        ("EmptyRegionGraph, relaxed", graph(nglpy.EmptyRegionGraph, relaxed=True)),
        ("ProbabilisticEmptyRegionGraph", graph(nglpy.ProbabilisticEmptyRegionGraph)),
        ("ConeGraph (Yao)", graph(nglpy.ConeGraph)),
    ]


def table(header, rows):
    rows = [header, *rows]
    widths = [max(len(c) for c in col) for col in zip(*rows, strict=True)]
    lines = [
        "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows
    ]
    rule = "  ".join("=" * w for w in widths)
    return "\n".join(line.rstrip() for line in [rule, lines[0], rule, *lines[1:], rule])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, nargs="+", default=[10_000, 100_000])
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 5, 10])
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--every-pair", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    named = every_pair_cases() if args.every_pair else cases(args.neighbors)
    sizes = [(n, d) for n in args.points for d in args.dims]
    results = {name: [] for name, _ in named}
    for n, d in sizes:
        X = np.random.default_rng(args.seed).uniform(size=(n, d))
        # The cone axes are computed once per process; leave that out
        nglpy.ConeGraph().cone_axes(d)
        for name, run in named:
            seconds, edges = best_of(args.repeats, lambda run=run, X=X: run(X))
            results[name].append(f"{seconds:.2g} s")
            print(f"{n:>9,} {d:>3}D  {name:<32} {seconds:.3g} s ({edges:,} edges)")

    candidates = "every pair" if args.every_pair else f"{args.neighbors} neighbors"
    print()
    print(
        f"nglpy {nglpy.__version__}, Python {platform.python_version()}, "
        f"{platform.machine()} with {os.cpu_count()} cores; {candidates}; "
        f"best of {args.repeats}"
    )
    print()
    header = ["Graph", *(f"{n:,} x {d}D" for n, d in sizes)]
    print(table(header, [[name, *cells] for name, cells in results.items()]))


if __name__ == "__main__":
    main()
