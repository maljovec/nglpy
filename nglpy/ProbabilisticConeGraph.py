"""
Probabilistic cone graphs, which give each edge the fraction of cone graphs,
over different random cone axes, that contain it.
"""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nglpy import utils

from ._ngl import nglGraph
from .ConeGraph import ConeGraph


class ProbabilisticConeGraph:
    """A cone graph whose edges each have a probability, as in section 7.3.2.1
    of D. Maljovec's dissertation, Topological Models for Safety Analysis.

    A cone graph's edges depend on its cones' axes, which are drawn at random.
    This builds one cone graph per realization, each with its own axes, and
    gives each edge the fraction of realizations that contain it. ``draw``
    builds a single realization.
    """

    def __init__(
        self,
        *,
        cones: int | None = None,
        per_cone: int = 1,
        kind: Literal["yao", "theta"] = "yao",
        realizations: int = 20,
        seed: int | None = 0,
        max_neighbors: int = -1,
        n_jobs: int | None = -1,
        **kwargs: object,
    ) -> None:
        """
        Constructor for the Probabilistic Cone Graph class that takes several
        keyword only arguments and configures a graph that can be applied to
        different datasets.

        Parameters
        ----------
        cones, per_cone, kind, max_neighbors, n_jobs
            As for ConeGraph.
        realizations : int
            How many cone graphs, each with its own random axes, the
            probabilities are estimated from.
        seed : int or None
            The seed the realizations' axes are derived from, so the same seed
            gives the same probabilities; None gives new ones on every build.

        kwargs
            Forward-compatible catch-all dictionary that will allow us to throw
            a warning for every named parameter not available in this version.

        Returns
        -------
        None

        """
        utils.consume_extra_args(False, **kwargs)
        if realizations < 1:
            raise ValueError(f"realizations must be at least 1, got {realizations}")
        # Checks the cone settings
        ConeGraph(cones=cones, per_cone=per_cone, kind=kind)

        self.cones = cones
        self.per_cone = per_cone
        self.kind = kind
        self.realizations = realizations
        self.seed = seed
        self.max_neighbors = max_neighbors
        self.n_jobs = n_jobs
        self._X = np.empty((0, 0))
        self._seeds: list[int] = []
        self._edges = np.empty((0, 2), dtype=np.int64)
        self._probabilities = np.empty(0)

    def _cone_graph(self, seed: int | None) -> ConeGraph:
        return ConeGraph(
            cones=self.cones,
            per_cone=self.per_cone,
            kind=self.kind,
            seed=seed,
            max_neighbors=self.max_neighbors,
            n_jobs=self.n_jobs,
        )

    def build(self, X: ArrayLike) -> None:
        """Builds every realization on the points X and counts its edges."""
        X = utils.as_points(X)
        rows, dimensions = X.shape
        if self.max_neighbors <= 0 or self.max_neighbors >= rows - 1:
            candidates = utils.as_edges([])
        else:
            candidates = utils._knn_pairs(X, self.max_neighbors, n_jobs=self.n_jobs)

        state = np.random.SeedSequence(self.seed).generate_state(self.realizations)
        self._seeds = [int(seed) for seed in state]
        found = []
        for seed in self._seeds:
            axes = np.ascontiguousarray(self._cone_graph(seed).cone_axes(dimensions))
            graph = nglGraph()
            graph._build_cones(X, axes, self.per_cone, self.kind == "theta", candidates)
            found.append(graph.edges())

        # Counting edges as single integers is much faster than as rows
        found = np.concatenate(found)
        keys, counts = np.unique(found[:, 0] * rows + found[:, 1], return_counts=True)
        self._X = X
        self._edges = utils.as_edges(np.column_stack(np.divmod(keys, rows)))
        self._probabilities = counts / self.realizations

    def seeds(self) -> list[int]:
        """Returns the seed of each realization from the last build, so
        ``ConeGraph(seed=...)`` can rebuild any of them."""
        return self._seeds

    def edges(self) -> NDArray[np.int64]:
        """Returns every edge of any realization, as an (E, 2) array with
        column 0 < column 1, sorted lexicographically."""
        return self._edges

    def probabilities(self) -> NDArray[np.float64]:
        """Returns the fraction of realizations containing each edge from
        edges(), in the same order."""
        return self._probabilities

    def draw(self, seed: int | None = None) -> ConeGraph:
        """Builds one realization, with cone axes from ``seed``, on the same
        points."""
        graph = self._cone_graph(seed)
        graph.build(self._X)
        return graph
