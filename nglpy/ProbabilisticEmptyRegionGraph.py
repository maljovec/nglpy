"""
Probabilistic empty region graphs, which give each candidate edge a
probability instead of keeping or removing it.
"""

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nglpy import utils

from ._ngl import _blocking_scales
from .PrebuiltGraph import PrebuiltGraph


class ProbabilisticEmptyRegionGraph:
    """An empty region graph whose edges each have a probability, as in
    section 7.3.1.2 of D. Maljovec's dissertation, Topological Models for
    Safety Analysis, and Correa and Lindstrom's stochastic empty region graphs
    (2011).

    Every candidate edge gets a blocking scale: how far the empty region's
    width can grow before one of the points near the edge blocks it. A
    distribution over the region's width turns that into a probability, and
    ``draw`` builds graphs from the probabilities. Only strict graphs are
    supported: a relaxed graph's blockers depend on which edges it keeps.
    """

    def __init__(
        self,
        *,
        beta: float = 1,
        p: float = 2.0,
        model: Literal["ramp", "logistic"] = "ramp",
        low: float = 0.6,
        high: float = 1.4,
        steepness: float = 10,
        max_neighbors: int = -1,
        n_jobs: int | None = -1,
        **kwargs: object,
    ) -> None:
        """
        Constructor for the Probabilistic Empty Region Graph class that takes
        several keyword only arguments and configures a graph that can be
        applied to different datasets.

        Parameters
        ----------
        beta, p : float
            The empty region's size and shape, as for EmptyRegionGraph.
        model : {"ramp", "logistic"}
            How an edge's blocking scale s becomes its probability. "ramp"
            (the default) rises linearly from 0 at s = low to 1 at s = high,
            as if the region's width were drawn uniformly between low and high
            times its usual width; it is bounded, so edges far from the graph
            never appear. "logistic" is the dissertation's Eq. 7.10,
            1 / (1 + exp(-steepness (s - 1))), which is never quite 0.
        low, high : float
            Where the ramp starts and ends, as multiples of the region's width;
            1 is the usual empty region graph.
        steepness : float
            The logistic's steepness; larger is closer to the usual graph.
        max_neighbors : int
            How many nearest neighbors of each point become candidate edges
            and blockers, as for EmptyRegionGraph; -1 (the default) or any
            value of 0 or less uses every pair.
        n_jobs : int or None
            The number of parallel jobs for the k-nearest neighbor search, as
            for EmptyRegionGraph.

        kwargs
            Forward-compatible catch-all dictionary that will allow us to throw
            a warning for every named parameter not available in this version.

        Returns
        -------
        None

        """
        utils.consume_extra_args(False, **kwargs)
        if not (math.isfinite(beta) and beta > 0):
            raise ValueError(f"beta must be a positive, finite number, got {beta}")
        if not p > 0:
            raise ValueError(f"p must be a positive number, got {p}")
        if model not in ("ramp", "logistic"):
            raise ValueError(f'model must be "ramp" or "logistic", got {model!r}')
        if not 0 <= low < high:
            raise ValueError(f"need 0 <= low < high, got low={low}, high={high}")
        if not steepness > 0:
            raise ValueError(f"steepness must be positive, got {steepness}")

        self.beta = beta
        self.p = p
        self.model = model
        self.low = low
        self.high = high
        self.steepness = steepness
        self.max_neighbors = max_neighbors
        self.n_jobs = n_jobs
        self._X = np.empty((0, 0))
        self._pairs = np.empty((0, 2), dtype=np.int64)
        self._scales = np.empty(0)

    def build(self, X: ArrayLike) -> None:
        """Computes every candidate edge's blocking scale for the points X."""
        X = utils.as_points(X)
        rows = X.shape[0]
        if self.max_neighbors <= 0 or self.max_neighbors >= rows - 1:
            candidates = utils.as_edges([])
        else:
            candidates = utils._knn_pairs(X, self.max_neighbors, n_jobs=self.n_jobs)
        self._X = X
        self._pairs, self._scales = _blocking_scales(X, self.beta, self.p, candidates)

    def blocking_scales(self) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """
        Returns every candidate edge as an (E, 2) array with column 0 <
        column 1, and how far the region's width can grow before the edge is
        blocked: the edges at or above 1 form the usual (open) empty region
        graph, and infinity means nothing can block the edge.
        """
        return self._pairs, self._scales

    def _probabilities(self, scales: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.model == "ramp":
            return np.clip((scales - self.low) / (self.high - self.low), 0, 1)
        with np.errstate(over="ignore"):
            return 1 / (1 + np.exp(-self.steepness * (scales - 1)))

    def edges(self) -> NDArray[np.int64]:
        """Returns the edges with a nonzero probability, as an (E, 2) array."""
        return self._pairs[self._probabilities(self._scales) > 0]

    def probabilities(self) -> NDArray[np.float64]:
        """Returns the probability of each edge from edges(), in the same
        order."""
        probabilities = self._probabilities(self._scales)
        return probabilities[probabilities > 0]

    def draw(self, seed: int | None = None, independent: bool = False) -> PrebuiltGraph:
        """
        Draws a graph from the edge probabilities and returns it built on the
        same points.

        By default one threshold is drawn for the whole graph and every edge
        whose probability reaches it is kept (Correa and Lindstrom's Eq. 16):
        each draw is then the empty region graph for one region width, and
        draws are nested. With ``independent=True`` each edge is kept or left
        out on its own coin flip instead; edges appear just as often, but a
        draw is generally not an empty region graph.
        """
        rng = np.random.default_rng(seed)
        edges, probabilities = self.edges(), self.probabilities()
        if independent:
            keep = rng.random(len(probabilities)) < probabilities
        else:
            keep = probabilities >= 1 - rng.random()
        graph = PrebuiltGraph(edges=edges[keep])
        graph.build(self._X)
        return graph
