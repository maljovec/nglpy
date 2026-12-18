"""
This module abstracts some of the ugliness of interfacing with C++
from Python by providing an easy-to-use interface to the
Neighborhood Graph Library (NGL) originally developed by Carlos
Correa.
"""

import math
from typing import SupportsInt, overload

from numpy.typing import ArrayLike

from nglpy import utils

from ._ngl import nglGraph


class EmptyRegionGraph(nglGraph):
    """A neighborhood graph that represents the connectivity of a given
    data matrix.
    """

    def __init__(
        self,
        *,
        max_neighbors: int = -1,
        relaxed: bool = False,
        open_regions: bool = False,
        both_endpoints: bool = False,
        beta: float = 1,
        p: float = 2.0,
        n_jobs: int | None = -1,
        **kwargs: object,
    ) -> None:
        """
        Constructor for the Empty Region Graph class that takes several keyword
        only arguments and configures a Graph object that can be applied to
        different datasets.

        This helper function will take all of the extra arguments not currently
        used by a calling function/environment, and print a warning to standard
        error letting them know they are using an unsupported feature passed into a
        function.

        Parameters
        ----------
        max_neighbors : int
            How many nearest neighbors of each point become candidate edges
            before pruning; it is not a cap on a point's final number of
            neighbors. A pair is a candidate if either point is among the
            other's max_neighbors nearest neighbors, and edges are kept
            symmetrically, so a point can end up with more neighbors than
            this. The default of -1, any value of 0 or less, or a value of at
            least the number of points minus one makes every pair a candidate
            and gives the exact graph. Smaller values build much faster, but a
            pair that is never a candidate can't become an edge, so too small
            a value drops edges of the exact graph, especially in higher
            dimensions.
        relaxed : bool
            Determines whether the relaxed graph (as determined by Correa and
            Lindstrom's algorithm) should be computed. A relaxed edge
            satisifies the empty region criteria from the perspective of one
            endpoint, whereas a strict edge satisfies this criteria from the
            perspective of both endpoints.
        open_regions : bool
            Whether a point exactly on the boundary of an edge's empty region
            leaves the edge in place. By default (False) the region is closed
            and such a point blocks the edge, so a square keeps neither of its
            diagonals and edges never cross. True makes the region open, as in
            Correa and Lindstrom (2011), so a square keeps both diagonals.
        both_endpoints : bool
            Only matters for strict graphs built with max_neighbors. By
            default (False) each point tests its candidate edges against its
            own candidates, and an edge is kept if either endpoint's test
            passes: the symmetric graph of Correa and Lindstrom (2011). True
            also tests each edge against the other endpoint's candidates, so
            fewer edges survive that the exact graph rejects, at roughly twice
            the cost of pruning.
        beta : float
            A positive value working in conjunction with the p value to specify
            the size and shape of the empty region required around a valid
            edge. Roughly, beta is a size parameter and p is a shape parameter.
            For p values less than one, beta is inversely proportional to
            the size of the empty region, and for p values greater than one,
            beta is directly proportional to the size of the empty region.
            When p is one, the beta parameter is irrelevant.

            For an interactive example of how these values interact, see:
            http://www.cs.utah.edu/~maljovec/bpSkeleton.html
        p : float
            The norm of the balls whose intersection is the empty region,
            setting its shape while beta sets its size: 2 (the default) is the
            classic beta-skeleton, 1 gives a diamond, and ``math.inf`` a box.
            Any positive value works. The shape is measured around the edge, so
            rotating the data doesn't change the graph. For p values less than
            one, beta is inversely proportional to the size of the empty
            region, and for p values greater than one, beta is directly
            proportional to it. When p is one, beta is irrelevant.

            For an interactive example of how these values interact, see:
            http://www.cs.utah.edu/~maljovec/bpSkeleton.html
        n_jobs : int or None
            The number of parallel jobs scikit-learn uses for the k-nearest
            neighbor search when max_neighbors limits the candidates. The
            default of -1 uses every core; pass 1 (or another small number)
            when you already run several graph builds in parallel.

        kwargs
            Forward-compatible catch-all dictionary that will allow us to throw
            a warning for every named parameter not available in this version.

        Returns
        -------
        None

        """

        super().__init__()
        utils.consume_extra_args(False, **kwargs)

        self.max_neighbors = max_neighbors
        self.relaxed = relaxed
        self.open_regions = open_regions
        self.both_endpoints = both_endpoints
        if not (math.isfinite(beta) and beta > 0):
            raise ValueError(f"beta must be a positive, finite number, got {beta}")
        self.beta = beta
        if not p > 0:
            raise ValueError(f"p must be a positive number, got {p}")
        self.p = p
        self.n_jobs = n_jobs

    def build(self, X: ArrayLike) -> None:
        X = utils.as_points(X)
        rows = X.shape[0]

        # By default, and whenever max_neighbors reaches every other point,
        # every pair is a candidate
        max_neighbors = self.max_neighbors
        if max_neighbors <= 0 or max_neighbors >= rows - 1:
            # Let the C++ side worry about this, do not build the knn in
            # python for a fully connected graph
            edges = utils.as_edges([])
        else:
            edges = utils._knn_pairs(X, max_neighbors, n_jobs=self.n_jobs)

        if self.relaxed:
            graph = "relaxed beta skeleton"
        else:
            graph = "beta skeleton"

        self._build(
            X,
            graph,
            self.beta,
            edges,
            open_regions=self.open_regions,
            p=self.p,
            both_endpoints=self.both_endpoints,
        )

    @overload
    def neighbors(self, idx: None = None) -> dict[int, tuple[int, ...]]: ...

    @overload
    def neighbors(self, idx: SupportsInt) -> list[int]: ...

    def neighbors(
        self, idx: SupportsInt | None = None
    ) -> dict[int, tuple[int, ...]] | list[int]:
        """Returns the list of neighbors associated to a particular
        index in the dataset, if one is provided, otherwise a full
        dictionary is provided relating each index to a set of
        connected indices.

        Args:
            idx: (optional) a single index of the point in the input
                data matrix for which we want to retrieve neighbors.

        Returns:
            A list of indices connected to either the provided input
            index, or a dictionary where the keys are the indices in the
            whole dataset and the values are sets of indices connected
            to the key index.
        """
        if idx is None:
            return dict(self.full_graph())
        else:
            return list(super().get_neighbors(int(idx)))
