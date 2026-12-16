"""
This module abstracts some of the ugliness of interfacing with C++
from Python by providing an easy-to-use interface to the
Neighborhood Graph Library (NGL) originally developed by Carlos
Correa.
"""

from typing import SupportsInt, overload

from numpy.typing import ArrayLike

from nglpy import utils

from ._ngl import nglGraph


class PrebuiltGraph(nglGraph):
    """A neighborhood graph that represents the connectivity of a given
    data matrix.

    Attributes:
        None
    """

    def __init__(self, edges: ArrayLike | None = None, **kwargs: object) -> None:
        """
        Constructor for the Prebuilt Graph class that takes a list of edges
        and as such should only be used for one dataset.

        Parameters
        ----------
        edges : list[tuple(int,int)]
            The predefined list of edges connecting a point set

        kwargs
            Forward-compatible catch-all dictionary that will allow us to throw
            a warning for every named parameter not available in this version.

        Returns
        -------
        None

        """

        super().__init__()
        # kwargs binds to fail_on_missing, so unknown arguments are silently
        # dropped instead of warned about; left as is to keep behavior unchanged
        utils.consume_extra_args(kwargs)  # ty: ignore[invalid-argument-type]
        # Not self.edges, which would shadow the edges() method
        self._input_edges = edges

    def build(self, X: ArrayLike) -> None:
        X = utils.as_points(X)
        edges = utils.unique_edges(utils.as_edges(self._input_edges))
        self._build(X, "none", 0, edges)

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
            return list(super(PrebuiltGraph, self).get_neighbors(int(idx)))
