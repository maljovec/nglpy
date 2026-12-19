"""
Cone graphs: Yao and Theta graphs, which split the space around each point
into cones and keep a few neighbors in each.
"""

import functools
import warnings
from typing import Literal, SupportsInt, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from samply import domains, strategies

from nglpy import utils

from ._ngl import nglGraph


class ConeGraph(nglGraph):
    """A neighborhood graph that splits the space around each point into cones
    and keeps a few neighbors in each, as in section 7.2 of D. Maljovec's
    dissertation, Topological Models for Safety Analysis.
    """

    def __init__(
        self,
        *,
        cones: int | None = None,
        per_cone: int = 1,
        kind: Literal["yao", "theta"] = "yao",
        axes: ArrayLike | None = None,
        seed: int | None = 0,
        max_neighbors: int = -1,
        n_jobs: int | None = -1,
        **kwargs: object,
    ) -> None:
        """
        Constructor for the Cone Graph class that takes several keyword only
        arguments and configures a Graph object that can be applied to
        different datasets.

        Parameters
        ----------
        cones : int, optional
            How many cones split the space around each point; by default twice
            the data's number of dimensions. With as many cones as dimensions
            or fewer, some directions are 90 degrees or more from every axis,
            so a warning is raised. The axes are spread evenly over the unit
            sphere (a centroidal Voronoi tessellation of it, from samply), so
            the cones are nearly the same size, and a neighbor belongs to the
            cone whose axis is closest to it in angle. samply can change those
            axes in a new minor release, which changes the graph for a given
            seed. Ignored when axes are given.
        per_cone : int
            How many neighbors each cone keeps.
        kind : {"yao", "theta"}
            Which neighbors a cone keeps: the nearest ("yao"), or those whose
            projection onto the cone's axis is shortest ("theta").
        axes : array_like, optional
            The cones' axes as a (cones, D) array of directions, instead of
            generating them. Each row is scaled to unit length.
        seed : int or None
            The seed for the axes' orientation: every seed turns the same evenly
            spread axes by its own random rotation, which keeps the cones'
            sizes, so the same seed gives the same graph. None picks a new
            orientation on every build. Ignored when axes are given.
        max_neighbors : int
            How many nearest neighbors of each point are considered before
            the cones choose among them. The default of -1, any value of 0 or
            less, or a value of at least the number of points minus one
            considers every point.
        n_jobs : int or None
            The number of parallel jobs scikit-learn uses for the k-nearest
            neighbor search when max_neighbors limits the candidates. The
            default of -1 uses every core.

        kwargs
            Forward-compatible catch-all dictionary that will allow us to throw
            a warning for every named parameter not available in this version.

        Returns
        -------
        None

        """

        super().__init__()
        utils.consume_extra_args(False, **kwargs)

        if kind not in ("yao", "theta"):
            raise ValueError(f'kind must be "yao" or "theta", got {kind!r}')
        if per_cone < 1:
            raise ValueError(f"per_cone must be at least 1, got {per_cone}")
        if axes is None:
            if cones is not None and cones < 1:
                raise ValueError(f"cones must be at least 1, got {cones}")
            self.axes = None
        else:
            given = np.asarray(axes, dtype=np.float64)
            if given.ndim != 2 or len(given) == 0:
                raise ValueError(f"axes must be a (cones, D) array, got {given.shape}")
            lengths = np.linalg.norm(given, axis=1, keepdims=True)
            if not np.isfinite(given).all() or (lengths == 0).any():
                raise ValueError("axes must be finite and nonzero")
            self.axes = given / lengths
            cones = len(given)

        self.cones = cones
        self.per_cone = per_cone
        self.kind = kind
        self.seed = seed
        self.max_neighbors = max_neighbors
        self.n_jobs = n_jobs

    def cone_axes(self, dimensions: int) -> NDArray[np.float64]:
        """
        Returns the cones' axes for data with the given number of dimensions,
        as a (cones, dimensions) array of unit vectors.
        """
        if self.axes is not None:
            if self.axes.shape[1] != dimensions:
                raise ValueError(
                    f"axes have {self.axes.shape[1]} dimensions but the data "
                    f"has {dimensions}"
                )
            axes = self.axes
        else:
            if dimensions < 1:
                raise ValueError("generating cone axes needs at least one dimension")
            cones = 2 * dimensions if self.cones is None else self.cones
            axes = _spread_axes(cones, dimensions) @ _rotation(dimensions, self.seed).T
        if len(axes) <= dimensions:
            warnings.warn(
                f"{len(axes)} cones in {dimensions} dimensions leave some "
                "directions 90 degrees or more from every axis; use at least "
                f"{dimensions + 1}",
                UserWarning,
                stacklevel=3,
            )
        return axes

    def build(self, X: ArrayLike) -> None:
        X = utils.as_points(X)
        rows, dimensions = X.shape

        max_neighbors = self.max_neighbors
        if max_neighbors <= 0 or max_neighbors >= rows - 1:
            edges = utils.as_edges([])
        else:
            edges = utils._knn_pairs(X, max_neighbors, n_jobs=self.n_jobs)

        axes = np.ascontiguousarray(self.cone_axes(dimensions))
        self._build_cones(X, axes, self.per_cone, self.kind == "theta", edges)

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


@functools.cache
def _spread_axes(cones: int, dimensions: int) -> NDArray[np.float64]:
    """Cone axes spread evenly over the unit sphere: a centroidal Voronoi
    tessellation of it, which makes the cones nearly the same size. It is
    computed once per process for each count and dimension, since it takes
    up to a few seconds."""
    axes = strategies.cvt(cones, domains.Sphere(dimensions), rng=0)
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    axes.setflags(write=False)
    return axes


def _rotation(dimensions: int, seed: int | None) -> NDArray[np.float64]:
    """A random rotation (or reflection) of the given dimension, uniformly
    distributed over all of them, from the QR decomposition of a Gaussian
    matrix with the signs of R's diagonal moved into Q"""
    q, r = np.linalg.qr(
        np.random.default_rng(seed).normal(size=(dimensions, dimensions))
    )
    return q * np.sign(np.diag(r))
