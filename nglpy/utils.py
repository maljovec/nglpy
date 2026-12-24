"""
Utility library for NGLPy
"""

import warnings

import numpy as np
import sklearn.neighbors
from numpy.typing import ArrayLike, NDArray


def consume_extra_args(fail_on_missing: bool = False, **kwargs: object) -> None:
    """
    Supports forward compatibility.

    This helper function will take all of the extra arguments not currently
    used by a calling function/environment, and print a warning to standard
    error letting them know they are using an unsupported feature passed into a
    function.

    Parameters
    ----------
    fail_on_missing : bool
      A flag specifying whether missing arguments should throw a warning
      (False) or an exception (True)
    kwargs : dict
      A dictionary of keyword arguments not used by an existing interface.

    Returns
    -------
    None

    """
    for kw in kwargs:
        msg = f"Warning: the current version of nglpy does not accept {kw}. "
        if fail_on_missing:
            raise NotImplementedError(msg)
        else:
            msg += "It will be ignored."
            warnings.warn(msg, UserWarning, stacklevel=3)


def as_points(X: ArrayLike) -> NDArray[np.float64]:
    """
    Returns X as the C-contiguous float64 (N, D) array the C++ graph reads.

    Parameters
    ----------
    X : array_like
      An N-by-D data matrix.

    Returns
    -------
    numpy.ndarray

    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    # An empty list has no rows to say how many dimensions it has
    if X.ndim == 1 and X.size == 0:
        X = X.reshape(0, 0)
    if X.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got shape {X.shape}")
    # NaN never lies inside a region, so it would connect to every point
    if not np.isfinite(X).all():
        raise ValueError("X must not contain NaN or infinite values")
    return X


def as_edges(edges: ArrayLike) -> NDArray[np.int64]:
    """
    Returns edges as the C-contiguous int64 (E, 2) array the C++ graph reads.

    Parameters
    ----------
    edges : array_like
      A sequence of (i, j) integer index pairs, or an empty sequence.

    Returns
    -------
    numpy.ndarray

    """
    edges = np.asarray(edges)
    if edges.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(
            f"edges must be an (E, 2) array of index pairs, got shape {edges.shape}"
        )
    if not np.issubdtype(edges.dtype, np.integer):
        raise ValueError(f"edges must hold integer indices, got {edges.dtype}")
    return np.ascontiguousarray(edges, dtype=np.int64)


def unique_edges(edges: NDArray[np.int64]) -> NDArray[np.int64]:
    """
    Drops repeated undirected edges, keeping the first occurrence of each
    pair in its original order and orientation.

    Parameters
    ----------
    edges : numpy.ndarray
      An (E, 2) integer array of index pairs.

    Returns
    -------
    numpy.ndarray

    """
    if len(edges) == 0:
        return as_edges(edges)
    lo = edges.min(axis=1)
    hi = edges.max(axis=1)
    # numpy >= 2.5 needs Python 3.12, and its ndarray.max stub fails to resolve
    # when ty checks against Python 3.11
    keys = lo * (int(hi.max()) + 1) + hi  # ty: ignore[invalid-argument-type]
    _, first = np.unique(keys, return_index=True)
    return as_edges(edges[np.sort(first)])


def knn_edges(
    X: NDArray[np.floating], k: int, n_jobs: int | None = -1
) -> NDArray[np.int64]:
    """
    Returns the k-nearest-neighbor edges that graph pruning starts from,
    without self loops or repeated undirected edges.

    Parameters
    ----------
    X : numpy.ndarray
      An (N, D) array of points.
    k : int
      The number of neighbors to find for each point, not counting the point
      itself.
    n_jobs : int or None
      The number of parallel jobs for scikit-learn's search; -1, the default,
      uses every core.

    Returns
    -------
    numpy.ndarray

    """
    edges = _knn_pairs(X, k, n_jobs=n_jobs)
    return unique_edges(edges[edges[:, 0] != edges[:, 1]])


def _knn_pairs(
    X: NDArray[np.floating], k: int, n_jobs: int | None = -1
) -> NDArray[np.int64]:
    """
    Returns each point paired with each of its k nearest neighbors and with
    itself, repeats included; the C++ build drops self loops and repeats.
    """
    # Each point comes back as its own nearest neighbor, so ask for one more
    knn = sklearn.neighbors.NearestNeighbors(n_neighbors=k + 1, n_jobs=n_jobs)
    # Squared distances underflow or overflow at extreme coordinate scales, so
    # search with the largest coordinate brought near 1 by a power of two, as
    # the C++ pruning does; that is exact, so ordinary scales are unchanged
    _, exponent = np.frexp(np.abs(X).max(initial=0))
    X = np.ldexp(X, -exponent)
    knn.fit(X)
    neighbors = knn.kneighbors(X, return_distance=False)
    sources = np.repeat(np.arange(len(X)), neighbors.shape[1])
    return as_edges(np.column_stack((sources, neighbors.ravel())))
