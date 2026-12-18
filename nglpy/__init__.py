import importlib.metadata

from .ConeGraph import ConeGraph
from .EmptyRegionGraph import EmptyRegionGraph
from .PrebuiltGraph import PrebuiltGraph

__all__ = ["ConeGraph", "EmptyRegionGraph", "PrebuiltGraph"]

try:
    __version__ = importlib.metadata.version("nglpy")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover
    # Running from a source tree without installed metadata
    __version__ = "0+unknown"
