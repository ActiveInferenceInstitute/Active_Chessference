"""Chess as Generalized Notation Notation (GNN) generative models for active inference."""

from importlib import metadata

try:
    __version__ = metadata.version("gnn-chess")
except metadata.PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
