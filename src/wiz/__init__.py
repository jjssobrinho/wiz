"""wiz: a seismic processing framework built around a flexible trace format."""
from .dataset import (DEFAULT_VECTOR, DTYPES, WIZ_VERSION, Dataset, DatasetWriter, WizError,
                      upgrade)
from .su import su2wiz, wiz2su

__version__ = "0.2.0"


def open(path, mode: str = "r") -> Dataset:  # noqa: A001
    """Open an existing wiz dataset (mode 'r' or 'r+')."""
    return Dataset.open(path, mode)


__all__ = ["DEFAULT_VECTOR", "DTYPES", "WIZ_VERSION", "Dataset", "DatasetWriter", "WizError",
           "open", "su2wiz", "upgrade", "wiz2su"]
