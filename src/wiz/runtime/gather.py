"""Data units that flow between modules (Gather) and their static description (StreamInfo)."""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..dataset import WizError


@dataclass
class Gather:
    """A group of traces moving through a flow.

    key      primary-key value(s) shared by every trace, or None for an
             ungrouped chunk of traces
    headers  attribute name -> array of length ntr
    data     float32 samples, shape (ntr, nt)
    """
    key: tuple | None
    headers: dict[str, np.ndarray]
    data: np.ndarray

    def __post_init__(self):
        self.validate()

    @property
    def ntr(self) -> int:
        return self.data.shape[0]

    @property
    def nt(self) -> int:
        return self.data.shape[1]

    def validate(self) -> None:
        """Check the gather is internally consistent; raise WizError if not."""
        if self.key is not None and not isinstance(self.key, tuple):
            raise WizError(f"gather key must be a tuple or None, got {type(self.key).__name__}")
        if not isinstance(self.data, np.ndarray) or self.data.ndim != 2:
            raise WizError(f"gather {self.key}: data must be a 2-D array (ntr, nt), "
                           f"got {getattr(self.data, 'shape', type(self.data).__name__)}")
        if self.data.dtype != np.float32:
            raise WizError(f"gather {self.key}: data must be float32, got {self.data.dtype}")
        for name, col in self.headers.items():
            if not isinstance(col, np.ndarray) or col.shape != (self.ntr,):
                raise WizError(f"gather {self.key}: header {name!r} has shape "
                               f"{getattr(col, 'shape', None)}, expected ({self.ntr},)")

    def subset(self, index) -> "Gather":
        """Traces selected by a slice, integer index array or boolean mask."""
        if isinstance(index, (int, np.integer)):
            index = [index]
        if not isinstance(index, slice):
            index = np.asarray(index)
        return Gather(self.key, {k: v[index] for k, v in self.headers.items()},
                      self.data[index])


@dataclass
class StreamInfo:
    """What a stream will look like, known at validation time before data moves.

    attributes  name -> spec, as in meta.json ({"type": "f32", "units": "ms", ...})
    sort_keys   order of traces in the stream ("-key" = descending), or None if unknown
    grouped     True if gathers are real gathers (one key value each),
                False if they are arbitrary chunks of traces
    """
    nt: int
    dt: float
    t0: float | None
    attributes: dict[str, dict] = field(default_factory=dict)
    sort_keys: list[str] | None = None
    grouped: bool = False

    def has(self, name: str) -> bool:
        return name in self.attributes

    def missing(self, names: Iterable[str]) -> list[str]:
        """Names (a leading '-' is ignored) that are not attributes of the stream."""
        return [n for n in names if n.lstrip("-") not in self.attributes]

    def replace(self, **changes) -> "StreamInfo":
        """Copy with some fields changed; the attributes dict is never shared."""
        changes.setdefault("attributes", copy.deepcopy(self.attributes))
        if self.sort_keys is not None:
            changes.setdefault("sort_keys", list(self.sort_keys))
        return dataclasses.replace(self, **changes)
