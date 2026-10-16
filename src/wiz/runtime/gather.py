"""Data units that flow between modules (Gather) and their static description (StreamInfo)."""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from ..dataset import DEFAULT_VECTOR, WizError


@dataclass
class Gather:
    """A group of traces moving through a flow.

    key      primary-key value(s) shared by every trace, or None for an
             ungrouped chunk of traces
    headers  attribute name -> array of length ntr
    vectors  vector name -> float32 samples, shape (ntr, nt); at least one.
             A bare array is accepted as shorthand for {"TRACE": array}.
    attachments  name -> anything a module wants a later module to have for this
             gather (e.g. "domains": the original traces' attributes stashed by a
             forward transform for its inverse). Never headers, never written by
             `out`; the flow carries them to a module's output gathers of the same key.
    """
    key: tuple | None
    headers: dict[str, np.ndarray]
    vectors: dict[str, np.ndarray]
    attachments: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.vectors, np.ndarray):
            self.vectors = {DEFAULT_VECTOR: self.vectors}
        self.validate()

    @property
    def ntr(self) -> int:
        return next(iter(self.vectors.values())).shape[0]

    @property
    def nt(self) -> int:
        return next(iter(self.vectors.values())).shape[1]

    def validate(self) -> None:
        """Check the gather is internally consistent; raise WizError if not."""
        if self.key is not None and not isinstance(self.key, tuple):
            raise WizError(f"gather key must be a tuple or None, got {type(self.key).__name__}")
        if not isinstance(self.vectors, dict) or not self.vectors:
            raise WizError(f"gather {self.key}: needs at least one vector")
        shape = None
        for name, v in self.vectors.items():
            if not isinstance(v, np.ndarray) or v.ndim != 2:
                raise WizError(f"gather {self.key}: vector {name} must be a 2-D array "
                               f"(ntr, nt), got {getattr(v, 'shape', type(v).__name__)}")
            if v.dtype != np.float32:
                raise WizError(f"gather {self.key}: vector {name} must be float32, got {v.dtype}")
            if shape is not None and v.shape != shape:
                raise WizError(f"gather {self.key}: vector {name} has shape {v.shape}, "
                               f"other vectors {shape}")
            shape = v.shape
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
                      {k: v[index] for k, v in self.vectors.items()}, dict(self.attachments))


@dataclass
class StreamInfo:
    """What a stream will look like, known at validation time before data moves.

    attributes  name -> spec, as in meta.json ({"type": "f32", "units": "ms", ...})
    sort_keys   order of traces in the stream ("-key" = descending), or None if unknown
    grouped     True if gathers are real gathers (one key value each),
                False if they are arbitrary chunks of traces
    vectors     vector name -> spec ({"type": "f32"}); default {"TRACE": ...}
    removed     vector name -> where it left the stream (e.g. "step 3 (qcamp)"),
                so a later reference can say who removed it
    origins     attribute or vector name -> where it entered the stream:
                {"file": path} for an input, else {"module": label, "path": job,
                "line": n} ("step": n instead of path/line outside job files).
                Attribute and vector names never collide (lower vs upper case).
    domains     stack of the forward transforms still open (innermost last): each
                {"id", "program", "axis", "key", "attributes", "sort_keys",
                "grouped", "origins"} describes the stream before it, which the
                matching inverse restores
    written     wiz datasets that out writes earlier in the flow (complete only when
                the flow ends): resolved path -> {"by", "attributes", "sort_keys",
                "nt", "dt"}, so a later geometry= can name one statically
    """
    nt: int
    dt: float
    t0: float | None
    attributes: dict[str, dict] = field(default_factory=dict)
    sort_keys: list[str] | None = None
    grouped: bool = False
    vectors: dict[str, dict] = field(default_factory=lambda: {DEFAULT_VECTOR: {"type": "f32"}})
    removed: dict[str, str] = field(default_factory=dict)
    origins: dict[str, dict] = field(default_factory=dict)
    domains: list[dict] = field(default_factory=list)
    written: dict[str, dict] = field(default_factory=dict)

    def has(self, name: str) -> bool:
        return name in self.attributes

    def missing(self, names: Iterable[str]) -> list[str]:
        """Names (a leading '-' is ignored) that are not attributes of the stream."""
        return [n for n in names if n.lstrip("-") not in self.attributes]

    def missing_vectors(self, names: Iterable[str]) -> list[str]:
        return [n for n in names if n not in self.vectors]

    def vector_problem(self, name: str) -> str:
        """Why a vector is not available, naming who removed it when known."""
        where = self.removed.get(name)
        have = ", ".join(self.vectors) or "none"
        if where:
            return f"vector {name} is not in the stream (removed by {where}); vectors: {have}"
        return f"no vector {name} in the stream; vectors: {have}"

    def replace(self, **changes) -> "StreamInfo":
        """Copy with some fields changed; dicts and lists are never shared."""
        changes.setdefault("attributes", copy.deepcopy(self.attributes))
        changes.setdefault("vectors", copy.deepcopy(self.vectors))
        changes.setdefault("removed", dict(self.removed))
        changes.setdefault("origins", copy.deepcopy(self.origins))
        changes.setdefault("domains", copy.deepcopy(self.domains))
        changes.setdefault("written", copy.deepcopy(self.written))

        if self.sort_keys is not None:
            changes.setdefault("sort_keys", list(self.sort_keys))
        return dataclasses.replace(self, **changes)
