"""Shared fixtures."""
import builtins
import io
import pathlib

import numpy as np
import pytest

from wiz.su import SU_HEADER_BYTES


class _HeadOnly:
    """A file that may be read up to its first SU trace header, no further."""

    def __init__(self, f, path):
        self.f, self.path, self.n = f, path, 0

    def read(self, size=-1):
        if size is None or size < 0 or self.n + size > SU_HEADER_BYTES:
            raise AssertionError(f"read past the first SU header of {self.path}")
        self.n += size
        return self.f.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def close(self):
        self.f.close()


@pytest.fixture
def no_samples(monkeypatch):
    """Fail on any memmap, on opening a vector file, and on reading an SU file
    past its first header. Returns the list of paths opened."""
    opened = []
    real_open = builtins.open

    def guarded_open(file, mode="r", *a, **kw):
        p = pathlib.Path(file) if isinstance(file, (str, pathlib.PurePath)) else None
        if p is not None:
            opened.append(p)
            if p.parent.name == "vectors" or p.name == "traces.f32":
                raise AssertionError(f"static validation opened vector file {p}")
            if p.suffix == ".su" and "r" in mode:
                return _HeadOnly(real_open(file, mode, *a, **kw), p)
        return real_open(file, mode, *a, **kw)

    def no_memmap(*a, **kw):
        raise AssertionError(f"static validation memory-mapped {a[0] if a else kw}")

    def path_open(self, mode="r", *a, **kw):
        return guarded_open(self, mode, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(pathlib.Path, "open", path_open)
    monkeypatch.setattr(np, "memmap", no_memmap)
    return opened
