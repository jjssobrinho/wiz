"""Reading and writing datasets: the `in` and `out` modules."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..dataset import (DEFAULT_VECTOR, Dataset, DatasetWriter, WizError, _tmp_sibling,
                       is_vector_name)
from ..runtime import Gather, Module, Param, StreamInfo, register_module
from ..runtime.errors import ParamError
from ..select import combined_mask
from ..sorting import read_ordered, runs, sort_permutation
from ..su import SU_KEYS, SuFile, encode_su, su_dt_us

WIZ_ID = {"type": "i64", "hidden": True}


# ----------------------------------------------------------------------------
# input
# ----------------------------------------------------------------------------
def dataset_stream_info(ds: Dataset) -> StreamInfo:
    """The stream `in` would produce from a whole wiz dataset."""
    sort = list(ds.sorted_by) if ds.sorted_by else None
    return StreamInfo(nt=ds.nt, dt=ds.dt, t0=ds.t0, attributes=ds.attributes(hidden=True),
                      sort_keys=sort, grouped=bool(sort))


class _WizSource:
    def __init__(self, path: Path):
        self.ds = Dataset.open(path)
        self.ntr, self.nt, self.dt, self.t0 = self.ds.ntr, self.ds.nt, self.ds.dt, self.ds.t0
        self.sort_keys = self.ds.sorted_by
        self.attributes = self.ds.attributes(hidden=True)
        self.vector_names = list(self.ds.vectors())

    def columns(self, names) -> dict:
        return {n: self.ds.header(n) for n in names}      # memmaps, nothing copied

    def read(self, index, vector: str = DEFAULT_VECTOR):
        """(samples of one vector, headers) for a slice or an ascending index array."""
        vecs, hdr = self.ds.read(index, names=list(self.attributes), vectors=[vector])
        return vecs[vector], hdr


class _SuSource:
    def __init__(self, path: Path):
        self.su = SuFile(path)
        self.ntr, self.nt, self.dt, self.t0 = self.su.ntr, self.su.nt, self.su.dt, self.su.t0
        self.sort_keys = None
        self.attributes = {**self.su.attributes(), "wiz_id": dict(WIZ_ID)}
        self.vector_names = [DEFAULT_VECTOR]   # an SU file holds one sample array

    def columns(self, names) -> dict:
        names = list(names)
        cols = self.su.columns([n for n in names if n != "wiz_id"])
        if "wiz_id" in names:
            cols["wiz_id"] = np.arange(self.ntr, dtype=np.int64)
        return cols

    def read(self, index, vector: str = DEFAULT_VECTOR):
        """(data, headers) for a slice or an ascending index array."""
        data, hdr = self.su.read(index)
        ids = np.arange(index.start, index.stop) if isinstance(index, slice) else index
        hdr["wiz_id"] = np.asarray(ids, dtype=np.int64)  # same identity su2wiz assigns
        return data, hdr


def open_source(path: Path):
    """A reader for a wiz dataset (directory) or an SU file: columns() and read()."""
    return _WizSource(path) if path.is_dir() else _SuSource(path)


def source_info(src) -> StreamInfo:
    """The stream a source produces when read in full."""
    sort = list(src.sort_keys) if src.sort_keys else None
    return StreamInfo(nt=src.nt, dt=src.dt, t0=src.t0, attributes=dict(src.attributes),
                      sort_keys=sort, grouped=bool(sort))


@register_module
class In(Module):
    """Read traces from a wiz dataset or an SU file."""
    name = "in"
    is_source = True
    trace_behavior = "generating"
    params = (
        Param("file", "path", required=True,
              help="wiz dataset (directory) or SU file"),
        Param("select", "selector", multiple=True,
              help="list(key, v1, ...) or range(key, min, max[, step]); several are "
                   "ANDed (repeat select= or separate with ';')"),
        Param("chunk", "int", default=1000,
              help="traces per chunk when the input has no sort order"),
        Param("vector", "str", default=DEFAULT_VECTOR,
              help="the vector (sample array) of a wiz dataset to read"),
    )

    def validate(self, info):
        if self.values["chunk"] < 1:
            raise ParamError(self.name, "chunk", "parameter 'chunk': must be at least 1",
                             at_value=True)
        path = self.values["file"]
        if not path.exists():
            raise ParamError(self.name, "file", f"parameter 'file': {path} does not exist",
                             at_value=True)
        try:
            self.src = open_source(path)
        except WizError as e:
            raise ParamError(self.name, "file", f"parameter 'file': {e}",
                             at_value=True) from None
        vec = self.values["vector"]
        if vec not in self.src.vector_names:
            raise ParamError(self.name, "vector", f"parameter 'vector': {path} has no vector "
                             f"{vec!r} (vectors: {', '.join(self.src.vector_names)})",
                             at_value=True)
        out = source_info(self.src)
        for s in self.values["select"] or ():
            self.require_attributes(out, [s.key], param="select")
        return out

    def _selection(self, extra: list[str]) -> tuple[np.ndarray, dict]:
        """Indices of the selected traces, plus the requested columns (full length)."""
        sels = self.values["select"] or []
        names = list(dict.fromkeys([s.key for s in sels] + extra))
        cols = self.src.columns(names)
        if not sels:
            return np.arange(self.src.ntr), cols
        return np.flatnonzero(combined_mask(sels, cols, self.src.ntr)), cols

    def generate(self):
        return self._generate()

    def _generate(self, order: list[str] | None = None):
        """Selected traces as gathers; with order, sorted by those keys first.

        The permutation is computed on header columns only; samples are read
        one gather at a time (in ascending file order within the gather).
        """
        src = self.src
        group = order if order else src.sort_keys
        k0 = group[0].lstrip("-") if group else None
        need = [k.lstrip("-") for k in order] if order else ([k0] if k0 else [])
        idx, cols = self._selection(need)
        file = self.values["file"]
        if self.values["select"]:
            self.log.info("%s: %s: %d of %d traces selected", self.name, file, len(idx), src.ntr)
            if len(idx) == 0:
                self.log.warning("%s: warning: the selection matched no traces", self.name)
        else:
            self.log.info("%s: %s: %d traces", self.name, file, src.ntr)

        vec = self.values["vector"]

        def read(index):
            return src.read(index, vec)

        if order:
            idx = idx[sort_permutation({k: np.asarray(cols[k])[idx] for k in need}, order)]
        if k0 is not None:
            keys = np.asarray(cols[k0])[idx]
            for run in runs(keys):
                data, hdr = read_ordered(read, idx[run])
                yield Gather((keys[run.start].item(),), hdr, data)
        else:
            step = self.values["chunk"]
            for a in range(0, len(idx), step):
                data, hdr = read_ordered(read, idx[a:a + step])
                yield Gather(None, hdr, data)


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------
@register_module
class Out(Module):
    """Write the stream to a wiz dataset or an SU file; gathers pass through."""
    name = "out"
    params = (
        Param("file", "path", required=True, help="output path"),
        Param("format", "str", choices=("wiz", "su"),
              help="wiz or su; default from the extension (.su), else wiz"),
        Param("drop", "keys", help="attributes to leave out"),
        Param("overwrite", "bool", default=False, help="replace an existing output"),
        Param("vector", "str", default=DEFAULT_VECTOR,
              help="vector name the samples are written under (wiz output)"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._writer = None     # DatasetWriter (wiz)
        self._su = None         # (tmp path, open file) (su)
        self.ntr = 0

    def validate(self, info):
        path = self.values["file"]
        fmt = self.values["format"] or ("su" if path.suffix.lower() == ".su" else "wiz")
        if not is_vector_name(self.values["vector"]):
            raise ParamError(self.name, "vector", f"parameter 'vector': "
                             f"{self.values['vector']!r} is not a valid vector name "
                             f"([A-Z][A-Z0-9_]*)", at_value=True)
        drop = self.values["drop"] or []
        if drop:
            self.require_attributes(info, drop, param="drop")
            if "wiz_id" in drop:
                raise ParamError(self.name, "drop", "parameter 'drop': wiz_id is managed by "
                                 "wiz and cannot be dropped", at_value=True)
        if not path.parent.is_dir():
            raise ParamError(self.name, "file", f"parameter 'file': directory "
                             f"{path.parent} does not exist", at_value=True)
        if path.exists() and not self.values["overwrite"]:
            raise ParamError(self.name, "file", f"parameter 'file': {path} already exists "
                             f"(set overwrite=true to replace it)", at_value=True)
        self.fmt, self.info = fmt, info
        self.names = [n for n in info.attributes if n not in drop]
        if fmt == "su":
            self.dt_us = su_dt_us(info.nt, info.dt)
            self.lost = [n for n in self.names if n not in SU_KEYS and n != "wiz_id"]
            self.names = [n for n in self.names if n in SU_KEYS]
        sort = []
        for k in info.sort_keys or []:  # keep the order prefix that survives the drop
            if k.lstrip("-") not in self.names:
                break
            sort.append(k)
        self.sorted_by = sort or None
        return info.replace()

    def _history(self) -> dict:
        job = str(Path(self.origin.path).resolve()) if self.origin else None
        mods = self.flow.modules if self.flow else [self]
        return {"op": "wiz run", "job": job, "flow": [m.job_line() for m in mods],
                "step": (self.step or 0) + 1}

    def _open(self) -> None:
        path, info = self.values["file"], self.info
        if self.fmt == "wiz":
            w = DatasetWriter(path, nt=info.nt, dt=info.dt, t0=info.t0,
                              sorted_by=self.sorted_by, overwrite=self.values["overwrite"])
            for n in self.names:
                if n == "wiz_id":
                    continue
                spec = dict(info.attributes[n])
                w.define(n, spec.pop("type"), spec.pop("units", None), **spec)
            w.add_history(**self._history())
            self._writer = w
        else:
            if self.lost:
                self.log.warning("%s: warning: attributes not representable in SU are "
                                 "not written: %s", self.name, ", ".join(self.lost))
            tmp = _tmp_sibling(path)
            self._su = (tmp, tmp.open("wb"))
            self._lossy = set()

    def process(self, g):
        if self._writer is None and self._su is None:
            self._open()
        missing = [n for n in self.names if n not in g.headers]
        if missing:
            raise WizError(f"gather {g.key} lacks attribute(s) {', '.join(missing)} "
                           f"announced by the stream")
        cols = {n: g.headers[n] for n in self.names}
        if self._writer is not None:
            self._writer.append({self.values["vector"]: g.data}, cols)
        else:
            rec = encode_su(cols, g.data, self.dt_us, self.info.t0, "<", self._lossy)
            self._su[1].write(rec.tobytes())
        self.ntr += g.ntr
        yield g

    def finish(self):
        if self._writer is None and self._su is None:
            self._open()  # empty stream: still write a valid, empty output
        path = self.values["file"]
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        else:
            tmp, f = self._su
            f.close()
            if self.ntr == 0:
                tmp.unlink()
                raise WizError("no traces to write: an SU file cannot be empty")
            os.replace(tmp, path)
            self._su = None
            if self._lossy:
                self.log.warning("%s: warning: values rounded to fit integer SU fields: %s",
                                 self.name, ", ".join(sorted(self._lossy)))
        self.log.info("%s: wrote %d traces to %s", self.name, self.ntr, path)
        return ()

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.abort()
            self._writer = None
        if self._su is not None:
            tmp, f = self._su
            f.close()
            tmp.unlink(missing_ok=True)
            self._su = None
