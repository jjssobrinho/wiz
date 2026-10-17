"""Reading and writing datasets: the `in` and `out` modules."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..dataset import (DEFAULT_VECTOR, Dataset, DatasetWriter, WizError, _tmp_sibling,
                       is_vector_name)
from ..expiry import expiry_time
from ..formatting import format_number
from ..runtime import Gather, Module, Param, StreamInfo, register_module
from ..runtime.effects import module_label
from ..runtime.errors import ParamError
from ..select import combined_mask
from ..sorting import read_ordered, runs, sort_permutation
from ..su import SU_KEYS, SuFile, SuLayout, encode_su, su_dt_us

WIZ_ID = {"type": "i64", "hidden": True}


# ----------------------------------------------------------------------------
# input
# ----------------------------------------------------------------------------
def dataset_stream_info(ds: Dataset) -> StreamInfo:
    """The stream `in` would produce from a whole wiz dataset."""
    sort = list(ds.sorted_by) if ds.sorted_by else None
    return StreamInfo(nt=ds.nt, dt=ds.dt, t0=ds.t0, attributes=ds.attributes(hidden=True),
                      sort_keys=sort, grouped=bool(sort), vectors=ds.vectors())


_COLUMN_CACHE: dict[tuple, np.ndarray] = {}
_COLUMN_CACHE_SIZE = 64


def header_column(ds: Dataset, name: str) -> np.ndarray:
    """One header column read into memory (not memory-mapped), cached by the
    file's path, mtime and size, for checks repeated on every edit."""
    from ..dataset import DTYPES, _column_path

    spec = ds.meta["attributes"][name]
    f = _column_path(ds.path, name, spec["type"])
    st = f.stat()
    key = (str(f.resolve()), st.st_mtime_ns, st.st_size)
    col = _COLUMN_CACHE.get(key)
    if col is None:
        col = np.fromfile(f, dtype=DTYPES[spec["type"]], count=ds.ntr)
        if len(_COLUMN_CACHE) >= _COLUMN_CACHE_SIZE:
            _COLUMN_CACHE.pop(next(iter(_COLUMN_CACHE)))
        _COLUMN_CACHE[key] = col
    return col


class _WizSource:

    def __init__(self, path: Path):
        self.ds = Dataset.open(path)
        self.ntr, self.nt, self.dt, self.t0 = self.ds.ntr, self.ds.nt, self.ds.dt, self.ds.t0
        self.sort_keys = self.ds.sorted_by
        self.attributes = self.ds.attributes(hidden=True)
        self.vector_names = list(self.ds.vectors())

    def columns(self, names) -> dict:
        return {n: self.ds.header(n) for n in names}      # memmaps, nothing copied

    def read(self, index, vectors, headers: bool = True):
        """({vector: samples}, headers) for a slice or an ascending index array."""
        return self.ds.read(index, names=list(self.attributes) if headers else [],
                            vectors=vectors)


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

    def read(self, index, vectors, headers: bool = True):
        """({"TRACE": samples}, headers) for a slice or an ascending index array."""
        data, hdr = self.su.read(index)
        ids = np.arange(index.start, index.stop) if isinstance(index, slice) else index
        hdr["wiz_id"] = np.asarray(ids, dtype=np.int64)  # same identity su2wiz assigns
        return {DEFAULT_VECTOR: data}, (hdr if headers else {})


class _SuLayoutSource:
    """An SU file seen through its layout only (static validation): no columns()
    or read(), and every SU field is listed as an attribute."""

    def __init__(self, path: Path):
        lay = SuLayout(path)
        self.ntr, self.nt, self.dt, self.t0 = lay.ntr, lay.nt, lay.dt, lay.t0
        self.sort_keys = None
        self.attributes = {**lay.attributes(), "wiz_id": dict(WIZ_ID)}
        self.vector_names = [DEFAULT_VECTOR]


def open_source(path: Path, static: bool = False):
    """A reader for a wiz dataset (directory) or an SU file: columns() and read().

    static: describe the source without reading samples or header values (a
    wiz dataset reads only meta.json, an SU file only its first header).
    """
    if path.is_dir():
        return _WizSource(path)
    return _SuLayoutSource(path) if static else _SuSource(path)


def source_info(src) -> StreamInfo:
    """The stream a source produces when read in full."""
    sort = list(src.sort_keys) if src.sort_keys else None
    return StreamInfo(nt=src.nt, dt=src.dt, t0=src.t0, attributes=dict(src.attributes),
                      sort_keys=sort, grouped=bool(sort),
                      vectors={v: {"type": "f32"} for v in src.vector_names})


def parse_merge(text: str) -> tuple[str, str, str]:
    """'vec(path, SOURCE, NEW)' -> (path, SOURCE, NEW)."""
    body = text.strip()
    if not (body.startswith("vec(") and body.endswith(")")):
        raise WizError(f"expected vec(path, SOURCE_VECTOR, NEW_NAME), got {text!r}")
    parts = [x.strip() for x in body[4:-1].split(",")]
    if len(parts) != 3 or not all(parts):
        raise WizError(f"vec() takes path, SOURCE_VECTOR, NEW_NAME, got {text!r}")
    path, source, new = parts
    for v in (source, new):
        if not is_vector_name(v):
            raise WizError(f"{v!r} is not a vector name (upper case: [A-Z][A-Z0-9_]*)")
    return path, source, new


class _Merge:
    """One merge=vec(...): vectors read from another dataset by trace index."""

    def __init__(self, text, path, src, source, new):
        self.text, self.path, self.src, self.source, self.new = text, path, src, source, new


@register_module
class In(Module):
    """Read traces from a wiz dataset or an SU file, optionally merging vectors of others."""
    name = "in"
    examples = (
        "in file=shots.wiz",
        "in file=shots.su select=list(fldr, 1, 10, 55)",
        "in file=shots.wiz merge=vec(model.wiz, TRACE, MODEL) match=fldr,tracf",
    )
    is_source = True
    trace_behavior = "generating"
    params = (
        Param("file", "path", required=True,
              help="wiz dataset (directory) or SU file"),
        Param("select", "selector", multiple=True,
              help="list(key, v1, ...) or range(key, min, max[, step]); several are "
                   "ANDed (repeat select= or separate with ';')"),
        Param("chunk", "int", default=1000, units="traces",
              help="traces per chunk when the input has no sort order"),
        Param("vectors", "vectors", help="vectors of the dataset to read (default: all)"),
        Param("merge", "str", multiple=True,
              help="vec(path, SOURCE_VECTOR, NEW_NAME): add a vector of another dataset "
                   "(wiz or SU, same traces), matched trace by trace"),
        Param("match", "keys",
              help="keys whose values must agree between merged datasets, trace by trace "
                   "(default: fldr,tracf)"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._idx = None

    def _fail(self, param, msg, index=0):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}", at_value=True,
                         index=index)

    def _path(self, text: str) -> Path:
        path = Path(text).expanduser()
        if self.base_dir is not None and not path.is_absolute():
            path = Path(self.base_dir) / path
        return path

    def validate(self, info):
        if self.values["chunk"] < 1:
            self._fail("chunk", "must be at least 1")
        path = self.values["file"]
        if not path.exists():
            self._fail("file", f"{path} does not exist")
        try:
            self.src = open_source(path, self.static)
        except WizError as e:
            self._fail("file", str(e))
        self.vec_names = self.values["vectors"] or list(self.src.vector_names)
        missing = [v for v in self.vec_names if v not in self.src.vector_names]
        if missing:
            self._fail("vectors", f"{path} has no vector(s) {', '.join(missing)} "
                                  f"(vectors: {', '.join(self.src.vector_names)})")
        out = source_info(self.src)
        out.vectors = {v: {"type": "f32"} for v in self.vec_names}
        out.origins = {n: {"file": str(path)} for n in [*out.attributes, *out.vectors]}
        for s in self.values["select"] or ():
            self.require_attributes(out, [s.key], param="select")
        self._check_selection()
        self._idx = None
        self.merges: list[_Merge] = []
        if self.values["merge"]:
            self._validate_merges(out)
        return out

    def _validate_merges(self, out: StreamInfo) -> None:
        """Static validation checks everything but the match key values."""
        match = self.values["match"] or ["fldr", "tracf"]
        self.require_attributes(out, match, param="match")
        if not self.static:
            idx, cols = self._selection(match)
            self._idx = idx            # reused by generate(): selection is done once
        for i, text in enumerate(self.values["merge"]):
            try:
                path_text, source, new = parse_merge(text)
            except WizError as e:
                self._fail("merge", str(e), i)
            path = self._path(path_text)
            if not path.exists():
                self._fail("merge", f"{path} does not exist", i)
            try:
                msrc = open_source(path, self.static)
            except WizError as e:
                self._fail("merge", str(e), i)
            label = f"vec({path_text}, {source}, {new})"
            if msrc.ntr != self.src.ntr:
                self._fail("merge", f"{label}: {path_text} has {msrc.ntr} traces, the "
                                    f"primary has {self.src.ntr}", i)
            if source not in msrc.vector_names:
                self._fail("merge", f"{label}: {path_text} has no vector {source} "
                                    f"(vectors: {', '.join(msrc.vector_names)})", i)
            if new in out.vectors:
                self._fail("merge", f"{label}: vector {new} already exists in the stream", i)
            lacking = [k for k in match if k not in msrc.attributes]
            if lacking:
                self._fail("merge", f"{label}: {path_text} has no match key(s) "
                                    f"{', '.join(lacking)} (match={','.join(match)})", i)
            if not self.static:
                self._check_match(label, path_text, idx, cols, msrc.columns(match), match, i)

            out.vectors[new] = {"type": "f32"}
            out.origins[new] = {"file": str(path)}
            self.merges.append(_Merge(text, path, msrc, source, new))

    def _check_selection(self) -> None:
        """With flow.header_checks (editors): warn if select= matches no trace.
        Reads only the selector keys' header columns of a wiz dataset; SU files,
        whose headers lie between the samples, are not checked."""
        sels = self.values["select"]
        if not (sels and self.flow is not None and self.flow.header_checks
                and isinstance(self.src, _WizSource)):
            return
        ds = self.src.ds
        cols = {s.key: header_column(ds, s.key) for s in sels}
        if not combined_mask(sels, cols, ds.ntr).any():
            self.warn(f"the selection matches none of the {ds.ntr} traces of {ds.path.name}",
                      "select", at_value=True)

    def _check_match(self, label, name, idx, cols, mcols, match, i) -> None:
        """Match keys must agree at every selected trace (the sort permutes both alike)."""
        if not len(idx):
            return
        differ = np.zeros(len(idx), dtype=bool)
        for k in match:
            differ |= np.asarray(cols[k])[idx] != np.asarray(mcols[k])[idx]
        if not differ.any():
            return
        j = int(idx[np.argmax(differ)])
        prim = " ".join(f"{k}={format_number(np.asarray(cols[k])[j])}" for k in match)
        other = " ".join(f"{k}={format_number(np.asarray(mcols[k])[j])}" for k in match)
        order = (f"sorted_by {','.join(self.src.sort_keys)}" if self.src.sort_keys
                 else "trace order")
        self._fail("merge", f"{label}: match keys differ at trace {j} (primary {prim}, "
                            f"{name} {other}); resort {name} to the primary's order "
                            f"({order}) or check match=", i)

    def _selection(self, extra: list[str]) -> tuple[np.ndarray, dict]:
        """Indices of the selected traces, plus the requested columns (full length)."""
        sels = self.values["select"] or []
        if self._idx is not None:
            return self._idx, self.src.columns(extra)
        names = list(dict.fromkeys([s.key for s in sels] + extra))
        cols = self.src.columns(names)
        if not sels:
            return np.arange(self.src.ntr), cols
        return np.flatnonzero(combined_mask(sels, cols, self.src.ntr)), cols

    def generate(self):
        return self._generate()

    def max_wiz_id(self) -> int | None:
        """The largest wiz_id of the input: its wiz_id column, or ntr - 1 for SU."""
        if self.src.ntr == 0:
            return -1
        ids = self.src.columns(["wiz_id"])["wiz_id"]
        return int(np.max(ids))

    def _read(self, index):
        """Primary vectors and headers plus merged vectors, for an ascending index."""
        vecs, hdr = self.src.read(index, self.vec_names)
        for m in self.merges:
            mv, _ = m.src.read(index, [m.source], headers=False)
            vecs[m.new] = mv[m.source]
        return vecs, hdr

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
        for m in self.merges:
            self.log.info("%s: merging %s from %s as %s", self.name, m.source, m.path, m.new)

        if order:
            idx = idx[sort_permutation({k: np.asarray(cols[k])[idx] for k in need}, order)]
        if k0 is not None:
            keys = np.asarray(cols[k0])[idx]
            for run in runs(keys):
                vecs, hdr = read_ordered(self._read, idx[run])
                yield Gather((keys[run.start].item(),), hdr, vecs)
        else:
            step = self.values["chunk"]
            for a in range(0, len(idx), step):
                vecs, hdr = read_ordered(self._read, idx[a:a + step])
                yield Gather(None, hdr, vecs)


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------
@register_module
class Out(Module):
    """Write the stream to a wiz dataset or an SU file; gathers pass through."""
    name = "out"
    examples = (
        "out file=result.wiz",
        "out file=model.su vector=MODEL",
        "out file=qc.wiz vectors=TRACE drop_attributes=wb_twt",
        "out file=scratch.wiz expire_days=7",
    )
    params = (
        Param("file", "path", required=True, help="output path"),
        Param("format", "str", choices=("wiz", "su"),
              help="wiz or su; default from the extension (.su), else wiz"),
        Param("drop_attributes", "keys", help="attributes to leave out"),
        Param("overwrite", "bool", default=True,
              help="replace an existing output (false: refuse)"),
        Param("vectors", "vectors", help="vectors to write (wiz output; default: all)"),
        Param("vector", "vector",
              help="the one vector an SU output exports (default: TRACE)"),
        Param("expire_days", "float", units="days",
              help="tag the dataset to expire this many days after the run; "
                   "`wiz clean DIR` deletes expired datasets (wiz output; default: "
                   "never expires)"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._writer = None     # DatasetWriter (wiz)
        self._su = None         # (tmp path, open file) (su)
        self.ntr = 0

    def validate(self, info):
        path = self.values["file"]
        fmt = self.values["format"] or ("su" if path.suffix.lower() == ".su" else "wiz")
        drop = self.values["drop_attributes"] or []
        if drop:
            self.require_attributes(info, drop, param="drop_attributes")
            if "wiz_id" in drop:
                raise ParamError(self.name, "drop_attributes", "parameter 'drop_attributes': "
                                 "wiz_id is managed by wiz and cannot be dropped",
                                 at_value=True)
        self._choose_vectors(info, fmt)
        days = self.values["expire_days"]
        if days is not None:
            if fmt != "wiz":
                raise ParamError(self.name, "expire_days", "parameter 'expire_days': only "
                                 "wiz datasets can carry an expiry, not SU files",
                                 at_value=True)
            if not days > 0:
                raise ParamError(self.name, "expire_days", "parameter 'expire_days': "
                                 "must be > 0", at_value=True)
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
            if self.left_out:
                self.warn(f"SU holds one vector; writing {self.out_vectors[0]}, leaving "
                          f"out: {', '.join(self.left_out)}")
            if self.lost:
                self.warn(f"attributes not representable in SU are not written: "
                          f"{', '.join(self.lost)}")
        sort = []
        for k in info.sort_keys or []:  # keep the order prefix that survives the drop
            if k.lstrip("-") not in self.names:
                break
            sort.append(k)
        self.sorted_by = sort or None
        out = info.replace()
        if fmt == "wiz":
            out.written[str(path.resolve())] = {
                "by": module_label(self), "nt": info.nt, "dt": info.dt,
                "attributes": {n: dict(info.attributes[n]) for n in self.names},
                "sort_keys": list(self.sorted_by or [])}
        return out

    def _choose_vectors(self, info, fmt: str) -> None:
        chosen = self.values["vectors"]
        if fmt == "wiz":
            if self.values["vector"] is not None:
                raise ParamError(self.name, "vector", "parameter 'vector': only used with "
                                 "format=su; use vectors= to choose what a wiz output writes")
            self.out_vectors = list(chosen or info.vectors)
            return
        if chosen is not None and len(chosen) != 1:
            raise ParamError(self.name, "vectors", "parameter 'vectors': format=su writes "
                             "exactly one vector; choose it with vector=", at_value=True)
        vec = self.values["vector"] or (chosen[0] if chosen else DEFAULT_VECTOR)
        if vec not in info.vectors:
            raise ParamError(self.name, None, f"format=su exports one vector: "
                             f"{info.vector_problem(vec)}; choose one with vector=")
        self.out_vectors = [vec]
        self.left_out = [v for v in info.vectors if v != vec]

    def _history(self) -> dict:
        job = str(Path(self.origin.path).resolve()) if self.origin else None
        mods = self.flow.modules if self.flow else [self]
        log = self.flow.log_path if self.flow else None
        entry = {"op": "wiz run", "job": job, "log": log,
                 "flow": [m.job_line() for m in mods], "step": (self.step or 0) + 1}
        if self.values["expire_days"] is not None:
            entry["expires"] = expiry_time(self.values["expire_days"])
        return entry

    def _open(self) -> None:
        path, info = self.values["file"], self.info
        if self.fmt == "wiz":
            w = DatasetWriter(path, nt=info.nt, dt=info.dt, t0=info.t0,
                              sorted_by=self.sorted_by, overwrite=self.values["overwrite"])
            for v in self.out_vectors:
                w.define_vector(v)
            for n in self.names:
                if n == "wiz_id":
                    continue
                spec = dict(info.attributes[n])
                w.define(n, spec.pop("type"), spec.pop("units", None), **spec)
            w.add_history(**self._history())
            self._writer = w
        else:
            if self.left_out:
                self.log.warning("%s: warning: SU holds one vector; writing %s, leaving out: "
                                 "%s", self.name, self.out_vectors[0], ", ".join(self.left_out))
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
            self._writer.append({v: g.vectors[v] for v in self.out_vectors}, cols)
        else:
            rec = encode_su(cols, g.vectors[self.out_vectors[0]], self.dt_us, self.info.t0,
                            "<", self._lossy)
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
