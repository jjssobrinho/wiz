"""wiz on-disk dataset, spec v0.1 (see docs/SPEC.md).

A dataset is a directory:

    name.wiz/
        meta.json      dataset description and attribute schema
        traces.f32     little-endian float32 samples, shape (ntr, nt), row-major
        headers/       one little-endian column file per attribute: <name>.<type>

Times are in milliseconds. Disk order is write order; sorting is done
through index permutations, never by rewriting the data in place.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

WIZ_VERSION = "0.1"
DTYPES = {"i32": "<i4", "i64": "<i8", "f32": "<f4", "f64": "<f8"}
HIDDEN = frozenset({"wiz_id"})
PROTECTED = frozenset({"wiz_id"})
META_FILE = "meta.json"
TRACE_FILE = "traces.f32"
HEADER_DIR = "headers"


class WizError(Exception):
    """Any error related to wiz datasets."""


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _tmp_sibling(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:8]}")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = _tmp_sibling(path)
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj) -> None:
    _atomic_write_bytes(path, (json.dumps(obj, indent=2) + "\n").encode())


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not name.isidentifier():
        raise WizError(f"invalid attribute name {name!r}: must be a valid identifier")


def _check_type(type_: str) -> None:
    if type_ not in DTYPES:
        raise WizError(f"invalid attribute type {type_!r}: expected one of {sorted(DTYPES)}")


def _infer_type(values: np.ndarray) -> str:
    if np.issubdtype(values.dtype, np.integer) or values.dtype == bool:
        return "i64" if values.dtype.itemsize > 4 else "i32"
    if values.dtype == np.float32:
        return "f32"
    if np.issubdtype(values.dtype, np.floating):
        return "f64"
    raise WizError(f"unsupported attribute dtype {values.dtype}: only numeric types allowed")


def cast_column(name: str, values, type_: str) -> np.ndarray:
    """Cast values to a wiz column type, refusing silent integer loss."""
    _check_type(type_)
    arr = np.asarray(values)
    target = np.dtype(DTYPES[type_])
    if target.kind == "i" and arr.size:
        if arr.dtype.kind == "f":
            if not np.all(np.isfinite(arr)) or np.any(arr != np.rint(arr)):
                raise WizError(f"{name}: non-integer values cannot be stored as {type_}")
        info = np.iinfo(target)
        lo, hi = arr.min(), arr.max()
        if lo < info.min or hi > info.max:
            raise WizError(f"{name}: values [{lo}, {hi}] out of range for {type_}")
    return arr.astype(target, copy=False)


def _column_path(root: Path, name: str, type_: str) -> Path:
    return root / HEADER_DIR / f"{name}.{type_}"


# ----------------------------------------------------------------------------
# reading / editing existing datasets
# ----------------------------------------------------------------------------
class Dataset:
    """An existing wiz dataset. Use Dataset.open(path, mode="r" | "r+")."""

    def __init__(self, path: Path, meta: dict, mode: str):
        self.path = path
        self.meta = meta
        self.mode = mode

    # -- construction ---------------------------------------------------------
    @classmethod
    def open(cls, path, mode: str = "r") -> "Dataset":
        if mode not in ("r", "r+"):
            raise WizError(f"invalid mode {mode!r}: use 'r' or 'r+'")
        path = Path(path)
        meta_path = path / META_FILE
        if not meta_path.is_file():
            raise WizError(f"{path} is not a wiz dataset (no {META_FILE})")
        meta = json.loads(meta_path.read_text())
        version = str(meta.get("wiz_version", ""))
        if version.split(".")[0] != WIZ_VERSION.split(".")[0]:
            raise WizError(f"{path}: unsupported wiz_version {version!r}")
        return cls(path, meta, mode)

    def __repr__(self) -> str:
        return (f"Dataset({str(self.path)!r}, ntr={self.ntr}, nt={self.nt}, "
                f"dt={self.dt} ms, sorted_by={self.sorted_by})")

    # -- dataset-level properties ----------------------------------------------
    @property
    def ntr(self) -> int:
        return int(self.meta["ntr"])

    @property
    def nt(self) -> int:
        return int(self.meta["nt"])

    @property
    def dt(self) -> float:
        """Sample interval in ms."""
        return float(self.meta["dt"])

    @property
    def t0(self):
        """Time of first sample in ms, or None when it varies per trace (see delrt)."""
        return self.meta.get("t0")

    @property
    def sorted_by(self):
        return self.meta.get("sorted_by")

    @sorted_by.setter
    def sorted_by(self, keys):
        self._require_writable()
        if keys is not None:
            keys = [str(k) for k in keys]
            for k in keys:
                if not self.has(k.lstrip("-")):
                    raise WizError(f"sorted_by: unknown attribute {k!r}")
        self.meta["sorted_by"] = keys
        self._save_meta()

    # -- attributes -------------------------------------------------------------
    def attributes(self, hidden: bool = False) -> dict:
        """Attribute schema {name: spec}; hidden ones (wiz_id) only if asked."""
        attrs = self.meta["attributes"]
        return {k: dict(v) for k, v in attrs.items() if hidden or k not in HIDDEN}

    def has(self, name: str) -> bool:
        return name in self.meta["attributes"]

    def header(self, name: str) -> np.ndarray:
        """Read-only memmap of one attribute column (length ntr)."""
        spec = self.meta["attributes"].get(name)
        if spec is None:
            raise WizError(f"{self.path}: no attribute {name!r}")
        dtype = np.dtype(DTYPES[spec["type"]])
        if self.ntr == 0:
            return np.empty(0, dtype)
        return np.memmap(_column_path(self.path, name, spec["type"]), dtype=dtype,
                         mode="r", shape=(self.ntr,))

    def headers(self, names: Iterable[str] | None = None, index=None) -> dict:
        """Dict of attribute arrays, optionally restricted to a trace index."""
        if names is None:
            names = list(self.meta["attributes"])
        out = {}
        for n in names:
            col = self.header(n)
            out[n] = np.array(col if index is None else col[index])
        return out

    # -- traces ----------------------------------------------------------------
    @property
    def traces(self) -> np.ndarray:
        """Memmap of samples, shape (ntr, nt). Writable only in mode 'r+'."""
        if self.ntr == 0:
            return np.empty((0, self.nt), np.float32)
        return np.memmap(self.path / TRACE_FILE, dtype="<f4",
                         mode="r+" if self.mode == "r+" else "r",
                         shape=(self.ntr, self.nt))

    def read(self, index=None, names: Iterable[str] | None = None):
        """Return (data, headers) for the given trace index (slice, ints, mask)."""
        tr = self.traces
        data = np.array(tr if index is None else tr[index], dtype=np.float32)
        return data, self.headers(names, index)

    # -- editing ------------------------------------------------------------------
    def add_attribute(self, name: str, values, type: str | None = None,
                      units: str | None = None, created_by: str | None = None,
                      overwrite: bool = False) -> None:
        """Create (or with overwrite=True, replace) one attribute column."""
        self._check_new_attribute(name, overwrite)
        arr = np.asarray(values)
        if arr.ndim == 0:
            arr = np.full(self.ntr, arr)
        if arr.shape != (self.ntr,):
            raise WizError(f"{name}: expected {self.ntr} values, got shape {arr.shape}")
        self.add_attribute_chunks(name, [arr], type or _infer_type(arr), units=units,
                                  created_by=created_by, overwrite=overwrite)

    def add_attribute_chunks(self, name: str, chunks: Iterable, type: str,
                             units: str | None = None, created_by: str | None = None,
                             overwrite: bool = False) -> None:
        """Create or replace an attribute from consecutive chunks of values.

        The chunks must cover all ntr traces in order; only one chunk is in
        memory at a time. The column is written to a temporary file and
        renamed into place before meta.json is updated, so readers see either
        the old state or the new one.
        """
        self._check_new_attribute(name, overwrite)
        _check_type(type)
        new_path = _column_path(self.path, name, type)
        tmp = _tmp_sibling(new_path)
        n = 0
        try:
            with open(tmp, "wb") as f:
                for chunk in chunks:
                    col = cast_column(name, np.asarray(chunk).reshape(-1), type)
                    n += len(col)
                    if n > self.ntr:
                        break
                    f.write(col.tobytes())
                f.flush()
                os.fsync(f.fileno())
            if n != self.ntr:
                raise WizError(f"{name}: chunks provided {n} values for {self.ntr} traces")
            os.replace(tmp, new_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        old = self.meta["attributes"].get(name)
        spec = {"type": type}
        if units:
            spec["units"] = units
        if created_by:
            spec["created_by"] = created_by
        self.meta["attributes"][name] = spec
        self._save_meta()
        if old is not None and old["type"] != type:
            _column_path(self.path, name, old["type"]).unlink(missing_ok=True)

    def _check_new_attribute(self, name: str, overwrite: bool) -> None:
        self._require_writable()
        _check_name(name)
        if name in PROTECTED:
            raise WizError(f"{name!r} is managed by wiz and cannot be written directly")
        if self.has(name) and not overwrite:
            raise WizError(f"attribute {name!r} already exists (use overwrite=True)")

    def rename_attribute(self, old: str, new: str) -> None:
        """Rename an attribute without touching its values; sorted_by follows.

        The column is hard-linked under the new name, meta.json is replaced,
        then the old name is unlinked: at every moment meta.json refers to an
        existing file. (Where hard links are unavailable the file is renamed
        first, as a fallback.)
        """
        self._require_writable()
        _check_name(new)
        for n in (old, new):
            if n in PROTECTED:
                raise WizError(f"{n!r} is managed by wiz and cannot be renamed")
        spec = self.meta["attributes"].get(old)
        if spec is None:
            raise WizError(f"{self.path}: no attribute {old!r}")
        if self.has(new):
            raise WizError(f"attribute {new!r} already exists")
        src = _column_path(self.path, old, spec["type"])
        dst = _column_path(self.path, new, spec["type"])
        dst.unlink(missing_ok=True)  # orphan left by an interrupted operation
        try:
            os.link(src, dst)
            linked = True
        except OSError:
            os.replace(src, dst)
            linked = False
        self.meta["attributes"] = {(new if k == old else k): v
                                   for k, v in self.meta["attributes"].items()}
        if self.meta.get("sorted_by"):
            self.meta["sorted_by"] = [("-" if k.startswith("-") else "") + new
                                      if k.lstrip("-") == old else k
                                      for k in self.meta["sorted_by"]]
        self._save_meta()
        if linked:
            src.unlink()

    def delete_attribute(self, name: str) -> None:
        self._require_writable()
        if name in PROTECTED:
            raise WizError(f"{name!r} is managed by wiz and cannot be deleted")
        spec = self.meta["attributes"].get(name)
        if spec is None:
            raise WizError(f"{self.path}: no attribute {name!r}")
        sorted_by = self.meta.get("sorted_by") or []
        if name in [k.lstrip("-") for k in sorted_by]:
            self.meta["sorted_by"] = None
        del self.meta["attributes"][name]
        self._save_meta()  # meta first: a crash leaves an orphan file, never a dangling entry
        _column_path(self.path, name, spec["type"]).unlink(missing_ok=True)

    def add_history(self, **entry) -> None:
        self._require_writable()
        self.meta.setdefault("history", []).append({"time": _now(), **entry})
        self._save_meta()

    def _require_writable(self) -> None:
        if self.mode != "r+":
            raise WizError(f"{self.path} opened read-only (use mode='r+')")

    def _save_meta(self) -> None:
        _atomic_write_json(self.path / META_FILE, self.meta)


# ----------------------------------------------------------------------------
# creating new datasets
# ----------------------------------------------------------------------------
class DatasetWriter:
    """Create a new dataset by appending chunks of traces.

    The dataset is built in a hidden temporary directory and renamed into
    place on close(), so readers never see a half-written dataset.

        with DatasetWriter("out.wiz", nt=1501, dt=4.0) as w:
            w.define("sx", "f64")              # optional: explicit types/units
            w.append(data, {"sx": sx, "offset": off})
    """

    def __init__(self, path, nt: int, dt: float, t0: float | None = 0.0,
                 sorted_by: list[str] | None = None, overwrite: bool = False):
        self.path = Path(path)
        if self.path.exists() and not overwrite:
            raise WizError(f"{self.path} already exists (use overwrite=True)")
        if nt <= 0 or dt <= 0:
            raise WizError("nt and dt must be positive")
        self.nt, self.dt, self.t0 = int(nt), float(dt), t0
        self.sorted_by = sorted_by
        self.overwrite = overwrite
        self._tmp = _tmp_sibling(self.path)
        (self._tmp / HEADER_DIR).mkdir(parents=True)
        self._trace_f = open(self._tmp / TRACE_FILE, "wb")
        self._declared: dict[str, dict] = {"wiz_id": {"type": "i64", "hidden": True}}
        self._schema: dict[str, dict] | None = None
        self._col_f: dict[str, object] = {}
        self._history: list[dict] = []
        self.ntr = 0
        self._closed = False

    def define(self, name: str, type: str, units: str | None = None, **extra) -> None:
        """Declare an attribute's type/units before the first append."""
        if self._schema is not None:
            raise WizError("define() must be called before the first append()")
        _check_name(name)
        _check_type(type)
        if name in PROTECTED:
            raise WizError(f"{name!r} is managed by wiz")
        spec = {"type": type, **extra}
        if units:
            spec["units"] = units
        self._declared[name] = spec

    def add_history(self, **entry) -> None:
        self._history.append({"time": _now(), **entry})

    def append(self, data, headers: Mapping[str, object]) -> None:
        if self._closed:
            raise WizError("writer already closed")
        data = np.asarray(data)
        if data.ndim == 1:
            data = data[None, :]
        if data.ndim != 2 or data.shape[1] != self.nt:
            raise WizError(f"data must have shape (n, {self.nt}), got {data.shape}")
        n = data.shape[0]
        headers = dict(headers)
        if "wiz_id" not in headers:
            headers["wiz_id"] = np.arange(self.ntr, self.ntr + n, dtype=np.int64)

        if self._schema is None:
            self._open_schema(headers)
        missing = set(self._schema) - set(headers)
        extra = set(headers) - set(self._schema)
        if missing or extra:
            raise WizError(f"header keys changed after first append: "
                           f"missing={sorted(missing)} extra={sorted(extra)}")

        for name, spec in self._schema.items():
            col = np.asarray(headers[name])
            if col.ndim == 0:
                col = np.full(n, col)
            if col.shape != (n,):
                raise WizError(f"{name}: expected {n} values, got shape {col.shape}")
            self._col_f[name].write(cast_column(name, col, spec["type"]).tobytes())
        self._trace_f.write(data.astype("<f4", copy=False).tobytes())
        self.ntr += n

    def _open_schema(self, headers: Mapping[str, object]) -> None:
        schema = {}
        for name in headers:
            _check_name(name)
            spec = self._declared.get(name)
            if spec is None:
                spec = {"type": _infer_type(np.asarray(headers[name]))}
            schema[name] = spec
        undeclared_unused = set(self._declared) - set(schema)
        if undeclared_unused:
            raise WizError(f"declared but not supplied: {sorted(undeclared_unused)}")
        self._schema = schema
        for name, spec in schema.items():
            self._col_f[name] = open(_column_path(self._tmp, name, spec["type"]), "wb")

    def close(self) -> Dataset:
        if self._closed:
            raise WizError("writer already closed")
        if self._schema is None:  # no traces: still a valid, empty dataset
            self._open_schema({k: np.empty(0, DTYPES[v["type"]]) for k, v in self._declared.items()})
        for f in (self._trace_f, *self._col_f.values()):
            f.flush()
            os.fsync(f.fileno())
            f.close()
        if self.sorted_by:
            for k in self.sorted_by:
                if k.lstrip("-") not in self._schema:
                    raise WizError(f"sorted_by: unknown attribute {k!r}")
        meta = {
            "wiz_version": WIZ_VERSION,
            "ntr": self.ntr, "nt": self.nt, "dt": self.dt, "t0": self.t0,
            "sorted_by": self.sorted_by,
            "attributes": self._schema,
            "history": self._history,
        }
        _atomic_write_json(self._tmp / META_FILE, meta)

        if self.path.exists():
            if not self.overwrite:
                self.abort()
                raise WizError(f"{self.path} appeared while writing")
            trash = _tmp_sibling(self.path)
            os.replace(self.path, trash)
            os.replace(self._tmp, self.path)
            shutil.rmtree(trash, ignore_errors=True)
        else:
            os.replace(self._tmp, self.path)
        self._closed = True
        return Dataset.open(self.path)

    def abort(self) -> None:
        for f in (self._trace_f, *self._col_f.values()):
            if not f.closed:
                f.close()
        shutil.rmtree(self._tmp, ignore_errors=True)
        self._closed = True

    def __enter__(self) -> "DatasetWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._closed:
            return
        if exc_type is not None:
            self.abort()
        else:
            self.close()

