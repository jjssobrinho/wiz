"""wiz on-disk dataset, spec v0.2 (see docs/SPEC.md).

A dataset is a directory:

    name.wiz/
        meta.json      dataset description, vector and attribute schema
        vectors/       one file per vector: <NAME>.f32, little-endian float32,
                       shape (ntr, nt), row-major (the default vector is TRACE)
        headers/       one little-endian column file per attribute: <name>.<type>

Vector names are upper case (^[A-Z][A-Z0-9_]*$); attribute names contain at
least one lower-case letter, so the two can never be confused. Format 0.1
datasets (a single traces.f32) open read-only, exposing it as vector TRACE;
upgrade() migrates them in place.

Times are in milliseconds. Disk order is write order; sorting is done
through index permutations, never by rewriting the data in place.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

WIZ_VERSION = "0.2"
READABLE_VERSIONS = ("0.1", "0.2")
DTYPES = {"i32": "<i4", "i64": "<i8", "f32": "<f4", "f64": "<f8"}
VECTOR_TYPES = {"f32": "<f4"}
DEFAULT_VECTOR = "TRACE"
HIDDEN = frozenset({"wiz_id"})
PROTECTED = frozenset({"wiz_id"})
META_FILE = "meta.json"
TRACE_FILE = "traces.f32"      # format 0.1 only
VECTOR_DIR = "vectors"
HEADER_DIR = "headers"
_VECTOR_NAME = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_ROW_BYTES = 1 << 24           # copy vectors in chunks of about 16 MB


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


def is_attribute_name(name) -> bool:
    """An identifier with at least one lower-case letter (upper case is for vectors)."""
    return isinstance(name, str) and name.isidentifier() and any(c.islower() for c in name)


def is_vector_name(name) -> bool:
    return isinstance(name, str) and _VECTOR_NAME.match(name) is not None


def check_attribute_name(name) -> None:
    if not is_attribute_name(name):
        raise WizError(f"invalid attribute name {name!r}: must be an identifier with at "
                       f"least one lower-case letter (upper-case names are for vectors)")


def check_vector_name(name) -> None:
    if not is_vector_name(name):
        raise WizError(f"invalid vector name {name!r}: must match [A-Z][A-Z0-9_]* "
                       f"(e.g. TRACE, RAW, PICK_2)")


_check_name = check_attribute_name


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


def _vector_file(root: Path, name: str, type_: str = "f32") -> Path:
    return root / VECTOR_DIR / f"{name}.{type_}"


def _as_vectors(vectors) -> dict:
    """append()/read() helper: a bare array means the default vector."""
    if isinstance(vectors, Mapping):
        return dict(vectors)
    return {DEFAULT_VECTOR: vectors}


# ----------------------------------------------------------------------------
# reading / editing existing datasets
# ----------------------------------------------------------------------------
class Dataset:
    """An existing wiz dataset. Use Dataset.open(path, mode="r" | "r+")."""

    def __init__(self, path: Path, meta: dict, mode: str):
        self.path = path
        self.meta = meta
        self.mode = mode
        self.format = str(meta.get("wiz_version"))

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
        if version not in READABLE_VERSIONS:
            raise WizError(f"{path}: unsupported wiz_version {version!r} (this version of "
                           f"wiz reads {', '.join(READABLE_VERSIONS)})")
        if version == "0.1":
            if mode == "r+":
                raise WizError(f"{path}: format 0.1 is read-only; run `wiz upgrade {path}` "
                               f"to migrate it to format {WIZ_VERSION}")
            meta["vectors"] = {DEFAULT_VECTOR: {"type": "f32"}}   # in memory only
        elif not meta.get("vectors"):
            raise WizError(f"{path}: meta.json lists no vectors")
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

    # -- vectors ---------------------------------------------------------------
    def vectors(self) -> dict:
        """Vector schema {name: spec}."""
        return {k: dict(v) for k, v in self.meta["vectors"].items()}

    def has_vector(self, name: str) -> bool:
        return name in self.meta["vectors"]

    def _vector_path(self, name: str) -> Path:
        if self.format == "0.1":
            return self.path / TRACE_FILE
        return _vector_file(self.path, name, self.meta["vectors"][name]["type"])

    def vector(self, name: str = DEFAULT_VECTOR) -> np.ndarray:
        """Memmap of one vector, shape (ntr, nt). Writable only in mode 'r+'."""
        if name not in self.meta["vectors"]:
            have = ", ".join(self.meta["vectors"])
            raise WizError(f"{self.path}: no vector {name!r} (vectors: {have})")
        dtype = VECTOR_TYPES[self.meta["vectors"][name]["type"]]
        if self.ntr == 0:
            return np.empty((0, self.nt), dtype)
        return np.memmap(self._vector_path(name), dtype=dtype,
                         mode="r+" if self.mode == "r+" else "r",
                         shape=(self.ntr, self.nt))

    @property
    def traces(self) -> np.ndarray:
        """The TRACE vector (compatibility alias for vector("TRACE"))."""
        return self.vector(DEFAULT_VECTOR)

    def read(self, index=None, names: Iterable[str] | None = None,
             vectors: Iterable[str] | None = None):
        """Return ({vector: (n, nt) float32}, headers) for a trace index (slice, ints, mask).

        vectors=None reads every vector; names=None reads every attribute.
        """
        if vectors is None:
            vectors = list(self.meta["vectors"])
        out = {}
        for v in vectors:
            mm = self.vector(v)
            out[v] = np.array(mm if index is None else mm[index], dtype=np.float32)
        return out, self.headers(names, index)

    def vector_stats(self, name: str = DEFAULT_VECTOR, rows: int | None = None) -> dict:
        """min, max and rms of a vector, read in chunks of rows (NaNs are skipped).

        Returns {"min", "max", "rms"} (None for an empty vector); only one chunk
        is in memory at a time.
        """
        mm = self.vector(name)
        rows = rows or max(1, _ROW_BYTES // (4 * max(self.nt, 1)))
        lo, hi, energy, n = np.inf, -np.inf, 0.0, 0
        for a in range(0, self.ntr, rows):
            chunk = np.asarray(mm[a:a + rows], dtype=np.float64)
            ok = chunk[np.isfinite(chunk)]
            if ok.size:
                lo, hi = min(lo, ok.min()), max(hi, ok.max())
                energy += float(np.dot(ok, ok))
                n += ok.size
        if n == 0:
            return {"min": None, "max": None, "rms": None}
        return {"min": float(lo), "max": float(hi), "rms": float(np.sqrt(energy / n))}

    def add_vector(self, name: str, data, overwrite: bool = False) -> None:
        """Create (or with overwrite=True, replace) a vector from an (ntr, nt) array.

        data may be a memmap; it is copied in chunks to a temporary file that is
        renamed into place before meta.json is updated.
        """
        self._require_writable()
        check_vector_name(name)
        if self.has_vector(name) and not overwrite:
            raise WizError(f"vector {name!r} already exists (use overwrite=True)")
        shape = tuple(getattr(data, "shape", np.shape(data)))
        if shape != (self.ntr, self.nt):
            raise WizError(f"vector {name}: expected shape ({self.ntr}, {self.nt}), got {shape}")
        path = _vector_file(self.path, name)
        path.parent.mkdir(exist_ok=True)
        tmp = _tmp_sibling(path)
        rows = max(1, _ROW_BYTES // (4 * max(self.nt, 1)))
        try:
            with open(tmp, "wb") as f:
                for a in range(0, self.ntr, rows):
                    f.write(np.asarray(data[a:a + rows], dtype="<f4").tobytes())
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self.meta["vectors"][name] = {"type": "f32"}
        self._save_meta()

    def delete_vector(self, name: str) -> None:
        self._require_writable()
        if not self.has_vector(name):
            raise WizError(f"{self.path}: no vector {name!r}")
        if len(self.meta["vectors"]) == 1:
            raise WizError(f"{self.path}: cannot delete {name!r}, the last vector "
                           f"(a dataset needs at least one)")
        path = self._vector_path(name)
        del self.meta["vectors"][name]
        self._save_meta()  # meta first: a crash leaves an orphan file, never a dangling entry
        path.unlink(missing_ok=True)

    def rename_vector(self, old: str, new: str) -> None:
        """Rename a vector without copying samples (hard link, meta, unlink)."""
        self._require_writable()
        check_vector_name(new)
        if not self.has_vector(old):
            raise WizError(f"{self.path}: no vector {old!r}")
        if self.has_vector(new):
            raise WizError(f"vector {new!r} already exists")
        src = self._vector_path(old)
        dst = _vector_file(self.path, new, self.meta["vectors"][old]["type"])
        dst.unlink(missing_ok=True)  # orphan left by an interrupted operation
        linked = _link_or_move(src, dst)
        self.meta["vectors"] = {(new if k == old else k): v
                                for k, v in self.meta["vectors"].items()}
        self._save_meta()
        if linked:
            src.unlink()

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
        linked = _link_or_move(src, dst)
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


def _link_or_move(src: Path, dst: Path) -> bool:
    """Hard-link src as dst (True), or move it where links are unavailable (False)."""
    try:
        os.link(src, dst)
        return True
    except OSError:
        os.replace(src, dst)
        return False


def upgrade(path) -> bool:
    """Migrate a format 0.1 dataset to the current format, in place.

    Returns False if it already is current. The switch is the atomic replacement
    of meta.json: before it the directory is a valid 0.1 dataset (the new
    vectors/ directory is ignored), after it a valid 0.2 one (a leftover
    traces.f32 is ignored and removed). Samples are hard-linked, not copied,
    where the file system allows it.
    """
    path = Path(path)
    ds = Dataset.open(path)
    old_traces = path / TRACE_FILE
    if ds.format != "0.1":
        old_traces.unlink(missing_ok=True)   # left by an interrupted upgrade
        return False
    bad = [n for n in ds.meta["attributes"] if not is_attribute_name(n)]
    if bad:
        raise WizError(f"{path}: attribute name(s) {', '.join(bad)} are not valid in format "
                       f"{WIZ_VERSION} (they need a lower-case letter); cannot upgrade")
    meta = json.loads((path / META_FILE).read_text())
    (path / VECTOR_DIR).mkdir(exist_ok=True)
    new = _vector_file(path, DEFAULT_VECTOR)
    new.unlink(missing_ok=True)              # left by an interrupted upgrade
    try:
        os.link(old_traces, new)
    except OSError:
        tmp = _tmp_sibling(new)
        shutil.copyfile(old_traces, tmp)
        os.replace(tmp, new)
    out = {"wiz_version": WIZ_VERSION}
    for k, v in meta.items():
        if k != "wiz_version":
            out[k] = v
        if k == "t0":
            out["vectors"] = {DEFAULT_VECTOR: {"type": "f32"}}
    out.setdefault("vectors", {DEFAULT_VECTOR: {"type": "f32"}})
    out.setdefault("history", []).append({"time": _now(), "op": "wiz upgrade", "from": "0.1"})
    _atomic_write_json(path / META_FILE, out)
    old_traces.unlink()
    return True


# ----------------------------------------------------------------------------
# creating new datasets
# ----------------------------------------------------------------------------
class DatasetWriter:
    """Create a new dataset by appending chunks of traces.

    The dataset is built in a hidden temporary directory and renamed into
    place on close(), so readers never see a half-written dataset.

        with DatasetWriter("out.wiz", nt=1501, dt=4.0) as w:
            w.define("sx", "f64")              # optional: explicit types/units
            w.append(data, {"sx": sx, "offset": off})        # data -> vector TRACE

        with DatasetWriter("two.wiz", nt=1501, dt=4.0) as w:
            w.define_vector("RAW")             # optional: fixes the vector set
            w.define_vector("FILT")
            w.append({"RAW": raw, "FILT": filt}, {"offset": off})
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
        (self._tmp / VECTOR_DIR).mkdir()
        self._vec_declared: list[str] = []
        self._vec_names: list[str] | None = None
        self._vec_f: dict[str, object] = {}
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

    def define_vector(self, name: str) -> None:
        """Declare a vector before the first append (fixes the set of vectors)."""
        if self._vec_names is not None:
            raise WizError("define_vector() must be called before the first append()")
        check_vector_name(name)
        if name in self._vec_declared:
            raise WizError(f"vector {name!r} defined twice")
        self._vec_declared.append(name)

    def add_history(self, **entry) -> None:
        self._history.append({"time": _now(), **entry})

    def _open_vectors(self, names: list[str]) -> None:
        for v in names:
            check_vector_name(v)
        self._vec_names = list(names)
        for v in names:
            self._vec_f[v] = open(_vector_file(self._tmp, v), "wb")

    def append(self, vectors, headers: Mapping[str, object]) -> None:
        """Append n traces: vectors is {name: (n, nt) array}, or one array for TRACE."""
        if self._closed:
            raise WizError("writer already closed")
        vecs = {}
        for name, arr in _as_vectors(vectors).items():
            arr = np.asarray(arr)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[1] != self.nt:
                raise WizError(f"vector {name}: data must have shape (n, {self.nt}), "
                               f"got {arr.shape}")
            vecs[name] = arr
        if not vecs:
            raise WizError("append() needs at least one vector")
        sizes = {a.shape[0] for a in vecs.values()}
        if len(sizes) != 1:
            raise WizError(f"vectors have different numbers of traces: "
                           f"{ {k: a.shape[0] for k, a in vecs.items()} }")
        n = sizes.pop()
        if self._vec_names is None:
            expected = self._vec_declared or list(vecs)
            if set(vecs) != set(expected):
                raise WizError(f"vectors {sorted(vecs)} do not match the defined vectors "
                               f"{sorted(expected)}")
            self._open_vectors(expected)
        elif set(vecs) != set(self._vec_names):
            raise WizError(f"vectors changed after first append: expected "
                           f"{sorted(self._vec_names)}, got {sorted(vecs)}")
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
        for v in self._vec_names:
            self._vec_f[v].write(vecs[v].astype("<f4", copy=False).tobytes())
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
        if self._vec_names is None:
            self._open_vectors(self._vec_declared or [DEFAULT_VECTOR])
        for f in (*self._vec_f.values(), *self._col_f.values()):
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
            "vectors": {v: {"type": "f32"} for v in self._vec_names},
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
        for f in (*self._vec_f.values(), *self._col_f.values()):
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

