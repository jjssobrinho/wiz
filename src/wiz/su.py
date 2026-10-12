"""Seismic Unix <-> wiz conversion.

Conventions applied on import (and reversed on export):
  * coordinates (sx, sy, gx, gy) are multiplied by scalco and stored as f64
  * elevations/depths (gelev, selev, sdepth, gdel, sdel, swdep, gwdep) by scalel, f64
  * SU's dt (microseconds) becomes the dataset dt in ms; ns becomes nt
  * time fields (delrt, muts, mute, laga, lagb, sstat, gstat, tstat) are f32 in ms
  * header fields that are zero on every trace are not stored (export writes 0),
    except a core set that is always kept

Round trip SU -> wiz -> SU is byte-identical for files with uniform ns and dt.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

from .dataset import (DEFAULT_VECTOR, DTYPES, Dataset, DatasetWriter, WizError, _tmp_sibling,
                      check_vector_name)

# (name, numpy type code) in on-disk order; 240 bytes total
SU_FIELDS: list[tuple[str, str]] = [
    ("tracl", "i4"), ("tracr", "i4"), ("fldr", "i4"), ("tracf", "i4"), ("ep", "i4"),
    ("cdp", "i4"), ("cdpt", "i4"),
    ("trid", "i2"), ("nvs", "i2"), ("nhs", "i2"), ("duse", "i2"),
    ("offset", "i4"), ("gelev", "i4"), ("selev", "i4"), ("sdepth", "i4"),
    ("gdel", "i4"), ("sdel", "i4"), ("swdep", "i4"), ("gwdep", "i4"),
    ("scalel", "i2"), ("scalco", "i2"),
    ("sx", "i4"), ("sy", "i4"), ("gx", "i4"), ("gy", "i4"),
    ("counit", "i2"), ("wevel", "i2"), ("swevel", "i2"), ("sut", "i2"), ("gut", "i2"),
    ("sstat", "i2"), ("gstat", "i2"), ("tstat", "i2"), ("laga", "i2"), ("lagb", "i2"),
    ("delrt", "i2"), ("muts", "i2"), ("mute", "i2"), ("ns", "u2"), ("dt", "u2"),
    ("gain", "i2"), ("igc", "i2"), ("igi", "i2"), ("corr", "i2"), ("sfs", "i2"),
    ("sfe", "i2"), ("slen", "i2"), ("styp", "i2"), ("stas", "i2"), ("stae", "i2"),
    ("tatyp", "i2"), ("afilf", "i2"), ("afils", "i2"), ("nofilf", "i2"), ("nofils", "i2"),
    ("lcf", "i2"), ("hcf", "i2"), ("lcs", "i2"), ("hcs", "i2"),
    ("year", "i2"), ("day", "i2"), ("hour", "i2"), ("minute", "i2"), ("sec", "i2"),
    ("timbas", "i2"), ("trwf", "i2"), ("grnors", "i2"), ("grnofr", "i2"),
    ("grnlof", "i2"), ("gaps", "i2"), ("otrav", "i2"),
    ("d1", "f4"), ("f1", "f4"), ("d2", "f4"), ("f2", "f4"),
    ("ungpow", "f4"), ("unscale", "f4"),
    ("ntr", "i4"), ("mark", "i2"), ("shortpad", "i2"),
] + [(f"unass{i}", "i2") for i in range(14)]

SU_HEADER_BYTES = 240
SU_KEYS = frozenset(n for n, _ in SU_FIELDS)

COORD_FIELDS = ("sx", "sy", "gx", "gy")                      # scaled by scalco
ELEV_FIELDS = ("gelev", "selev", "sdepth", "gdel", "sdel", "swdep", "gwdep")  # by scalel
TIME_FIELDS = ("laga", "lagb", "delrt", "muts", "mute", "sstat", "gstat", "tstat")  # ms
DATASET_FIELDS = ("ns", "dt")                                 # live in meta.json
CORE_FIELDS = frozenset({"tracl", "tracr", "fldr", "tracf", "ep", "cdp", "cdpt", "trid",
                         "offset", "sx", "sy", "gx", "gy", "gelev", "selev",
                         "scalel", "scalco", "delrt"})


def header_dtype(endian: str = "<") -> np.dtype:
    names, formats, offsets, pos = [], [], [], 0
    for name, code in SU_FIELDS:
        names.append(name)
        formats.append(endian + code)
        offsets.append(pos)
        pos += np.dtype(code).itemsize
    assert pos == SU_HEADER_BYTES, pos
    return np.dtype({"names": names, "formats": formats, "offsets": offsets,
                     "itemsize": SU_HEADER_BYTES})


def trace_dtype(ns: int, endian: str = "<") -> np.dtype:
    return np.dtype([("hdr", header_dtype(endian)), ("data", endian + "f4", (ns,))])


def wiz_type(name: str) -> str:
    """wiz column type used for an SU field."""
    if name in COORD_FIELDS or name in ELEV_FIELDS:
        return "f64"
    if name in TIME_FIELDS:
        return "f32"
    code = dict(SU_FIELDS)[name]
    return "f32" if code == "f4" else "i32"


# ----------------------------------------------------------------------------
# scalars (SEG-Y convention: >0 multiply, <0 divide by |s|, 0 means 1)
# ----------------------------------------------------------------------------
def apply_scalar(raw, scalar) -> np.ndarray:
    raw = np.asarray(raw, np.float64)
    s = np.asarray(scalar, np.float64)
    return np.where(s > 0, raw * s, np.where(s < 0, raw / np.abs(np.where(s < 0, s, 1)), raw))


def remove_scalar(phys, scalar) -> np.ndarray:
    phys = np.asarray(phys, np.float64)
    s = np.asarray(scalar, np.float64)
    return np.where(s > 0, phys / np.where(s > 0, s, 1), np.where(s < 0, phys * np.abs(s), phys))


# ----------------------------------------------------------------------------
# reading SU
# ----------------------------------------------------------------------------
def _first_header(path: Path) -> tuple[str, int, bytes, int]:
    """(endian, ns, first 240 bytes, file size); reads nothing past the first header."""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(SU_HEADER_BYTES)
    if len(head) < SU_HEADER_BYTES:
        raise WizError(f"{path}: too small to be an SU file")
    for endian in ("<", ">"):
        ns = int(np.frombuffer(head, dtype=endian + "u2", count=1, offset=114)[0])
        if ns > 0 and size % (SU_HEADER_BYTES + 4 * ns) == 0:
            return endian, ns, head, size
    raise WizError(f"{path}: file size {size} is not consistent with an SU file in "
                   f"either byte order (variable ns is not supported)")


def detect_su(path) -> tuple[str, int]:
    """Return (endian, ns) of an SU file by checking which byte order makes
    the file size a whole number of traces. Native little-endian wins ties."""
    endian, ns, _, _ = _first_header(Path(path))
    return endian, ns


def su_attribute_specs(fields) -> dict:
    """Attribute schema {name: spec} of SU header fields as wiz stores them."""
    out = {}
    for n in fields:
        out[n] = {"type": wiz_type(n)}
        if n in TIME_FIELDS:
            out[n]["units"] = "ms"
    return out


def decode_headers(h, names) -> dict:
    """wiz columns {name: array} for some fields of structured SU header records:
    scalars applied to coordinates and elevations, the wiz type for the rest."""
    cols = {}
    for n in names:
        if n in COORD_FIELDS:
            cols[n] = apply_scalar(h[n], h["scalco"])
        elif n in ELEV_FIELDS:
            cols[n] = apply_scalar(h[n], h["scalel"])
        else:
            cols[n] = np.asarray(h[n]).astype(DTYPES[wiz_type(n)])
    return cols


class SuLayout:
    """What an SU file holds, from its size and first trace header only.

    For static validation: no sample and no other header is read, so ns, dt and
    delrt are assumed uniform (t0 is the first trace's delrt) and fields lists
    every SU field (a full read keeps only the core and non-zero ones).
    """

    def __init__(self, path):
        self.path = Path(path)
        self.endian, ns, head, size = _first_header(self.path)
        h = np.frombuffer(head, dtype=header_dtype(self.endian), count=1)[0]
        self.ntr = size // (SU_HEADER_BYTES + 4 * ns)
        self.nt = ns
        self.dt_us = int(h["dt"])
        if self.dt_us == 0:
            raise WizError(f"{path}: dt is 0 in trace header")
        self.dt = self.dt_us / 1000.0
        self.t0 = float(h["delrt"])
        self.fields = [n for n, _ in SU_FIELDS if n not in DATASET_FIELDS]

    def attributes(self) -> dict:
        return su_attribute_specs(self.fields)


def open_su(path) -> tuple[np.memmap, str, int]:
    endian, ns = detect_su(path)
    return np.memmap(path, dtype=trace_dtype(ns, endian), mode="r"), endian, ns


class SuFile:
    """An SU file opened for reading, seen through the wiz conventions.

    One pass over the headers (in chunks) checks that ns and dt are uniform,
    finds t0 and decides which fields become attributes. headers()/read()
    then convert any subset of traces exactly as su2wiz stores them.
    """

    def __init__(self, path, keep_all: bool = False, chunk: int = 20000):
        self.path = Path(path)
        self.mm, self.endian, ns = open_su(path)
        hdr = self.mm["hdr"]
        self.ntr = ntr = len(self.mm)
        if ntr == 0:
            raise WizError(f"{path}: no traces")
        candidates = [n for n, _ in SU_FIELDS if n not in DATASET_FIELDS]
        nonzero: set[str] = set()
        dt_us = delrt0 = None
        uniform_delrt = True
        for a in range(0, ntr, chunk):
            h = np.array(hdr[a:a + chunk])
            if np.any(h["ns"] != ns):
                raise WizError(f"{path}: ns varies between traces")
            if dt_us is None:
                dt_us, delrt0 = int(h["dt"][0]), int(h["delrt"][0])
                if dt_us == 0:
                    raise WizError(f"{path}: dt is 0 in trace header")
            if np.any(h["dt"] != dt_us):
                raise WizError(f"{path}: dt varies between traces")
            uniform_delrt = uniform_delrt and bool(np.all(h["delrt"] == delrt0))
            for n in candidates:
                if n not in nonzero and np.any(h[n] != 0):
                    nonzero.add(n)
        self.nt = ns
        self.dt_us = dt_us
        self.dt = dt_us / 1000.0
        self.t0 = float(delrt0) if uniform_delrt else None
        self.fields = [n for n in candidates if keep_all or n in CORE_FIELDS or n in nonzero]

    def attributes(self) -> dict:
        """Attribute schema {name: spec} of the converted headers."""
        return su_attribute_specs(self.fields)

    def convert(self, h, names=None) -> dict:
        """Convert structured SU header records to wiz columns."""
        return decode_headers(h, self.fields if names is None else names)

    def columns(self, names, chunk: int = 20000) -> dict:
        """Full converted columns for some fields, read in one chunked pass."""
        names = list(names)
        parts: dict[str, list] = {n: [] for n in names}
        hdr = self.mm["hdr"]
        for a in range(0, self.ntr, chunk):
            cols = self.convert(np.array(hdr[a:a + chunk]), names)
            for n in names:
                parts[n].append(cols[n])
        return {n: np.concatenate(parts[n]) for n in names}

    def read(self, index) -> tuple[np.ndarray, dict]:
        """(float32 data, converted headers) for a slice or integer index array."""
        rec = np.array(self.mm[index])
        return rec["data"].astype(np.float32), self.convert(rec["hdr"])


def su2wiz(su_path, wiz_path, chunk: int = 20000, overwrite: bool = False,
           keep_all: bool = False, vector: str = DEFAULT_VECTOR) -> Dataset:
    """Convert an SU file to a wiz dataset; the samples become the given vector."""
    check_vector_name(vector)
    su = SuFile(su_path, keep_all=keep_all, chunk=chunk)
    w = DatasetWriter(wiz_path, nt=su.nt, dt=su.dt, t0=su.t0, overwrite=overwrite)
    try:
        w.define_vector(vector)
        for n, spec in su.attributes().items():
            w.define(n, spec["type"], units=spec.get("units"))
        w.add_history(op="su2wiz", source=str(Path(su_path).resolve()),
                      endian="little" if su.endian == "<" else "big")
        for a in range(0, su.ntr, chunk):
            data, cols = su.read(slice(a, min(a + chunk, su.ntr)))
            w.append({vector: data}, cols)
        return w.close()
    except BaseException:
        w.abort()
        raise


# ----------------------------------------------------------------------------
# writing SU
# ----------------------------------------------------------------------------
def _to_su_int(name: str, vals: np.ndarray, code: str, lossy: set) -> np.ndarray:
    r = np.rint(vals)
    if r.size and np.any(np.abs(vals - r) > 1e-6 * np.maximum(1.0, np.abs(r))):
        lossy.add(name)
    info = np.iinfo(np.dtype(code))
    if r.size and (r.min() < info.min or r.max() > info.max):
        raise WizError(f"{name}: values [{r.min()}, {r.max()}] do not fit SU field "
                       f"type {code} (adjust the scalar or the values)")
    return r.astype(code)


def su_dt_us(nt: int, dt: float) -> int:
    """SU dt (microseconds) for a dataset, or WizError if SU cannot hold it."""
    if nt > 65535:
        raise WizError(f"nt={nt} exceeds the SU limit of 65535")
    dt_us = dt * 1000.0
    if abs(dt_us - round(dt_us)) > 1e-6 or not 0 < round(dt_us) <= 65535:
        raise WizError(f"dt={dt} ms is not representable as an SU dt in microseconds")
    return int(round(dt_us))


def encode_su(cols, data, dt_us: int, t0, endian: str = "<",
              lossy: set | None = None) -> np.ndarray:
    """Build SU trace records from wiz columns (non-SU names are ignored).

    Scalars are re-applied to coordinates and elevations; float values that
    had to be rounded into integer fields are reported in lossy.
    """
    lossy = set() if lossy is None else lossy
    data = np.asarray(data)
    n, ns = data.shape
    codes = dict(SU_FIELDS)
    rec = np.zeros(n, dtype=trace_dtype(ns, endian))
    h = rec["hdr"]
    h["ns"] = ns
    h["dt"] = dt_us
    sc = np.asarray(cols["scalco"]) if "scalco" in cols else 0
    se = np.asarray(cols["scalel"]) if "scalel" in cols else 0
    for name, code in SU_FIELDS:
        if name not in cols or name in DATASET_FIELDS:
            continue
        if code == "f4":
            h[name] = np.asarray(cols[name])
            continue
        vals = np.asarray(cols[name], dtype=np.float64)
        if name in COORD_FIELDS:
            vals = remove_scalar(vals, sc)
        elif name in ELEV_FIELDS:
            vals = remove_scalar(vals, se)
        h[name] = _to_su_int(name, vals, code, lossy)
    if "delrt" not in cols and t0:
        h["delrt"] = _to_su_int("delrt", np.full(n, t0), "i2", lossy)
    rec["data"] = data
    return rec


def wiz2su(wiz_path, su_path, endian: str = "<", chunk: int = 20000,
           overwrite: bool = False, vector: str = DEFAULT_VECTOR) -> None:
    """Convert one vector of a wiz dataset to an SU file. Non-SU attributes are dropped."""
    if endian not in ("<", ">"):
        raise WizError("endian must be '<' or '>'")
    su_path = Path(su_path)
    if su_path.exists() and not overwrite:
        raise WizError(f"{su_path} already exists (use overwrite=True)")
    ds = Dataset.open(wiz_path)
    if not ds.has_vector(vector):
        raise WizError(f"{wiz_path}: no vector {vector!r} to export "
                       f"(vectors: {', '.join(ds.vectors())})")
    dt_us = su_dt_us(ds.nt, ds.dt)
    others = [v for v in ds.vectors() if v != vector]
    if others:
        warnings.warn(f"wiz2su: only vector {vector} was exported; not exported: {others}",
                      stacklevel=2)

    custom = sorted(n for n in ds.attributes() if n not in SU_KEYS)
    if custom:
        warnings.warn(f"wiz2su: attributes not representable in SU were dropped: {custom}",
                      stacklevel=2)

    present = [n for n, _ in SU_FIELDS if ds.has(n)]
    samples = ds.vector(vector)
    lossy: set[str] = set()
    tmp = _tmp_sibling(su_path)
    try:
        with tmp.open("wb") as f:
            for a in range(0, ds.ntr, chunk):
                b = min(a + chunk, ds.ntr)
                cols = {n: np.asarray(ds.header(n)[a:b]) for n in present}
                f.write(encode_su(cols, samples[a:b], dt_us, ds.t0, endian, lossy).tobytes())
        os.replace(tmp, su_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if lossy:
        warnings.warn(f"wiz2su: values rounded to fit integer SU fields: {sorted(lossy)} "
                      f"(set scalco/scalel to keep decimals in coordinates)", stacklevel=2)
