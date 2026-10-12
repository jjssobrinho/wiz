"""SU payloads for external programs: gathers encoded with the wiz.su header
conversion, wiz_id carried in unass0/unass1, and SU output parsed back.

wiz_id is split into two 16-bit halves (unass0 low, unass1 high), so ids up to
2^31-1 fit; larger ids are an error rather than silently wrapped.
"""
from __future__ import annotations

import numpy as np

from ..dataset import WizError
from ..su import SU_HEADER_BYTES, SU_KEYS, encode_su, header_dtype, trace_dtype
from .descriptor import WIZ_ID_FIELDS

MAX_ID = 2**31 - 1
HEADER = header_dtype("<")


def encode_ids(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unass0, unass1) int16 columns carrying ids; WizError if one does not fit."""
    ids = np.asarray(ids, dtype=np.int64)
    bad = np.flatnonzero((ids < 0) | (ids > MAX_ID))
    if bad.size:
        i = int(bad[0])
        raise WizError(f"wiz_id {int(ids[i])} of trace {i} in this gather is outside "
                       f"0..{MAX_ID}, so it cannot be carried in the SU header "
                       f"(unass0/unass1) of an external program")
    lo = (ids & 0xFFFF).astype(np.uint16).view(np.int16)
    hi = (ids >> 16).astype(np.uint16).view(np.int16)
    return lo, hi


def decode_ids(h) -> np.ndarray:
    """wiz_id from the unass0/unass1 fields of SU header records."""
    lo = np.asarray(h["unass0"]).astype(np.int16).view(np.uint16).astype(np.int64)
    hi = np.asarray(h["unass1"]).astype(np.int16).view(np.uint16).astype(np.int64)
    return lo | (hi << 16)


def encode_gather(headers: dict, data: np.ndarray, ids: np.ndarray, dt_us: int, t0,
                  lossy: set) -> bytes:
    """Native little-endian SU traces for one vector of a gather.

    Every SU-named attribute is converted as wiz2su does (scalars re-applied,
    ms -> SU units); ids go into unass0/unass1.
    """
    cols = {n: c for n, c in headers.items() if n in SU_KEYS and n not in WIZ_ID_FIELDS}
    rec = encode_su(cols, data, dt_us, t0, "<", lossy)
    rec["hdr"]["unass0"], rec["hdr"]["unass1"] = encode_ids(ids)
    return rec.tobytes()


class SuParser:
    """Incremental parser of an SU byte stream with a known ns (native little-endian).

    feed() returns the complete trace records seen so far (structured array);
    bytes of a partial trace are kept for the next call.
    """

    def __init__(self, ns: int, program: str):
        self.ns, self.program = ns, program
        self.dtype = trace_dtype(ns, "<")
        self.size = self.dtype.itemsize
        self.buf = bytearray()
        self.count = 0

    def feed(self, chunk: bytes) -> np.ndarray:
        self.buf += chunk
        n = len(self.buf) // self.size
        if n == 0:
            return np.empty(0, self.dtype)
        body = bytes(self.buf[:n * self.size])
        del self.buf[:n * self.size]
        rec = np.frombuffer(body, dtype=self.dtype)
        bad = np.flatnonzero(rec["hdr"]["ns"] != self.ns)
        if bad.size:
            i = int(bad[0])
            raise WizError(f"{self.program}: output trace {self.count + i} has ns="
                           f"{int(rec['hdr']['ns'][i])}, expected {self.ns} (programs that "
                           f"change the number of samples are not supported)")
        self.count += n
        return rec

    def close(self) -> None:
        if self.buf:
            raise WizError(f"{self.program}: output ends with a partial SU trace "
                           f"({len(self.buf)} bytes after {self.count} traces; header "
                           f"{SU_HEADER_BYTES} bytes + {self.ns} samples expected)")


def parse_su(data: bytes, ns: int, program: str) -> np.ndarray:
    p = SuParser(ns, program)
    rec = p.feed(data)
    p.close()
    return rec


def id_mismatch(program: str, sent: np.ndarray, got: np.ndarray, offset: int = 0,
                total_sent: int | None = None, total_got: int | None = None,
                partial: bool = False) -> WizError | None:
    """WizError naming the first trace where returned ids differ from those sent
    (trace numbers count from offset), or None if they match.

    partial: got is only the start of the output (stream mode), so equal
    lengths say nothing about the totals."""
    n = min(len(sent), len(got))
    diff = np.flatnonzero(sent[:n] != got[:n])
    if diff.size:
        i = int(diff[0])
        where = (f"trace {offset + i}: sent wiz_id {int(sent[i])}, "
                 f"got {int(got[i])}")
    elif len(sent) != len(got):
        i = n
        where = (f"trace {offset + i}: sent wiz_id {int(sent[i])}, got no trace"
                 if len(sent) > n else
                 f"trace {offset + i}: sent nothing, got wiz_id {int(got[i])}")
    else:
        return None
    if total_sent is not None:
        counts = f"returned {total_got} traces for {total_sent} sent"
    elif len(sent) != len(got):
        counts = f"returned {len(got)} traces for {len(sent)} sent"
    elif partial:
        counts = "returned traces that do not match those sent"
    else:
        counts = "returned the traces in a different order"
    return WizError(f"{program}: {counts} (a 1:1 program must return every trace "
                    f"in order); first mismatch at {where}")
