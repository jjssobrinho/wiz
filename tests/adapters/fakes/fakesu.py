"""Helpers for the fake SU/RSF programs used by tests/test_adapters.py.

The fakes stand in for real SU and Madagascar programs: they read SU traces
(native little-endian, 240-byte header) or an RSF stream on stdin and write the
same on stdout. They do not import wiz, so they check its encoding independently.
"""
import json
import os
import struct
import sys

import numpy as np

HDR = 240
FIELDS = {"tracf": (12, "i"), "cdp": (20, "i"), "offset": (36, "i"), "scalco": (70, "h"),
          "sx": (72, "i"), "gx": (80, "i"), "delrt": (108, "h"), "ns": (114, "H"),
          "dt": (116, "H"), "unass0": (212, "h"), "unass1": (214, "h")}


def args() -> dict:
    out = {}
    for a in sys.argv[1:]:
        k, _, v = a.partition("=")
        out[k] = v
    return out


def log_argv() -> None:
    path = os.environ.get("FAKE_ARGV")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(sys.argv[1:]) + "\n")


def get(hdr, name):
    off, fmt = FIELDS[name]
    return struct.unpack_from("<" + fmt, hdr, off)[0]


def put(hdr, name, value) -> None:
    off, fmt = FIELDS[name]
    struct.pack_into("<" + fmt, hdr, off, value)


def traces(stream=None):
    """(bytearray header, float32 samples) for each trace, read one at a time."""
    stream = stream or sys.stdin.buffer
    while True:
        hdr = stream.read(HDR)
        if not hdr:
            return
        if len(hdr) < HDR:
            sys.exit("fake: truncated header")
        ns = struct.unpack_from("<H", hdr, 114)[0]
        data = stream.read(4 * ns)
        yield bytearray(hdr), np.frombuffer(data, dtype="<f4").copy()


def all_traces():
    """Every input trace, read in one go before anything is written."""
    import io
    return list(traces(io.BytesIO(sys.stdin.buffer.read())))


def write(hdr, data, flush=False) -> None:
    out = sys.stdout.buffer
    out.write(bytes(hdr))
    out.write(np.asarray(data, dtype="<f4").tobytes())
    if flush:
        out.flush()
