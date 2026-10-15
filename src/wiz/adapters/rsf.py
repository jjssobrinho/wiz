"""Madagascar (RSF) streams on pipes.

Verified against Madagascar 4.3 (/opt/rsf, sfscale): a program reads from stdin
a header of `key=value` text with in="stdin", then the separator \\014\\014\\004,
then the samples; it writes the same shape to stdout (its history lines appended
to the header, then the separator and the samples). Repeated keys: the last wins.
"""
from __future__ import annotations

import shlex

import numpy as np

from ..dataset import WizError

SEPARATOR = b"\014\014\004"


def axis2_values(program: str, headers: dict, ntr: int, axis2) -> tuple[float, float, str]:
    """(o2, d2, label2) for a gather: the trace index, or a regular attribute.

    An attribute must be regular within the descriptor's tolerance; otherwise
    WizError listing the irregular trace positions."""
    if axis2.attribute is None:
        return 0.0, 1.0, "trace"
    name = axis2.attribute
    x = np.asarray(headers[name], dtype=np.float64)
    if ntr < 2:
        return float(x[0]) if ntr else 0.0, 1.0, name
    o2 = float(x[0])
    d2 = (float(x[-1]) - o2) / (ntr - 1)
    err = np.abs(x - (o2 + d2 * np.arange(ntr)))
    bad = np.flatnonzero(err > axis2.tolerance)
    if bad.size:
        shown = ", ".join(f"{int(i)} ({name}={x[i]:g}, expected {o2 + d2 * i:g})"
                          for i in bad[:10])
        more = f" and {bad.size - 10} more" if bad.size > 10 else ""
        raise WizError(f"{program}: axis 2 is {name}, which is not regular within "
                       f"tolerance {axis2.tolerance:g} in this gather (o2={o2:g}, "
                       f"d2={d2:g}); irregular trace positions: {shown}{more}")
    if d2 == 0:
        raise WizError(f"{program}: axis 2 is {name}, which has the same value {o2:g} "
                       f"on every trace of this gather (d2 would be 0)")
    return o2, d2, name


def encode(data: np.ndarray, dt_ms: float, t0_ms: float, o2: float, d2: float,
           label2: str) -> bytes:
    """An RSF stream (header, separator, native float32 samples) for a gather."""
    ntr, nt = data.shape
    head = (f"n1={nt} d1={dt_ms / 1000.0:.12g} o1={t0_ms / 1000.0:.12g} "
            f"label1=time unit1=s "
            f"n2={ntr} d2={d2:.12g} o2={o2:.12g} label2={shlex.quote(label2)} "
            f'esize=4 data_format="native_float" in="stdin"\n')
    return head.encode() + SEPARATOR + np.ascontiguousarray(data, dtype="<f4").tobytes()


def parse_header(text: str) -> dict[str, str]:
    """key=value pairs of an RSF header (quotes removed, the last value wins)."""
    out = {}
    for line in text.splitlines():
        try:
            tokens = shlex.split(line, comments=False, posix=True)
        except ValueError:
            tokens = line.split()
        for tok in tokens:
            k, sep, v = tok.partition("=")
            if sep and k.isidentifier():
                out[k] = v
    return out


def read_stream(raw: bytes, program: str) -> tuple[dict[str, str], np.ndarray]:
    """(header, samples as (n2*n3*..., n1)) of an RSF stream from stdout, any shape."""
    pos = raw.find(SEPARATOR)
    if pos < 0:
        raise WizError(f"{program}: output is not an RSF stream (no header separator "
                       f"\\014\\014\\004 in {len(raw)} bytes)")
    hdr = parse_header(raw[:pos].decode(errors="replace"))
    fmt = hdr.get("data_format", "native_float")
    if fmt != "native_float" or hdr.get("esize", "4") != "4":
        raise WizError(f"{program}: output data_format={fmt} esize={hdr.get('esize')}, "
                       f"expected native_float with esize=4")
    try:
        n1 = int(hdr.get("n1", "0"))
        n2 = 1
        for k in range(2, 10):
            n2 *= int(hdr.get(f"n{k}", "1"))
    except ValueError as e:
        raise WizError(f"{program}: bad axis length in output header: {e}") from None
    body = raw[pos + len(SEPARATOR):]
    if len(body) != 4 * n1 * n2:
        raise WizError(f"{program}: output has {len(body)} data bytes, expected "
                       f"{4 * n1 * n2} for n1={n1} x {n2} traces")
    return hdr, np.frombuffer(body, dtype="<f4").reshape(n2, n1).copy()


def decode(raw: bytes, shape: tuple[int, int], program: str) -> np.ndarray:
    """The samples of an RSF stream from stdout, checked against the input shape."""
    _, data = read_stream(raw, program)
    ntr, nt = shape
    if data.shape != (ntr, nt):
        raise WizError(f"{program}: output shape n1={data.shape[1]} x {data.shape[0]} traces "
                       f"differs from the input n1={nt} x {ntr} traces (the output must "
                       f"keep the shape)")
    return data


def write_file(path, values: np.ndarray) -> None:
    """A 1-D RSF file pair: the header at path, the float32 samples at path + '@'."""
    from pathlib import Path

    path = Path(path)
    binary = path.with_name(path.name + "@")
    v = np.ascontiguousarray(values, dtype="<f4")
    binary.write_bytes(v.tobytes())
    path.write_text(f'n1={v.size} d1=1 o1=0 esize=4 data_format="native_float" '
                    f'in={shlex.quote(str(binary))}\n')


class Collector:
    """Parser for Pipe that keeps the raw stdout bytes."""

    def __init__(self):
        self.parts: list[bytes] = []

    def feed(self, chunk: bytes):
        self.parts.append(chunk)

    def close(self) -> None:
        pass

    def data(self) -> bytes:
        return b"".join(self.parts)
