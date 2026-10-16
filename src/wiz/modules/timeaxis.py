"""The `timegate` and `shift` modules: the length of the traces, and where the
data sits on the time axis.

timegate time=T sets the time of the last sample to T (ms): zeros are added at
the end, or the samples after T dropped; t0 is unchanged. shift time=S moves the
samples S ms later (earlier if negative) on the same axis: zeros fill in, and
what moves past either end is lost (never wrapped). Shifts are whole samples, so
shift time=S followed by shift time=-S gives back the data exactly when nothing
was lost. Together they make room around the data and take it away again:

    timegate time=4500      # 3500 ms -> 4500 ms
    shift time=500          # the data now from 500 to 4000 ms
    ...
    shift time=-500
    timegate time=3500      # the original traces
"""
from __future__ import annotations

import numpy as np

from ..dataset import WizError
from ..runtime import Module, Param, register_module
from ..runtime.errors import ParamError

TYPES = {"i32": np.int32, "i64": np.int64, "f32": np.float32, "f64": np.float64}


def _fail(module, param, msg, at_value=True):
    raise ParamError(module.name, param, f"parameter {param!r}: {msg}" if param else msg,
                     at_value=at_value and param is not None)


def _lost(data: np.ndarray, cut: slice) -> np.ndarray:
    """Per trace: any non-zero sample in data[:, cut]."""
    return np.any(data[:, cut] != 0, axis=1)


@register_module
class TimeGate(Module):
    """Extend (zeros at the end) or cut the traces to end at a given time."""
    name = "timegate"
    examples = (
        "timegate time=4500",
        "timegate time=3500",
    )
    params = (
        Param("time", "float", required=True, units="ms",
              help="time of the last sample (the length wiz info shows); on the sample "
                   "grid, after t0"),
    )

    def validate(self, info):
        t = float(self.values["time"])
        if info.t0 is None:
            _fail(self, None, "the stream has no single t0 (delrt varies per trace), so "
                              "the traces do not share an end time")
        k = (t - info.t0) / info.dt
        nt = int(round(k)) + 1
        if abs(k - (nt - 1)) > 1e-6:
            _fail(self, "time", f"{t:g} ms is not on the sample grid (t0={info.t0:g}, "
                                f"dt={info.dt:g} ms)")
        if nt < 1:
            _fail(self, "time", f"{t:g} ms is before t0={info.t0:g} ms")
        self.nt_in, self.nt_out, self.dt, self.t0 = info.nt, nt, info.dt, info.t0
        self.ntr = self.cut = 0
        out = info.replace(nt=nt)
        for name in out.vectors:
            out.origins.pop(name, None)
        return out

    def process(self, g):
        n, m = self.nt_in, self.nt_out
        lost = np.zeros(g.ntr, bool)
        for name, data in g.vectors.items():
            if m >= n:
                g.vectors[name] = np.pad(data, ((0, 0), (0, m - n)))
            else:
                lost |= _lost(data, slice(m, None))
                g.vectors[name] = np.ascontiguousarray(data[:, :m])
        self.ntr += g.ntr
        self.cut += int(np.count_nonzero(lost))
        yield g

    def finish(self):
        end = lambda n: self.t0 + (n - 1) * self.dt  # noqa: E731
        a, b = end(self.nt_in), end(self.nt_out)
        verb = "extended" if b > a else "cut" if b < a else "unchanged at"
        self.log.info("%s: %d traces %s %g -> %g ms (%d -> %d samples)", self.name,
                      self.ntr, verb, a, b, self.nt_in, self.nt_out)
        if self.cut:
            self.log.warning("%s: warning: %d of %d traces had non-zero samples after "
                             "%g ms, now cut", self.name, self.cut, self.ntr, b)
        return ()


@register_module
class Shift(Module):
    """Shift the samples in time (later if positive); zeros fill in, nothing wraps."""
    name = "shift"
    examples = (
        "shift time=500",
        "shift time=-500 vectors=TRACE",
        "shift time=-round(wb_twt/2)*2 attributes=wb_twt",
    )
    params = (
        Param("time", "expr", required=True, units="ms",
              help="shift in ms (positive: later): a number, attribute or expression, "
                   "a whole number of samples on every trace"),
        Param("vectors", "vectors", help="vectors to shift (default: all)"),
        Param("attributes", "keys",
              help="time attributes (ms) shifted by the same amount, e.g. wb_twt"),
    )

    def validate(self, info):
        v = self.values
        e = v["time"]
        if e.vectors:
            _fail(self, "time", f"uses vector(s) {', '.join(e.vectors)}; the shift is one "
                                f"value per trace (attributes only)")
        self.require_attributes(info, e.attributes, param="time")
        attrs = list(v["attributes"] or [])
        self.require_attributes(info, attrs, param="attributes")
        if "wiz_id" in attrs:
            _fail(self, "attributes", "wiz_id is managed by wiz")
        self.dt = info.dt
        if not e.attributes:
            self._samples(np.atleast_1d(e.evaluate({}, 1)), None)
        self.names = list(v["vectors"] or info.vectors)
        self.attrs = {a: TYPES[info.attributes[a]["type"]] for a in attrs}
        self.ntr = self.moved = self.lost = 0
        self.lo, self.hi = np.inf, -np.inf
        out = info.replace()
        for n in [*self.names, *attrs]:
            out.origins.pop(n, None)
        return out

    def _samples(self, s: np.ndarray, g) -> np.ndarray:
        """The shifts in samples; refuses one off the sample grid."""
        k = np.rint(s / self.dt)
        bad = np.flatnonzero(~np.isfinite(s) | (np.abs(s / self.dt - k) > 1e-6))
        if bad.size:
            i = int(bad[0])
            where = f" (gather {g.key}, trace {i + 1})" if g is not None else ""
            msg = (f"shift {s[i]:g} ms{where} is not a whole number of samples "
                   f"(dt={self.dt:g} ms); round it, e.g. time=round(x/{self.dt:g})*{self.dt:g}")
            if g is None:
                _fail(self, "time", msg)
            raise WizError(msg)
        return k.astype(np.int64)

    def process(self, g):
        s = np.broadcast_to(self.values["time"].evaluate(g.headers, g.ntr),
                            (g.ntr,)).astype(np.float64)
        k = self._samples(s, g)
        nt = g.nt
        lost = np.zeros(g.ntr, bool)
        for name in self.names:
            data = g.vectors[name]
            out = np.zeros_like(data)
            for ki in np.unique(k):
                rows = np.flatnonzero(k == ki)
                d = data[rows]
                if ki >= 0:
                    if ki < nt:
                        out[rows, ki:] = d[:, :nt - ki]
                    lost[rows] |= _lost(d, slice(max(nt - ki, 0), None))
                else:
                    if -ki < nt:
                        out[rows, :nt + ki] = d[:, -ki:]
                    lost[rows] |= _lost(d, slice(None, min(-ki, nt)))
            g.vectors[name] = out
        for a, typ in self.attrs.items():
            col = np.asarray(g.headers[a], np.float64) + s
            g.headers[a] = (np.rint(col) if np.dtype(typ).kind == "i" else col).astype(typ)
        if g.ntr:
            self.lo, self.hi = min(self.lo, float(s.min())), max(self.hi, float(s.max()))
        self.ntr += g.ntr
        self.moved += int(np.count_nonzero(k))
        self.lost += int(np.count_nonzero(lost))
        yield g

    def finish(self):
        span = (f"{self.lo:g} ms" if self.lo == self.hi else
                f"{self.lo:g} .. {self.hi:g} ms") if self.ntr else "nothing"
        self.log.info("%s: %d of %d traces shifted (%s)", self.name, self.moved, self.ntr,
                      span)
        if self.lost:
            self.log.warning("%s: warning: %d of %d traces lost non-zero samples past the "
                             "ends of the trace (extend it first with timegate)", self.name,
                             self.lost, self.ntr)
        return ()
