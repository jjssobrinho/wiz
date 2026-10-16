"""QC modules: `qcamp` (RMS amplitude in a time window, per trace) and `autocorr`
(the autocorrelation of each trace appended after its last sample)."""
from __future__ import annotations

import csv
import os

import numpy as np

from ..dataset import PROTECTED, _tmp_sibling, is_attribute_name
from ..formatting import format_number
from ..runtime import Module, Param, register_module
from ..runtime.errors import ParamError


@register_module
class Qcamp(Module):
    """RMS amplitude between two times per trace, stored as a new attribute."""
    name = "qcamp"
    examples = (
        "qcamp from=wb_twt to=wb_twt+200 out=rms_wb",
        "qcamp from=100 to=400 out=rms_model vector=MODEL summary=rms.csv",
    )
    params = (
        Param("from", "expr", required=True, units="ms",
              help="window start in ms: a number, attribute or expression"),
        Param("to", "expr", required=True, units="ms", help="window end in ms (inclusive)"),
        Param("out", "str", required=True, help="name of the new f32 attribute"),
        Param("vector", "vector", default="TRACE", help="the vector to measure"),
        Param("summary", "path",
              help="CSV with one row per gather: key, ntr, mean/median RMS, NaN count"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requires_gathers = self.values["summary"] is not None
        self.rows: list[list] = []
        self.nan_count = 0
        self.ntr = 0

    def validate(self, info):
        out = self.values["out"]
        if not is_attribute_name(out) or out in PROTECTED:
            raise ParamError(self.name, "out", f"parameter 'out': {out!r} cannot be used as "
                             f"an attribute name", at_value=True)
        if out in info.attributes:
            raise ParamError(self.name, "out", f"parameter 'out': attribute {out!r} already "
                             f"exists", at_value=True)
        if info.t0 is None and "delrt" not in info.attributes:
            raise ParamError(self.name, None, "the stream has no fixed t0 and no delrt "
                             "attribute, so sample times are unknown")
        summary = self.values["summary"]
        if summary is not None and not summary.parent.is_dir():
            raise ParamError(self.name, "summary", f"parameter 'summary': directory "
                             f"{summary.parent} does not exist", at_value=True)
        self.info = info
        self.key_name = info.sort_keys[0].lstrip("-") if info.sort_keys else "key"
        result = info.replace()
        result.attributes[out] = {"type": "f32", "created_by": "qcamp"}
        return result

    def rms(self, g) -> np.ndarray:
        """float64 RMS per trace; NaN where the window holds no sample."""
        info = self.info
        lo = self.values["from"].evaluate(g.headers, g.ntr)
        hi = self.values["to"].evaluate(g.headers, g.ntr)
        offsets = np.arange(g.nt) * info.dt
        if info.t0 is not None:
            t = (info.t0 + offsets)[None, :]                                  # (1, nt)
        else:
            t = np.asarray(g.headers["delrt"], np.float64)[:, None] + offsets  # (ntr, nt)
        tol = 1e-6 * info.dt  # absorb rounding in t0 + i*dt
        mask = (t >= lo[:, None] - tol) & (t <= hi[:, None] + tol)            # (ntr, nt)
        n = mask.sum(axis=1)
        data = g.vectors[self.values["vector"]]
        energy = np.einsum("ij,ij->i", np.where(mask, data, 0).astype(np.float64),
                           data.astype(np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, np.sqrt(energy / np.maximum(n, 1)), np.nan)

    def process(self, g):
        r = self.rms(g)
        bad = int(np.count_nonzero(np.isnan(r)))
        self.nan_count += bad
        self.ntr += g.ntr
        g.headers[self.values["out"]] = r.astype(np.float32)
        if self.values["summary"] is not None:
            good = r[~np.isnan(r)]
            mean = float(good.mean()) if len(good) else float("nan")
            median = float(np.median(good)) if len(good) else float("nan")
            self.rows.append([g.key[0] if g.key else "", g.ntr, mean, median, bad])
        yield g

    def finish(self):
        out = self.values["out"]
        self.log.info("%s: %s computed for %d traces", self.name, out, self.ntr)
        if self.nan_count:
            self.log.warning("%s: warning: %d of %d traces have an empty or inverted window "
                             "(%s = NaN)", self.name, self.nan_count, self.ntr, out)
        summary = self.values["summary"]
        if summary is not None:
            tmp = _tmp_sibling(summary)
            try:
                with tmp.open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow([self.key_name, "ntr", "mean_rms", "median_rms", "nan_count"])
                    for key, ntr, mean, median, bad in self.rows:
                        w.writerow([format_number(key) if key != "" else "", ntr,
                                    format_number(mean), format_number(median), bad])
                os.replace(tmp, summary)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            self.log.info("%s: summary of %d gathers written to %s", self.name,
                          len(self.rows), summary)
        return ()


AC_LAG0 = "ac_lag0"
SCALES = ("peak", "one", "none")


@register_module
class Autocorr(Module):
    """Append each trace's autocorrelation (a window of it, lag 0 in the middle) after its last sample."""
    name = "autocorr"
    examples = (
        "autocorr length=1000",
        "autocorr length=1000 from=wb_twt to=wb_twt+2000 vectors=TRACE,MODEL",
        "autocorr length=500 scale=one",
    )
    params = (
        Param("length", "float", required=True, units="ms",
              help="length appended to the traces, lags -length/2 .. +length/2 with lag 0 "
                   "at the last time + length/2; a multiple of 2*dt"),
        Param("vectors", "vectors",
              help="vectors autocorrelated (default: TRACE); the others get zeros appended"),
        Param("from", "expr", units="ms",
              help="window start in ms: a number, attribute or expression (default: the "
                   "trace start)"),
        Param("to", "expr", units="ms", help="window end in ms, inclusive (default: the "
                                             "trace end)"),
        Param("scale", "str", default="peak", choices=SCALES,
              help="peak: lag 0 equals the trace's largest absolute amplitude (displays "
                   "with the data); one: lag 0 = 1; none: the raw sums"),
    )

    def _fail(self, param, msg):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=param is not None)

    def validate(self, info):
        v = self.values
        if info.t0 is None:
            self._fail(None, "the stream has no single t0 (delrt varies per trace), so the "
                             "traces do not share the time where the autocorrelation starts")
        n2 = v["length"] / (2 * info.dt)
        half = int(round(n2))
        if abs(n2 - half) > 1e-6 or half < 1:
            self._fail("length", f"{v['length']:g} ms is not a positive multiple of 2*dt="
                                 f"{2 * info.dt:g} ms (lag 0 must fall on a sample)")
        self.names = list(v["vectors"] or ["TRACE"])
        if v["vectors"] is None and "TRACE" not in info.vectors:
            self._fail(None, f"the stream has no vector TRACE; name the vectors with "
                             f"vectors= (it has {', '.join(info.vectors)})")
        for p in ("from", "to"):
            e = v[p]
            if e is not None:
                if e.vectors:
                    self._fail(p, f"uses vector(s) {', '.join(e.vectors)}; the window is one "
                                  f"value per trace (attributes only)")
                self.require_attributes(info, e.attributes, param=p)
        self.nt, self.dt, self.t0, self.nac = info.nt, info.dt, info.t0, 2 * half
        self.lag0 = info.t0 + (info.nt - 1) * info.dt + v["length"] / 2
        self.ntr = self.empty = 0
        out = info.replace(nt=info.nt + self.nac)
        out.attributes[AC_LAG0] = {"type": "f32", "units": "ms", "created_by": "autocorr"}
        for n in [*out.vectors, AC_LAG0]:
            out.origins.pop(n, None)
        return out

    def _window(self, g) -> np.ndarray | None:
        """(ntr, nt) bool, or None for whole traces."""
        v = self.values
        if v["from"] is None and v["to"] is None:
            return None
        t = (self.t0 + np.arange(self.nt) * self.dt)[None, :]
        tol = 1e-6 * self.dt
        mask = np.ones((g.ntr, self.nt), bool)
        if v["from"] is not None:
            mask &= t >= np.broadcast_to(v["from"].evaluate(g.headers, g.ntr), (g.ntr,))[:, None] - tol
        if v["to"] is not None:
            mask &= t <= np.broadcast_to(v["to"].evaluate(g.headers, g.ntr), (g.ntr,))[:, None] + tol
        return mask

    def autocorrelation(self, data: np.ndarray, mask) -> np.ndarray:
        """(ntr, nac) float64: lags -(nac/2 - 1) .. nac/2, by FFT of the (windowed)
        traces zero-padded so that no lag wraps."""
        x = data.astype(np.float64)
        if mask is not None:
            x = np.where(mask, x, 0.0)
        half = self.nac // 2
        nfft = 1 << int(np.ceil(np.log2(max(2 * self.nt, self.nt + half + 1))))
        f = np.fft.rfft(x, n=nfft, axis=1)
        ac = np.fft.irfft(f.real ** 2 + f.imag ** 2, n=nfft, axis=1)
        lags = np.arange(-(half - 1), half + 1)
        return ac[:, lags % nfft]

    def process(self, g):
        mask = self._window(g)
        if mask is not None:
            self.empty += int(np.count_nonzero(~mask.any(axis=1)))
        half, scale = self.nac // 2, self.values["scale"]
        for name, data in g.vectors.items():
            if name not in self.names:
                g.vectors[name] = np.pad(data, ((0, 0), (0, self.nac)))
                continue
            ac = self.autocorrelation(data, mask)
            if scale != "none":
                zero = ac[:, half - 1]
                target = np.abs(data).max(axis=1).astype(np.float64) if scale == "peak" \
                    else np.ones(g.ntr)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ac *= np.where(zero > 0, target / zero, 0.0)[:, None]
            g.vectors[name] = np.concatenate([data, ac.astype(data.dtype)], axis=1)
        g.headers[AC_LAG0] = np.full(g.ntr, self.lag0, np.float32)
        self.ntr += g.ntr
        yield g

    def finish(self):
        end = self.t0 + (self.nt - 1) * self.dt
        self.log.info("%s: %d traces: autocorrelation of %s appended, %g -> %g ms, lag 0 at "
                      "%g ms (%s)", self.name, self.ntr, ",".join(self.names), end,
                      end + self.values["length"], self.lag0, AC_LAG0)
        if self.empty:
            self.log.warning("%s: warning: %d of %d traces have an empty window (their "
                             "autocorrelation is zero)", self.name, self.empty, self.ntr)
        return ()
