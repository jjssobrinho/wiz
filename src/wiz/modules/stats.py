"""The `stats` module and `wiz stats`: sample statistics of a vector, after
Madagascar's sfattr (system/main/attr.c), over the stream, per gather or per trace.

The definitions are sfattr's: rms = sqrt(sum x^2 / n), mean = sum x / n,
norm = sum(|x|^lval)^(1/lval) (lval=0: the number of non-zero samples),
var = sum((x - mean)^2) / (n - 1) (0 for n <= 1), std = sqrt(var), max/min with
their position, nonzero and total sample counts, and `short` (% zeros, min, max).
Sums are in float64; the variance is combined across chunks (Chan et al.), which
avoids the cancellation of sfattr's one-pass sum(x^2) - n*mean^2. NaN and inf
samples are left out of every statistic and counted separately (sfattr would
propagate them). Positions are given as the trace (wiz_id, gather key, offset)
and the time of the sample, not as array indices.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from ..dataset import PROTECTED, WizError, _tmp_sibling, is_attribute_name
from ..formatting import format_number
from ..runtime import Gather, Module, Param, register_module
from ..runtime.errors import ParamError

WANTS = ("rms", "mean", "norm", "var", "std", "max", "min", "nonzero", "samples")
CHOICES = WANTS + ("short", "all")
COUNTS = ("nonzero", "samples")


class Accumulator:
    """Running statistics over chunks of traces (ntr, nt), optionally masked."""

    def __init__(self, lval: int = 2):
        self.lval = lval
        self.n = 0              # finite samples counted
        self.nan = 0            # samples in the window that were NaN or inf
        self.total = 0.0
        self.sumsq = 0.0
        self.sumlval = 0.0
        self.zeros = 0
        self.mean = 0.0         # running mean and sum of squared deviations (Chan)
        self.m2 = 0.0
        self.max = self.min = None     # (value, location dict)

    def add(self, x: np.ndarray, mask: np.ndarray | None, where) -> None:
        """x (ntr, nt); mask (ntr, nt) or None (every sample); where(i, j) -> the
        location dict of trace i, sample j (called for a new max or min only)."""
        x = np.asarray(x)
        inside = np.ones(x.shape, bool) if mask is None else mask
        finite = np.isfinite(x)
        valid = inside & finite
        self.nan += int(np.count_nonzero(inside & ~finite))
        nb = int(np.count_nonzero(valid))
        if nb == 0:
            return
        v = x[valid].astype(np.float64)
        sb = float(v.sum())
        mb = sb / nb
        m2b = float(np.dot(v - mb, v - mb))
        if self.n == 0:
            self.mean, self.m2 = mb, m2b
        else:
            n = self.n + nb
            delta = mb - self.mean
            self.mean += delta * nb / n
            self.m2 += m2b + delta * delta * self.n * nb / n
        self.n += nb
        self.total += sb
        self.sumsq += float(np.dot(v, v))
        self.zeros += int(np.count_nonzero(v == 0))
        if self.lval not in (0, 2):
            self.sumlval += float(np.sum(np.abs(v) ** self.lval))
        hi = np.where(valid, x, -np.inf)
        i, j = np.unravel_index(int(np.argmax(hi)), x.shape)
        if self.max is None or x[i, j] > self.max[0]:
            self.max = (float(x[i, j]), where(i, j))
        lo = np.where(valid, x, np.inf)
        i, j = np.unravel_index(int(np.argmin(lo)), x.shape)
        if self.min is None or x[i, j] < self.min[0]:
            self.min = (float(x[i, j]), where(i, j))

    def values(self) -> dict:
        """The statistics (None where undefined, e.g. no samples)."""
        n = self.n
        if n == 0:
            return {"rms": None, "mean": None, "norm": None, "var": None, "std": None,
                    "max": None, "min": None, "nonzero": 0, "samples": 0}
        if self.lval == 2:
            norm = np.sqrt(self.sumsq)
        elif self.lval == 0:
            norm = float(n - self.zeros)
        else:
            norm = self.sumlval ** (1.0 / self.lval)
        var = self.m2 / (n - 1) if n > 1 else 0.0
        return {"rms": float(np.sqrt(self.sumsq / n)), "mean": self.total / n,
                "norm": float(norm), "var": var, "std": float(np.sqrt(var)),
                "max": self.max[0], "min": self.min[0],
                "nonzero": n - self.zeros, "samples": n}


def per_trace(x: np.ndarray, mask: np.ndarray | None, lval: int) -> dict[str, np.ndarray]:
    """The statistics of each trace (NaN where a trace has no sample)."""
    x = np.asarray(x, dtype=np.float64)
    inside = np.ones(x.shape, bool) if mask is None else mask
    valid = inside & np.isfinite(x)
    v = np.where(valid, x, 0.0)
    n = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = v.sum(axis=1) / n
        sq = (v * v).sum(axis=1)
        dev = np.where(valid, x - mean[:, None], 0.0)
        var = np.where(n > 1, (dev * dev).sum(axis=1) / np.maximum(n - 1, 1), 0.0)
        zeros = (valid & (x == 0)).sum(axis=1)
        if lval == 2:
            norm = np.sqrt(sq)
        elif lval == 0:
            norm = (n - zeros).astype(np.float64)
        else:
            norm = (np.abs(v) ** lval).sum(axis=1) ** (1.0 / lval)
        out = {"rms": np.sqrt(sq / n), "mean": mean, "norm": norm, "var": var,
               "std": np.sqrt(var),
               "max": np.where(n > 0, np.where(valid, x, -np.inf).max(axis=1), np.nan),
               "min": np.where(n > 0, np.where(valid, x, np.inf).min(axis=1), np.nan),
               "nonzero": n - zeros, "samples": n}
    for k in ("rms", "mean", "norm", "var", "std"):
        out[k] = np.where(n > 0, out[k], np.nan)
    return out


@register_module
class Stats(Module):
    """Sample statistics of a vector (after Madagascar's sfattr): over the whole
    stream, per gather, or per trace as attributes; gathers pass through."""
    name = "stats"
    examples = (
        "stats vector=TRACE",
        "stats vector=TRACE per=gather summary=stats.csv",
        "stats vector=MODEL per=trace want=rms,max out=m",
        "stats vector=TRACE from=wb_twt to=wb_twt+500 want=rms,max,min",
    )
    params = (
        Param("vector", "vector", default="TRACE", help="the vector measured"),
        Param("want", "strs", default="all", choices=CHOICES,
              help="statistics, as sfattr: rms, mean, norm, var, std, max, min, nonzero, "
                   "samples; short (% zeros, min, max); all (every one but short)"),
        Param("lval", "int", default=2,
              help="order of the norm: (sum |x|^lval)^(1/lval); 0 counts non-zero samples"),
        Param("per", "str", default="all", choices=("all", "gather", "trace"),
              help="all: one report for the stream (sfattr); gather: one per gather; "
                   "trace: values stored as attributes (out=)"),
        Param("from", "expr", units="ms",
              help="window start: a number, attribute or expression (with to=)"),
        Param("to", "expr", units="ms", help="window end, inclusive (with from=)"),
        Param("summary", "path", help="CSV of the report (per=all: one row; per=gather: "
                                      "one row per gather)"),
        Param("out", "str", help="per=trace: prefix of the new attributes (out=m: m_rms, "
                                 "m_max, ...)"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requires_gathers = self.values["per"] == "gather"
        self.emit = None            # report lines: the run log, or print for `wiz stats`

    # -- validation -----------------------------------------------------------
    def _fail(self, param, msg):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=param is not None)

    @property
    def wants(self) -> list[str]:
        """Requested statistics, in sfattr's order ('short' handled apart)."""
        w = self.values["want"]
        return [s for s in WANTS if "all" in w or s in w]

    def validate(self, info):
        v = self.values
        if v["lval"] < 0:
            self._fail("lval", "must be >= 0")
        if (v["from"] is None) != (v["to"] is None):
            self._fail("from" if v["from"] is None else "to", "give both from= and to=")
        if v["from"] is not None and info.t0 is None and "delrt" not in info.attributes:
            self._fail("from", "the stream has no fixed t0 and no delrt attribute, so "
                               "sample times are unknown")
        per = v["per"]
        if per == "trace":
            if v["summary"] is not None:
                self._fail("summary", "not used with per=trace (the values are attributes)")
            if v["out"] is None:
                self._fail(None, "per=trace needs out=, the prefix of the new attributes "
                                 "(out=m: m_rms, m_max, ...)")
            if "short" in v["want"] and len(v["want"]) == 1:
                self._fail("want", "short is a report line, not an attribute; with "
                                   "per=trace choose statistics such as rms,max")
        elif v["out"] is not None:
            self._fail("out", f"only used with per=trace (per={per} writes a report)")
        summary = v["summary"]
        if summary is not None and not summary.parent.is_dir():
            self._fail("summary", f"directory {summary.parent} does not exist")
        self.info = info
        self.key_name = info.sort_keys[0].lstrip("-") if info.sort_keys else None
        out = info.replace()
        if per == "trace":
            self.attr_names = {}
            for s in self.wants:
                name = f"{v['out']}_{s}"
                if not is_attribute_name(name) or name in PROTECTED:
                    self._fail("out", f"{name!r} cannot be used as an attribute name")
                if name in info.attributes:
                    self._fail("out", f"attribute {name!r} already exists")
                self.attr_names[s] = name
                out.attributes[name] = {"type": "i32" if s in COUNTS else "f32",
                                        "created_by": "stats"}
        self.start()
        return out

    # -- data -----------------------------------------------------------------
    def start(self) -> None:
        self.acc = Accumulator(self.values["lval"])
        self.rows: list[list] = []
        self.ntr = 0
        self.gathers = 0

    def _times(self, g) -> np.ndarray:
        """Sample times (ms): (1, nt) or (ntr, nt) with per-trace delrt."""
        info, offsets = self.info, np.arange(g.nt) * self.info.dt
        if info.t0 is not None:
            return (info.t0 + offsets)[None, :]
        if "delrt" in g.headers:
            return np.asarray(g.headers["delrt"], np.float64)[:, None] + offsets
        return None

    def _mask(self, g) -> np.ndarray | None:
        v = self.values
        if v["from"] is None:
            return None
        lo = v["from"].evaluate(g.headers, g.ntr)
        hi = v["to"].evaluate(g.headers, g.ntr)
        t = self._times(g)
        tol = 1e-6 * self.info.dt
        return np.broadcast_to((t >= lo[:, None] - tol) & (t <= hi[:, None] + tol),
                               (g.ntr, g.nt))

    def _where(self, g):
        times = self._times(g)
        names = [n for n in ("wiz_id", self.key_name, "offset")
                 if n is not None and n in g.headers]
        names = list(dict.fromkeys(names))

        def where(i, j):
            loc = {n: g.headers[n][i].item() for n in names}
            loc["sample"] = int(j) + 1
            if times is not None:
                loc["t"] = float(times[0 if times.shape[0] == 1 else i, j])
            return loc
        return where

    def process(self, g):
        v = self.values
        data, mask = g.vectors[v["vector"]], self._mask(g)
        self.ntr += g.ntr
        self.gathers += 1
        if v["per"] == "trace":
            stats = per_trace(data, mask, v["lval"])
            for s, name in self.attr_names.items():
                col = stats[s]
                g.headers[name] = col.astype(np.int32) if s in COUNTS else \
                    col.astype(np.float32)
        elif v["per"] == "gather":
            acc = Accumulator(v["lval"])
            acc.add(data, mask, self._where(g))
            self._report_gather(g, acc)
            self.acc.add(data, mask, self._where(g))
        else:
            self.acc.add(data, mask, self._where(g))
        yield g

    # -- report ---------------------------------------------------------------
    def _say(self, text: str) -> None:
        (self.emit or (lambda s: self.log.info("%s", s)))(text)

    @staticmethod
    def _at(loc: dict | None) -> str:
        if not loc:
            return ""
        trace = ", ".join(f"{k} {format_number(val)}" for k, val in loc.items()
                          if k not in ("sample", "t", "wiz_id"))
        head = f"wiz_id {loc['wiz_id']}" if "wiz_id" in loc else "trace"
        where = f"{head} ({trace})" if trace else head
        t = f", t = {format_number(loc['t'])} ms" if "t" in loc else \
            f", sample {loc['sample']}"
        return f" at {where}{t}"

    def _lines(self, acc: Accumulator) -> list[str]:
        """sfattr's report, with wiz positions."""
        val, v = acc.values(), self.values
        width = 13

        def num(x):
            return "-" if x is None else f"{x:{width}.6g}"
        lines = []
        for s in self.wants:
            label = {"norm": f"{v['lval']}-norm", "var": "variance", "std": "std dev",
                     "nonzero": "nonzero samples", "samples": "total samples"}.get(s, s)
            if s in COUNTS:
                lines.append(f"{label:>15} = {val[s]}")
            elif s in ("max", "min"):
                loc = acc.max if s == "max" else acc.min
                lines.append(f"{label:>15} = {num(val[s])}{self._at(loc[1] if loc else None)}")
            else:
                lines.append(f"{label:>15} = {num(val[s])}")
        if "short" in v["want"]:
            zeros = 100.0 * acc.zeros / acc.n if acc.n else 0.0
            lines.append(f"{zeros:6.2f}% zeros; min: {val['min']:g}; max: {val['max']:g}"
                         if acc.n else "no samples")
        if acc.nan:
            lines.append(f"{'NaN or inf':>15} = {acc.nan} (left out)")
        return lines

    def _row(self, key, ntr: int, acc: Accumulator) -> list:
        val = acc.values()
        row = [key, ntr]
        for s in self.wants:
            row.append(val[s])
            if s in ("max", "min"):
                loc = (acc.max if s == "max" else acc.min)
                loc = loc[1] if loc else {}
                row += [loc.get("wiz_id"), loc.get("t", loc.get("sample"))]
        return row + [acc.nan]

    def _header(self) -> list[str]:
        cols = [self.key_name or "key", "ntr"]
        for s in self.wants:
            cols.append(s)
            if s in ("max", "min"):
                t = "t" if self.info.t0 is not None or "delrt" in self.info.attributes \
                    else "sample"
                cols += [f"{s}_wiz_id", f"{s}_{t}"]
        return cols + ["nan"]

    def _report_gather(self, g, acc: Accumulator) -> None:
        vals = acc.values()
        parts = []
        for s in self.wants:
            x = vals[s]
            parts.append(f"{s}={x if s in COUNTS else ('-' if x is None else f'{x:.6g}')}")
        self._say(f"{self.name}: gather {g.key}: {' '.join(parts)}"
                  + (f" ({acc.nan} NaN/inf left out)" if acc.nan else ""))
        self.rows.append(self._row(g.key[0] if g.key else "", g.ntr, acc))

    def finish(self):
        v = self.values
        what = f"{v['vector']}" + (" in the window" if v["from"] is not None else "")
        if v["per"] == "trace":
            self._say(f"{self.name}: {', '.join(self.attr_names.values())} computed for "
                      f"{self.ntr} traces ({what})")
        else:
            scope = "the stream" if v["per"] == "all" else f"all {self.gathers} gathers"
            self._say(f"{self.name}: {what}, {scope} ({self.ntr} traces):")
            self._say("*" * 43)
            for line in self._lines(self.acc):
                self._say(line)
            self._say("*" * 43)
            if v["per"] == "all":
                self.rows = [self._row("all", self.ntr, self.acc)]
        if v["summary"] is not None and v["per"] != "trace":
            self._write_summary()
        return ()

    def _write_summary(self) -> None:
        path = self.values["summary"]
        tmp = _tmp_sibling(path)
        try:
            with tmp.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(self._header())
                for row in self.rows:
                    w.writerow(["" if x is None else format_number(x)
                                if isinstance(x, float) else x for x in row])
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self._say(f"{self.name}: summary of {len(self.rows)} row"
                  f"{'s' * (len(self.rows) != 1)} written to {path}")


def stats_dataset(path, select=None, chunk: int = 2000, emit=print, **params) -> Stats:
    """`wiz stats`: the stats module over a wiz dataset or SU file, report to emit."""
    from ..select import combined_mask
    from ..sorting import runs
    from .io import open_source, source_info

    m = Stats(**params)
    m.emit = emit
    sels = Param("select", "selector", multiple=True).convert_all(select, "stats") \
        if select is not None else []
    path = Path(path)
    if not path.exists():
        raise WizError(f"{path} does not exist")
    if m.values["per"] == "trace":
        raise WizError("wiz stats reports; per=trace (attributes) is for jobs, or use "
                       "per=all / per=gather")
    src = open_source(path)
    info = source_info(src)
    m.check_input(info)
    m.validate(info)
    for s in sels:
        m.require_attributes(info, [s.key], param="select")
    names = [s.key for s in sels]
    k0 = m.key_name if m.values["per"] == "gather" else None
    cols = src.columns(list(dict.fromkeys(names + ([k0] if k0 else []))))
    idx = (np.flatnonzero(combined_mask(sels, cols, src.ntr)) if sels
           else np.arange(src.ntr))
    vec = m.values["vector"]
    if vec not in src.vector_names:
        raise WizError(f"no vector {vec} in {path}; vectors: {', '.join(src.vector_names)}")

    def gather(sub, key):
        vecs, hdr = src.read(sub, [vec])
        return Gather(key, hdr, vecs)

    if k0:
        keys = np.asarray(cols[k0])[idx]
        for run in runs(keys):
            for _ in m.process(gather(idx[run], (keys[run.start].item(),))):
                pass
    else:
        for a in range(0, len(idx), chunk):
            for _ in m.process(gather(idx[a:a + chunk], None)):
                pass
    m.finish()
    return m
