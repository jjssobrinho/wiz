"""The `qcamp` module: RMS amplitude in a time window, per trace."""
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
