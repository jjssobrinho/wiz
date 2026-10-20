"""The `rankreduce` module: random-noise attenuation by f-x rank reduction, per gather.

The numerical kernel is wiz.fxrank (numpy only): each window of a gather goes to
the frequency domain, each frequency slice in [fmin, fmax] is rank-reduced
through its Hankel matrix (method=mssa: truncated SVD; method=drr: damped
truncated SVD), and the windows are merged with tapers whose weights add up to
one. Traces are taken in gather order as equally spaced. Gathers with fewer than
2*rank+1 traces pass unchanged; dead traces stay zero.

The defaults were checked on one controlled dataset (README, *Random noise:
rankreduce*); they are a starting point, not a tuning.

References:
    Oropeza, V., and M. Sacchi, 2011, Simultaneous seismic data denoising and
    reconstruction via multichannel singular spectrum analysis: Geophysics,
    76(3), V25-V32.
    Huang, W., R. Wang, Y. Chen, H. Li, and S. Gan, 2016, Damped multichannel
    singular spectrum analysis for 3D random noise attenuation: Geophysics,
    81(4), V261-V270.
"""
from __future__ import annotations

import numpy as np

from .. import fxrank
from ..dataset import WizError, is_vector_name
from ..runtime import Gather, Module, Param, register_module
from ..runtime.errors import ParamError
from ..runtime.parallel import OrderedWorkers
from .mute import TAPER_SHAPES


@register_module
class RankReduce(Module):
    """Random-noise attenuation by f-x rank reduction per gather: truncated SVD of each
    frequency slice's Hankel matrix (mssa), or damped (drr), in overlapping windows."""
    name = "rankreduce"
    trace_behavior = "1:1"
    requires_gathers = True
    examples = (
        "rankreduce method=mssa rank=3 fmax=80 noise=NOISE",
        "rankreduce method=drr rank=3 damping=4 twin=400 tover=80 xwin=30 xover=8 out=DRR",
    )
    params = (
        Param("method", "str", default="drr", choices=("mssa", "drr"),
              help="mssa: truncated SVD (Oropeza & Sacchi 2011); drr: the kept singular "
                   "values damped as well (Huang et al. 2016), removing the residual "
                   "noise mssa leaves; try mssa when drr removes too much signal"),
        Param("rank", "int", default=3,
              help="singular values kept: roughly the number of distinct local dips per "
                   "window; raise it if signal leaks into noise=, lower it if noise remains"),
        Param("damping", "float", default=4.0,
              help="damping factor K (drr only): s_i * (1 - (s_rank+1 / s_i)^K); "
                   "smaller damps more, large gives mssa; lower it if noise remains, "
                   "raise it if signal leaks into noise="),
        Param("fmin", "float", default=0.0, units="Hz",
              help="lowest frequency processed; frequencies outside fmin..fmax pass "
                   "unchanged; raise it to keep low-frequency signal out of the "
                   "reduction"),
        Param("fmax", "float", allow_none=True, units="Hz",
              help="highest frequency processed (default: Nyquist); set it near the top "
                   "of the signal band to save time above it"),
        Param("twin", "float", default=500.0, units="ms",
              help="time window length (rounded to whole samples); shorten it where "
                   "events curve, so they look linear within a window"),
        Param("tover", "float", default=100.0, units="ms",
              help="time window overlap; raise it (up to half of twin) if window "
                   "edges show"),
        Param("xwin", "int", default=30, units="traces",
              help="spatial window length (at least 2*rank+1); narrow it where dips "
                   "change across the gather, widen it with rank"),
        Param("xover", "int", default=10, units="traces",
              help="spatial window overlap; raise it (up to half of xwin) if window "
                   "edges show"),
        Param("taper", "str", default="cosine", choices=tuple(TAPER_SHAPES),
              help="ramp across window overlaps; the merged weights add up to one; "
                   "rarely needs changing"),
        Param("vector", "vector", default="TRACE",
              help="the vector to denoise; any vector of the stream, e.g. a model"),
        Param("out", "str", allow_none=True,
              help="vector receiving the result (default: overwrite vector); set it to "
                   "keep the input for comparison"),
        Param("noise", "str", help="also output the removed part (vector - out) as this "
                                   "new vector; check it for signal (coherent events) "
                                   "when adjusting rank and damping"),
        Param("workers", "int", default=1,
              help="gathers processed at once (threads); the results and the log are "
                   "the same as with 1; gains level off well below the number of cores "
                   "(4 ran about 2.5 times faster than 1 on 12 cores); time a few values"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool: OrderedWorkers | None = None
        self.gathers = self.ntr = self.small = self.dead = 0
        self.energy_in = self.energy_removed = 0.0
        self.shares: list[float] = []

    def configure(self, action=None, /, *, base_dir=None, **values) -> None:
        """As Module.configure; damping keeps its default only with method=drr, so an
        explicit damping= with mssa is an error and job_line() leaves it out."""
        super().configure(action, base_dir=base_dir, **values)
        if self.values["method"] == "mssa" and values.get("damping") is None:
            self.values["damping"] = None

    # -- validation -----------------------------------------------------------
    def _fail(self, param, msg, at_value=True):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=at_value and param is not None)

    def _check_method(self) -> None:
        v = self.values
        if v["rank"] < 1:
            self._fail("rank", "must be >= 1")
        if v["method"] == "mssa" and v["damping"] is not None:
            self._fail("damping", "not used by method=mssa (it takes rank=)")
        if v["method"] == "drr" and v["damping"] <= 0:
            self._fail("damping", "must be > 0")

    def _check_band(self, dt: float) -> None:
        v = self.values
        nyquist = 500.0 / dt
        if v["fmin"] < 0:
            self._fail("fmin", "must be >= 0")
        if v["fmax"] is not None and v["fmax"] > nyquist:
            self._fail("fmax", f"{v['fmax']:g} Hz is above Nyquist ({nyquist:g} Hz for "
                               f"dt={dt:g} ms)")
        self.fmax = nyquist if v["fmax"] is None else v["fmax"]
        if self.fmax <= v["fmin"]:
            self._fail("fmax" if v["fmax"] is not None else "fmin",
                       f"must be larger than fmin ({v['fmin']:g})" if v["fmax"] is not None
                       else f"must be smaller than Nyquist ({nyquist:g} Hz for dt={dt:g} ms)")

    def _check_windows(self, info) -> None:
        v, dt = self.values, info.dt
        self.nt_win = int(round(v["twin"] / dt))
        self.nt_over = int(round(v["tover"] / dt))
        if self.nt_win < 2:
            self._fail("twin", f"{v['twin']:g} ms is less than 2 samples (dt={dt:g} ms)")
        if v["tover"] < 0:
            self._fail("tover", "must be >= 0")
        if self.nt_over >= self.nt_win:
            self._fail("tover", f"must be smaller than twin ({v['twin']:g} ms)")
        need = 2 * v["rank"] + 1
        if v["xwin"] < need:
            self._fail("xwin", f"{v['xwin']} traces is too few for rank={v['rank']} "
                               f"(needs at least 2*rank+1 = {need})")
        if v["xover"] < 0:
            self._fail("xover", "must be >= 0")
        if v["xover"] >= v["xwin"]:
            self._fail("xover", f"must be smaller than xwin ({v['xwin']})")
        if self.nt_win > info.nt:
            self.warn(f"twin={v['twin']:g} is longer than the traces "
                      f"({info.nt * dt:g} ms): one time window", "twin", at_value=True)

    def _new_vector(self, param: str, name: str, info) -> None:
        if not is_vector_name(name):
            self._fail(param, f"{name!r} is not a vector name (upper case: [A-Z][A-Z0-9_]*)")
        if name in info.vectors:
            self._fail(param, f"vector {name} already exists")

    def validate(self, info):
        v = self.values
        self._check_method()
        self._check_band(info.dt)
        self._check_windows(info)
        vec = v["vector"]
        self.out_name = out_name = v["out"] or vec
        if out_name != vec:
            self._new_vector("out", out_name, info)
        noise = v["noise"]
        if noise is not None:
            if noise in (vec, out_name):
                self._fail("noise", f"must differ from vector and out ({vec}"
                                    + (f", {out_name})" if out_name != vec else ")"))
            self._new_vector("noise", noise, info)
        if v["workers"] < 1:
            self._fail("workers", "must be >= 1")
        if info.t0 is None and "delrt" not in info.attributes:
            self._fail(None, "the stream has no fixed t0 and no delrt attribute, so sample "
                             "times are unknown")
        self.info = info
        out = info.replace()
        for name in (out_name, noise):
            if name is not None:
                out.vectors.setdefault(name, {"type": "f32"})
                out.origins.pop(name, None)
        return out

    # -- data -----------------------------------------------------------------
    def _check_times(self, g: Gather) -> None:
        if self.info.t0 is not None or not g.ntr:
            return
        delrt = np.asarray(g.headers["delrt"], dtype=np.float64)
        if np.any(delrt != delrt[0]):
            raise WizError(f"{self.name}: delrt varies within gather {g.key}; f-x rank "
                           f"reduction needs one time axis per gather")

    def _reduce(self, data: np.ndarray) -> np.ndarray:
        """Worker thread: the denoised samples of one gather."""
        v = self.values
        if data.shape[0] < 2 * v["rank"] + 1:
            return data.copy()
        return fxrank.fx_rank_reduce(
            data, self.info.dt, v["rank"], v["damping"], v["fmin"], self.fmax,
            self.nt_win, self.nt_over, v["xwin"], v["xover"], TAPER_SHAPES[v["taper"]])

    def _complete(self, g: Gather, result: np.ndarray) -> Gather:
        """Main thread, in input order: statistics, the log line and the vectors."""
        v = self.values
        data = g.vectors[v["vector"]]
        removed = data - result
        e_in = float((data.astype(np.float64) ** 2).sum())
        e_rm = float((removed.astype(np.float64) ** 2).sum())
        small = data.shape[0] < 2 * v["rank"] + 1
        self.gathers += 1
        self.ntr += g.ntr
        self.small += small
        self.dead += int(np.count_nonzero(~np.any(data != 0, axis=1)))
        self.energy_in += e_in
        self.energy_removed += e_rm
        share = e_rm / e_in if e_in > 0 else 0.0
        if not small:
            self.shares.append(share)
        self.log.debug("%s: gather %s: %d traces, %s", self.name, g.key, g.ntr,
                       "too few traces, unchanged" if small
                       else f"removed {100 * share:.1f}% of the energy")
        vectors = dict(g.vectors)
        vectors[self.out_name] = result
        if v["noise"] is not None:
            vectors[v["noise"]] = removed
        return Gather(g.key, dict(g.headers), vectors)

    def process(self, g: Gather):
        self._check_times(g)
        data = g.vectors[self.values["vector"]]
        if self.values["workers"] == 1:
            yield self._complete(g, self._reduce(data))
            return
        if self.pool is None:
            workers = self.values["workers"]
            self.pool = OrderedWorkers(workers, self.name, lookahead=workers + 1)
        for done, result in self.pool.push(g, self._reduce, data):
            yield self._complete(done, result)

    def finish(self):
        if self.pool is not None:
            try:
                for done, result in self.pool.drain():
                    yield self._complete(done, result)
            finally:
                self.pool.close()
                self.pool = None
        v, dt = self.values, self.info.dt
        method = (f"method=drr rank={v['rank']} damping={v['damping']:g}"
                  if v["method"] == "drr" else f"method=mssa rank={v['rank']}")
        total = 100 * self.energy_removed / self.energy_in if self.energy_in > 0 else 0.0
        median = 100 * float(np.median(self.shares)) if self.shares else 0.0
        self.log.info("%s: %s, %g..%g Hz, windows %d samples (%g ms) overlap %d, %d traces "
                      "overlap %d: %d gathers, %d traces, removed %.1f%% of the energy "
                      "(median per gather %.1f%%)", self.name, method, v["fmin"], self.fmax,
                      self.nt_win, self.nt_win * dt, self.nt_over, v["xwin"], v["xover"],
                      self.gathers, self.ntr, total, median)
        if self.small:
            self.log.warning("%s: warning: %d gathers had fewer than 2*rank+1 = %d traces "
                             "and pass unchanged", self.name, self.small, 2 * v["rank"] + 1)
        if self.dead:
            self.log.info("%s: %d dead (all-zero) traces kept zero", self.name, self.dead)

    def abort(self) -> None:
        if self.pool is not None:
            self.pool.close(cancel=True)
            self.pool = None
