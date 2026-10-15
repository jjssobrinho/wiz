"""The `mute` module: zero samples above, below, inside or outside a time curve,
with a taper; after SU's sumute.

Every side is built from two weights over sample time t, for a boundary time tb
and a taper of length T (ms):

    keep_after(tb)    0 before tb, 1 after it   (side=above)
    keep_before(tb)   1 before tb, 0 after it   (side=below)
    inside  [a, b]    max(keep_before(a), keep_after(b))
    outside [a, b]    min(keep_after(a), keep_before(b))

taper_at places the ramp of each weight: on the kept side of tb (data, as
sumute), on the muted side (mute) or across it (center). With no taper the
boundary sample is muted too: keep_after(tb) is 1 only for t > tb.
"""
from __future__ import annotations

import numpy as np

from ..dataset import is_vector_name
from ..runtime import Module, Param, register_module
from ..runtime.errors import ParamError

SIDES = ("above", "below", "inside", "outside")
TAPER_AT = ("data", "mute", "center")

# u in [0, 1] -> weight in [0, 1], increasing, w(0) = 0 and w(1) = 1
TAPER_SHAPES = {
    "cosine": lambda u: np.sin(0.5 * np.pi * u) ** 2,          # sumute's sin^2
    "linear": lambda u: u,
    "sine": lambda u: np.sin(0.5 * np.pi * u),                  # w^2 + (1-w)'^2 = 1
    "blackman": lambda u: 0.42 - 0.5 * np.cos(np.pi * u) + 0.08 * np.cos(2 * np.pi * u),
}
CURVE = "curve"


@register_module
class Mute(Module):
    """Mute above, below, inside or outside a time curve, with a taper (after SU's sumute)."""
    name = "mute"
    examples = (
        "mute side=above time=wb_twt-100 taper=50 vectors=TRACE",
        "mute side=outside from=wb_twt-50 to=wb_twt+400 taper=30 vectors=TRACE,MODEL "
        "mask=MUTE_W",
        "mute side=above key=offset taper=20 vectors=TRACE\n"
        "        x=0     t=200\n"
        "        x=3000  t=1800",
        "mute side=inside from=abs(offset)/0.33-50 to=abs(offset)/0.33+50 vectors=TRACE",
    )
    params = (
        Param("side", "str", default="above", choices=SIDES,
              help="mute above (earlier than) or below the time, inside the band "
                   "from..to, or outside it (keep only the band)"),
        Param("time", "expr", units="ms",
              help="mute time for side=above/below: a number, attribute or expression, "
                   "e.g. wb_twt-100"),
        Param("from", "expr", units="ms", help="band start for side=inside/outside"),
        Param("to", "expr", units="ms", help="band end for side=inside/outside"),
        Param("x", "float", table=CURVE,
              help="curve position (value of key); rows in increasing x"),
        Param("t", "float", table=CURVE, units="ms",
              help="curve time at x; linear between rows, constant beyond the ends"),
        Param("twindow", "float", table=CURVE, units="ms",
              help="band width at x for side=inside/outside: the band is t -+ twindow/2"),
        Param("key", "str", refers="attribute",
              help="attribute giving x for the curve (default: offset)"),
        Param("absolute", "bool", default=True, help="use |key| for the curve"),
        Param("taper", "float", default=0.0, units="ms", help="taper length"),
        Param("taper_shape", "str", default="cosine", choices=tuple(TAPER_SHAPES),
              help="cosine (sin^2, as sumute), linear, sine (power-complementary) "
                   "or blackman (smoothest)"),
        Param("taper_at", "str", default="data", choices=TAPER_AT,
              help="where the taper lies: in the kept data next to the mute time "
                   "(as sumute), inside the muted zone, or centered on the time"),
        Param("vectors", "vectors",
              help="vectors to mute, e.g. TRACE or TRACE,MODEL (required unless apply=false)"),
        Param("mask", "str", help="also output the weights (0..1) as this new vector"),
        Param("apply", "bool", default=True,
              help="multiply the vectors by the weights (false: output the mask only)"),
        Param("set_headers", "bool", default=True,
              help="store the mute time in muts (side=above) or mute (side=below), "
                   "f32 ms, as sumute"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ntr = self.partly = self.fully = self.inverted = 0

    # -- validation -----------------------------------------------------------
    def _fail(self, param, msg, at_value=True):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=at_value and param is not None)

    def _check_sources(self) -> None:
        v, side = self.values, self.values["side"]
        band = side in ("inside", "outside")
        table = v["x"] is not None or v["t"] is not None or v["twindow"] is not None
        given = [p for p in ("time", "from", "to") if v[p] is not None]
        wrong = [p for p in given if (p == "time") == band]
        if wrong:
            need = "from= and to=" if band else "time="
            self._fail(wrong[0], f"not used by side={side} (it takes {need} or an x/t table)")
        if table and given:
            self._fail(given[0], "give either the expression(s) or the x/t table, not both")
        if table:
            for p in ("x", "t") + (("twindow",) if band else ()):
                if v[p] is None or any(r is None for r in v[p]):
                    self._fail(p if v[p] is not None else None,
                               f"the x/t table needs {p}= in every row"
                               + (f" for side={side}" if p == "twindow" else ""),
                               at_value=False)
            if not band and any(r is not None for r in v["twindow"] or ()):
                self._fail("twindow", f"only used by side=inside/outside, not side={side}")
            x = np.asarray(v["x"], np.float64)
            if np.any(np.diff(x) <= 0):
                self._fail("x", "rows must be in strictly increasing x")
            if band and min(v["twindow"]) < 0:
                self._fail("twindow", "must be >= 0")
        elif band and len(given) < 2:
            self._fail(None, f"side={side} needs from= and to=, or an x/t/twindow table")
        elif not band and not given:
            self._fail(None, f"side={side} needs time= or an x/t table")
        self.table = table
        if v["key"] is not None and not table:
            self._fail("key", "only used with an x/t table")

    def validate(self, info):
        v = self.values
        self._check_sources()
        if v["taper"] < 0:
            self._fail("taper", "must be >= 0")
        self.key = v["key"] or "offset"
        if self.table:
            self.require_attributes(info, [self.key], param="key" if v["key"] else None)
        if info.t0 is None and "delrt" not in info.attributes:
            self._fail(None, "the stream has no fixed t0 and no delrt attribute, so sample "
                             "times are unknown")
        out = info.replace()
        mask = v["mask"]
        if mask is not None:
            if not is_vector_name(mask):
                self._fail("mask", f"{mask!r} is not a vector name (upper case: "
                                   f"[A-Z][A-Z0-9_]*)")
            if mask in info.vectors:
                self._fail("mask", f"vector {mask} already exists")
            out.vectors[mask] = {"type": "f32"}
            out.origins.pop(mask, None)
        elif not v["apply"]:
            self._fail("apply", "apply=false needs mask= (otherwise nothing is output)")
        for name in (v["vectors"] if v["apply"] and v["vectors"] else ()):
            out.origins.pop(name, None)         # rewritten here: this module is the origin
        if v["apply"] and v["vectors"] is None:
            self._fail(None, "missing parameter 'vectors': name the vectors to mute, "
                             "e.g. vectors=TRACE (or apply=false mask=NAME for the mask only)")
        if not v["apply"] and v["vectors"] is not None:
            self._fail("vectors", "not used with apply=false (nothing is muted)")
        self.header = ({"above": "muts", "below": "mute"}.get(v["side"])
                       if v["set_headers"] else None)
        if self.header is not None:
            spec = out.attributes.get(self.header)
            if spec is None:
                out.attributes[self.header] = {"type": "f32", "units": "ms",
                                               "created_by": "mute"}
            out.origins.pop(self.header, None)
            self.header_type = np.dtype({"i32": np.int32, "i64": np.int64, "f32": np.float32,
                                         "f64": np.float64}[(spec or {"type": "f32"})["type"]])
        self.info = info
        return out

    # -- data -----------------------------------------------------------------
    def _times(self, g) -> tuple[np.ndarray, ...]:
        """Boundary times per trace, ms: (tb,) for above/below, (a, b) for a band."""
        v = self.values
        if not self.table:
            names = ("from", "to") if v["side"] in ("inside", "outside") else ("time",)
            return tuple(np.broadcast_to(v[n].evaluate(g.headers, g.ntr), (g.ntr,))
                         .astype(np.float64) for n in names)
        x = np.asarray(g.headers[self.key], np.float64)
        if v["absolute"]:
            x = np.abs(x)
        t = np.interp(x, v["x"], v["t"])
        if v["side"] in ("above", "below"):
            return (t,)
        half = np.interp(x, v["x"], v["twindow"]) / 2
        return t - half, t + half

    def _sample_times(self, g) -> np.ndarray:
        info = self.info
        offsets = np.arange(g.nt) * info.dt
        if info.t0 is not None:
            return (info.t0 + offsets)[None, :]                                # (1, nt)
        return np.asarray(g.headers["delrt"], np.float64)[:, None] + offsets   # (ntr, nt)

    def _ramp(self, t, tb, after: bool) -> np.ndarray:
        """keep_after(tb) (after=True) or keep_before(tb), shape (ntr, nt)."""
        v, T = self.values, self.values["taper"]
        tb = tb[:, None]
        tol = 1e-6 * self.info.dt           # absorb rounding in t0 + i*dt
        if T == 0:
            return (t > tb + tol) if after else (t < tb - tol)
        shift = {"data": 0.0, "mute": -T, "center": -T / 2}[v["taper_at"]]
        if after:
            u = (t - (tb + shift)) / T
        else:
            u = ((tb - shift) - t) / T
        return TAPER_SHAPES[v["taper_shape"]](np.clip(u, 0.0, 1.0))

    def weights(self, g) -> tuple[np.ndarray, np.ndarray]:
        """(weights (ntr, nt) float64, boundary times of the first edge)."""
        side = self.values["side"]
        t = self._sample_times(g)
        times = self._times(g)
        if side == "above":
            w = self._ramp(t, times[0], after=True)
        elif side == "below":
            w = self._ramp(t, times[0], after=False)
        else:
            a, b = times
            self.inverted += int(np.count_nonzero(a > b))
            if side == "inside":
                w = np.maximum(self._ramp(t, a, after=False), self._ramp(t, b, after=True))
            else:
                w = np.minimum(self._ramp(t, a, after=True), self._ramp(t, b, after=False))
        return np.broadcast_to(np.asarray(w, np.float64), (g.ntr, g.nt)), times[0]

    def process(self, g):
        v = self.values
        w, tb = self.weights(g)
        w32 = w.astype(np.float32)
        if v["apply"]:
            for name in v["vectors"]:
                g.vectors[name] = g.vectors[name] * w32
        if v["mask"] is not None:
            g.vectors[v["mask"]] = w32
        if self.header is not None:
            if self.header_type.kind == "i":
                tb = np.rint(tb)
            g.headers[self.header] = tb.astype(self.header_type)
        self.ntr += g.ntr
        self.fully += int(np.count_nonzero((w32 == 0).all(axis=1)))
        self.partly += int(np.count_nonzero((w32 < 1).any(axis=1)))
        yield g

    def finish(self):
        v = self.values
        what = "masked" if not v["apply"] else "muted"
        self.log.info("%s: side=%s: %d of %d traces %s (%d entirely)", self.name, v["side"],
                      self.partly, self.ntr, what, self.fully)
        if self.inverted:
            self.log.warning("%s: warning: %d traces have an inverted band (start after end): "
                             "%s", self.name, self.inverted,
                             "nothing muted" if v["side"] == "inside" else "entirely muted")
        return ()
