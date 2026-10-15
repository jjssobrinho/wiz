"""The `radon_demult` module: Radon demultiple with Madagascar's sfradon, per gather.

Each gather goes through sfradon twice, on pipes (wiz.adapters.pipe):

    forward   sfradon adj=y ...  data (ntr, nt)   -> model (np, nt)
    mask      in wiz: the multiples side of cut= (or the primaries side), tapered
    inverse   sfradon adj=n ...  masked model     -> the gather's own offsets

Offsets come from the offset attribute through an RSF file (sfradon's offset=),
so gathers need not be regular. Checked against system/seismic/Mradon.c:

* parab=y normalizes offsets to x**2/x0**2, so the model axis is the moveout in
  seconds at x0 (wiz: q in ms, divided by 1000 on the command line);
* parab=n with x0=1000 makes x in km, so the model axis is p in s/km;
* inv (default adj) is the damped (eps) least-squares inverse, spk (default inv)
  adds high-resolution sharpening (ns, niter, tol, perc, fact);
* the inverse (adj=n) takes the model axis from its input's n2/o2/d2 and needs nx=.
"""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np

from ..adapters import find_program, rsf
from ..adapters.descriptor import _atom
from ..adapters.pipe import Counters, Running, run
from ..dataset import WizError, is_vector_name
from ..runtime import Gather, Module, Param, register_module
from ..runtime.errors import ParamError
from ..runtime.parallel import OrderedWorkers
from .mute import TAPER_SHAPES

PROGRAM = "sfradon"
PARABOLIC = ("x0", "qmin", "qmax", "nq")
LINEAR = ("pmin", "pmax", "np")
HIRES = ("ns", "niter", "tol", "perc", "fact")


@register_module
class RadonDemult(Module):
    """Radon demultiple (Madagascar sfradon): forward transform, a mask at cut=, and the
    inverse back to the gather's offsets. Parabolic Radon expects NMO-corrected gathers."""
    name = "radon_demult"
    trace_behavior = "1:1"
    requires_gathers = True
    examples = (
        "radon_demult type=parabolic x0=3000 qmin=-100 qmax=500 nq=121 cut=60 taper=20 "
        "out=MULT",
        "radon_demult type=linear pmin=-0.5 pmax=0.5 np=101 cut=0.1 keep=primaries "
        "out=PRIM_RT",
    )
    params = (
        Param("type", "str", default="parabolic", choices=("parabolic", "linear"),
              help="parabolic: moveout q at the reference offset x0, for NMO-corrected "
                   "gathers; linear: slowness p (tau-p)"),
        Param("x0", "float", units="m", help="reference offset of q (parabolic; required)"),
        Param("qmin", "float", units="ms", help="smallest moveout at x0 (parabolic)"),
        Param("qmax", "float", units="ms", help="largest moveout at x0 (parabolic)"),
        Param("nq", "int", help="number of q values (parabolic)"),
        Param("pmin", "float", units="s/km", help="smallest slowness (linear)"),
        Param("pmax", "float", units="s/km", help="largest slowness (linear)"),
        Param("np", "int", help="number of p values (linear)"),
        Param("cut", "float", required=True,
              help="q (ms) or p (s/km) separating primaries (below) from multiples "
                   "(above): after NMO with primary velocities multiples are "
                   "under-corrected, at larger moveout"),
        Param("taper", "float", default=0.0,
              help="width of the cosine ramp centered on cut (same units); the two "
                   "keep= sides get complementary weights"),
        Param("keep", "str", default="multiples", choices=("multiples", "primaries"),
              help="which side of cut the inverse rebuilds (for data minus multiples, "
                   "subtract keep=multiples with traces compute)"),
        Param("inversion", "str", default="hires", choices=("hires", "ls", "adjoint"),
              help="hires: least squares plus sparseness sharpening (sfradon's default; "
                   "about 10 times slower than ls); ls: damped least squares; adjoint: "
                   "no inversion"),
        Param("eps", "float", default=1.0, help="damping of the least-squares inverse "
                                                "(hires, ls)"),
        Param("ns", "int", default=1, help="number of sharpening cycles (hires)"),
        Param("niter", "int", default=100, help="conjugate-gradient iterations (hires)"),
        Param("tol", "float", default=1e-6, help="inversion tolerance (hires)"),
        Param("perc", "float", default=50.0, help="percentage for sharpening (hires)"),
        Param("fact", "float", default=0.5, help="factor for sharpening (hires)"),
        Param("vector", "vector", default="TRACE", help="the vector to transform"),
        Param("out", "str", required=True, help="new vector receiving the result"),
        Param("workers", "int", default=1,
              help="gathers transformed at once (sfradon processes in parallel); the "
                   "results and the log are the same as with 1"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counters = Counters()
        self.running = Running()            # sfradon processes, killed on abort
        self.pool: OrderedWorkers | None = None
        self.tmpdir: str | None = None
        self.seq = 0                        # gathers prepared (names their offset files)
        self.shares: list[float] = []       # multiples-side share of model energy, per gather

    # -- instrumentation (read by Flow.run) -----------------------------------
    @property
    def processes(self) -> int:
        return self.counters.processes

    @property
    def external_seconds(self) -> float:
        return self.counters.seconds

    # -- validation -----------------------------------------------------------
    def _fail(self, param, msg, at_value=True):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=at_value and param is not None)

    def _axis(self) -> tuple[float, float, int, str]:
        """(first, last, count, units) of the model axis, checked."""
        v = self.values
        parabolic = v["type"] == "parabolic"
        mine, other = (PARABOLIC, LINEAR) if parabolic else (LINEAR, PARABOLIC)
        wrong = [p for p in other if v[p] is not None]
        if wrong:
            self._fail(wrong[0], f"not used by type={v['type']} (it takes "
                                 f"{', '.join(mine)})")
        missing = [p for p in mine if v[p] is None]
        if missing:
            self._fail(None, f"type={v['type']} needs {', '.join(p + '=' for p in missing)}")
        lo, hi, n = (v["qmin"], v["qmax"], v["nq"]) if parabolic else \
            (v["pmin"], v["pmax"], v["np"])
        count = "nq" if parabolic else "np"
        if n < 2:
            self._fail(count, "must be at least 2")
        if hi <= lo:
            self._fail("qmax" if parabolic else "pmax",
                       f"must be larger than {'qmin' if parabolic else 'pmin'} ({lo:g})")
        if parabolic and v["x0"] <= 0:
            self._fail("x0", "must be > 0")
        return lo, hi, n, "ms" if parabolic else "s/km"

    def validate(self, info):
        v = self.values
        self.lo, self.hi, self.n, self.units = self._axis()
        if v["taper"] < 0:
            self._fail("taper", "must be >= 0")
        if v["workers"] < 1:
            self._fail("workers", "must be >= 1")
        if not self.lo <= v["cut"] <= self.hi:
            self.warn(f"cut={v['cut']:g} is outside the model axis [{self.lo:g}, "
                      f"{self.hi:g}] {self.units}: one side is empty", "cut", at_value=True)
        out = v["out"]
        if not is_vector_name(out):
            self._fail("out", f"{out!r} is not a vector name (upper case: [A-Z][A-Z0-9_]*)")
        if out in info.vectors:
            self._fail("out", f"vector {out} already exists")
        self.require_attributes(info, ["offset"])
        if info.t0 is None and "delrt" not in info.attributes:
            self._fail(None, "the stream has no t0 and no delrt attribute; sfradon needs "
                             "the time of the first sample")
        exe, reason = find_program(PROGRAM, "madagascar")      # after the job's own mistakes
        if exe is None:
            self._fail(None, f"{reason}; radon_demult runs Madagascar's {PROGRAM}")
        self.executable = exe
        self.info = info
        result = info.replace()
        result.vectors[out] = {"type": "f32"}
        result.origins.pop(out, None)
        return result

    # -- the model axis and the mask ------------------------------------------
    @property
    def axis(self) -> np.ndarray:
        """Model axis values in wiz units (q in ms, or p in s/km)."""
        return self.lo + (self.hi - self.lo) / (self.n - 1) * np.arange(self.n)

    def multiples_weight(self) -> np.ndarray:
        """0 on the primaries side of cut, 1 on the multiples side, a cosine ramp of
        width taper centered on cut; keep=primaries uses 1 minus it."""
        v, x = self.values, self.axis
        if v["taper"] == 0:
            return (x > v["cut"]).astype(np.float64)
        u = np.clip((x - (v["cut"] - v["taper"] / 2)) / v["taper"], 0.0, 1.0)
        return TAPER_SHAPES["cosine"](u)

    def weights(self) -> np.ndarray:
        w = self.multiples_weight()
        return w if self.values["keep"] == "multiples" else 1.0 - w

    # -- command lines --------------------------------------------------------
    def _shape_args(self) -> list[str]:
        v = self.values
        if v["type"] == "parabolic":
            return ["parab=y", f"x0={_atom(float(v['x0']), 'madagascar')}"]
        return ["parab=n", "x0=1000"]

    def forward_command(self, offsets_file: str) -> list[str]:
        v = self.values
        scale = 1000.0 if v["type"] == "parabolic" else 1.0     # q: ms -> s
        d = (self.hi - self.lo) / (self.n - 1)
        args = [self.executable, "adj=y", *self._shape_args(), f"np={self.n}",
                f"p0={_atom(self.lo / scale, 'madagascar')}",
                f"dp={_atom(d / scale, 'madagascar')}", f"offset={offsets_file}"]
        inv = v["inversion"]
        args += {"hires": ["inv=y", "spk=y"], "ls": ["inv=y", "spk=n"],
                 "adjoint": ["inv=n", "spk=n"]}[inv]
        if inv != "adjoint":
            args.append(f"eps={_atom(float(v['eps']), 'madagascar')}")
        if inv == "hires":
            args += [f"{k}={_atom(v[k], 'madagascar')}" for k in HIRES]
        return args

    def inverse_command(self, offsets_file: str, ntr: int) -> list[str]:
        return [self.executable, "adj=n", *self._shape_args(), f"nx={ntr}",
                f"offset={offsets_file}"]

    # -- data -----------------------------------------------------------------
    def _t0(self, g: Gather) -> float:
        if self.info.t0 is not None:
            return self.info.t0
        delrt = np.asarray(g.headers["delrt"], dtype=np.float64)
        if g.ntr and np.any(delrt != delrt[0]):
            raise WizError(f"{self.name}: delrt varies within gather {g.key}, but a "
                           f"Madagascar time axis has a single origin o1")
        return float(delrt[0]) if g.ntr else 0.0

    def _prepare(self, g: Gather) -> tuple:
        """Main thread: the gather's offset file (one per gather in flight) and the
        forward payload; errors here stop the flow at this gather."""
        if self.tmpdir is None:
            self.tmpdir = tempfile.mkdtemp(prefix="wiz-radon-")
        self.seq += 1
        offsets = f"{self.tmpdir}/offsets_{self.seq}.rsf"
        rsf.write_file(offsets, np.asarray(g.headers["offset"], dtype=np.float64))
        t0 = self._t0(g)
        payload = rsf.encode(g.vectors[self.values["vector"]], self.info.dt, t0, 0.0, 1.0,
                             "offset")
        return offsets, payload, t0, g.ntr, g.nt

    def _transform(self, offsets: str, payload: bytes, t0: float, ntr: int, nt: int):
        """Worker thread: forward, mask, inverse. (result, multiples share, total)."""
        try:
            collector = rsf.Collector()
            run(self.forward_command(offsets), PROGRAM, payload, collector, self.log,
                self.counters, self.running)
            hdr, model = rsf.read_stream(collector.data(), PROGRAM)
            if model.shape != (self.n, nt):
                raise WizError(f"{self.name}: {PROGRAM} returned a model of {model.shape[0]}"
                               f" x {model.shape[1]} samples, expected {self.n} x {nt}")
            energy = (model.astype(np.float64) ** 2).sum(axis=1)
            mult, total = float((energy * self.multiples_weight()).sum()), float(energy.sum())
            masked = (model * self.weights()[:, None]).astype(np.float32)
            payload = rsf.encode(masked, self.info.dt, t0, float(hdr.get("o2", 0)),
                                 float(hdr.get("d2", 1)), "p")
            collector = rsf.Collector()
            run(self.inverse_command(offsets, ntr), PROGRAM, payload, collector, self.log,
                self.counters, self.running)
            data = rsf.decode(collector.data(), (ntr, nt), PROGRAM)
        finally:
            for f in (offsets, offsets + "@"):
                try:
                    os.unlink(f)
                except OSError:
                    pass
        return data, (mult / total if total > 0 else 0.0), total

    def _complete(self, g: Gather, result) -> Gather:
        """Main thread, in input order: log the gather and attach the result."""
        v = self.values
        data, share, total = result
        self.shares.append(share)
        self.log.info("%s: gather %s: model energy primaries side (%s < %g %s) %.1f%%, "
                      "multiples side %.1f%% (total %.3g)", self.name, g.key,
                      "q" if v["type"] == "parabolic" else "p", v["cut"], self.units,
                      100 * (1 - share), 100 * share, total)
        vectors = dict(g.vectors)
        vectors[v["out"]] = data
        return Gather(g.key, dict(g.headers), vectors)

    def process(self, g: Gather):
        job = self._prepare(g)
        if self.values["workers"] == 1:
            yield self._complete(g, self._transform(*job))
            return
        if self.pool is None:
            self.pool = OrderedWorkers(self.values["workers"], self.name)
        for done, result in self.pool.push(g, self._transform, *job):
            yield self._complete(done, result)

    def _cleanup(self) -> None:
        if self.tmpdir is not None:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
            self.tmpdir = None

    def finish(self):
        if self.pool is not None:
            try:
                for done, result in self.pool.drain():
                    yield self._complete(done, result)
            finally:
                self.pool.close()
                self.pool = None
        self._cleanup()
        if self.shares:
            self.log.info("%s: %d gathers, median model energy on the multiples side "
                          "%.1f%% (%d %s runs)", self.name, len(self.shares),
                          100 * float(np.median(self.shares)), self.processes, PROGRAM)

    def abort(self) -> None:
        self.running.kill()
        if self.pool is not None:
            self.pool.close(cancel=True)
            self.pool = None
        self._cleanup()
