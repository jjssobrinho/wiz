"""radon_demult: Radon demultiple with Madagascar's sfradon (skipped without it)."""
import os
import subprocess

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.adapters import find_program, rsf
from wiz.modules.io import In, Out
from wiz.modules.radon import RadonDemult
from wiz.modules.traces import Traces
from wiz.runtime import Flow

from test_io import Capture

SFRADON, _ = find_program("sfradon", "madagascar")
needs_sfradon = pytest.mark.skipif(SFRADON is None, reason="Madagascar's sfradon not found")

NT, DT, NX = 300, 4.0, 48
T = DT * np.arange(NT)
PARAMS = dict(x0=3000, qmin=-100, qmax=400, nq=126, cut=60, taper=20, out="R")


def ricker(tc, f=25.0):
    a = (np.pi * f * (T - tc) / 1000) ** 2
    return (1 - 2 * a) * np.exp(-a)


def offsets(jitter=0.0, seed=0):
    x = np.linspace(0, 3000, NX)
    if jitter:
        x = np.abs(x + np.random.default_rng(seed).uniform(-jitter, jitter, NX))
    return x


def parts(x):
    """An NMO-corrected CMP: a flat primary at 400 ms, a multiple at 800 ms with
    +200 ms of parabolic residual moveout at 3000 m."""
    prim = np.array([ricker(400) for _ in x])
    mult = np.array([ricker(800 + 200 * (xi / 3000) ** 2) for xi in x])
    return prim, mult


def make_cmps(path, jitter=0.0):
    """Two CMPs (cdp 1, 2) of primary + multiple, with a second vector EXTRA."""
    xs = [offsets(jitter, seed) for seed in (0, 1)]
    data = np.concatenate([sum(parts(x)) for x in xs]).astype(np.float32)
    hdr = {"cdp": np.repeat([1, 2], NX).astype(np.int32),
           "offset": np.concatenate(xs).astype(np.float32),
           "fldr": np.arange(2 * NX, dtype=np.int32)}
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=0.0, sorted_by=["cdp"]) as w:
        w.define("offset", "f32", units="m")
        w.append({"TRACE": data, "EXTRA": data * 2}, hdr)
    return wiz.open(path)


def run_radon(ds, log=None, **params):
    cap = Capture()
    flow = Flow([In(file=ds.path), RadonDemult(**{**PARAMS, **params}), cap])
    flow.run(progress_interval=1e9, log_path=log)
    return flow, cap


def gathers(cap, name="R"):
    return np.concatenate([g.vectors[name] for g in cap.gathers])


def corr(a, b):
    return float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum()))


# ----------------------------------------------------------------------------
# separation
# ----------------------------------------------------------------------------
@needs_sfradon
@pytest.mark.parametrize("jitter", [0.0, 25.0], ids=["regular", "irregular"])
def test_keep_multiples_and_primaries(tmp_path, jitter):
    ds = make_cmps(tmp_path / "a.wiz", jitter)
    prim, mult = parts(ds.header("offset")[:NX].astype(np.float64))
    _, cap = run_radon(ds)                                     # keep=multiples
    got = gathers(cap)[:NX]
    assert corr(got, mult) > 0.95
    assert abs((got * prim).sum()) < 0.1 * (prim ** 2).sum()   # little primary leaks in
    _, cap = run_radon(ds, keep="primaries")
    got = gathers(cap)[:NX]
    assert corr(got, prim) > 0.95
    assert abs((got * mult).sum()) < 0.1 * (mult ** 2).sum()


@needs_sfradon
def test_the_two_sides_add_up_to_the_whole_model(tmp_path):
    ds = make_cmps(tmp_path / "a.wiz")
    _, m = run_radon(ds, keep="multiples")
    _, p = run_radon(ds, keep="primaries")
    _, whole = run_radon(ds, cut=-1000, taper=0)               # every q on the multiples side
    np.testing.assert_allclose(gathers(m) + gathers(p), gathers(whole), atol=1e-5)


@needs_sfradon
def test_headers_wiz_id_and_other_vectors_unchanged(tmp_path):
    ds = make_cmps(tmp_path / "a.wiz")
    flow = Flow([In(file=ds.path), RadonDemult(**PARAMS), Out(file=tmp_path / "o.wiz")])
    flow.run(progress_interval=1e9)
    o = wiz.open(tmp_path / "o.wiz")
    assert o.attributes(hidden=True) == ds.attributes(hidden=True)
    for name in ds.attributes(hidden=True):
        np.testing.assert_array_equal(o.header(name), ds.header(name), err_msg=name)
    np.testing.assert_array_equal(o.vector("TRACE"), ds.vector("TRACE"))
    np.testing.assert_array_equal(o.vector("EXTRA"), ds.vector("EXTRA"))
    assert flow.infos[1].vectors["R"] == {"type": "f32"}


# ----------------------------------------------------------------------------
# the same as sfradon run by hand on .rsf files
# ----------------------------------------------------------------------------
def _sfradon_files(args, src, dst):
    """sfradon < src > dst on files: Madagascar then writes dst as a header and the
    samples as a separate binary in DATAPATH (here the test directory)."""
    env = {**os.environ, "DATAPATH": f"{dst.parent}/"}
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        subprocess.run([SFRADON, *args], stdin=fin, stdout=fout, check=True, env=env)


def _read_rsf_file(path):
    """(header, samples (n2, n1)) of an RSF header file and its binary (in=)."""
    hdr = rsf.parse_header(path.read_text(errors="replace").split("\014")[0])
    data = np.fromfile(hdr["in"], dtype="<f4")
    return hdr, data.reshape(-1, int(hdr["n1"]))


@needs_sfradon
def test_equals_sfradon_by_hand(tmp_path):
    ds = make_cmps(tmp_path / "a.wiz", jitter=25.0)
    _, cap = run_radon(ds, inversion="ls", eps=0.5)
    module_out = gathers(cap)[:NX]

    x = ds.header("offset")[:NX]
    (tmp_path / "off.rsf@").write_bytes(np.asarray(x, "<f4").tobytes())
    (tmp_path / "off.rsf").write_text(f'n1={NX} esize=4 data_format="native_float" '
                                      f'in="{tmp_path / "off.rsf@"}"\n')
    (tmp_path / "in.rsf").write_bytes(
        rsf.encode(ds.vector("TRACE")[:NX], DT, 0.0, 0.0, 1.0, "offset"))
    _sfradon_files(["adj=y", "parab=y", "x0=3000", "np=126", "p0=-0.1", "dp=0.004",
                    f"offset={tmp_path / 'off.rsf'}", "inv=y", "spk=n", "eps=0.5"],
                   tmp_path / "in.rsf", tmp_path / "model.rsf")
    hdr, model = _read_rsf_file(tmp_path / "model.rsf")
    assert model.shape == (126, NT) and hdr["in"].startswith(str(tmp_path))
    q = -100 + 4.0 * np.arange(126)
    u = np.clip((q - (60 - 10)) / 20, 0, 1)
    w = np.sin(0.5 * np.pi * u) ** 2                            # cosine ramp, 50..70 ms
    (tmp_path / "masked.rsf").write_bytes(rsf.encode(
        (model * w[:, None]).astype(np.float32), DT, 0.0, float(hdr["o2"]),
        float(hdr["d2"]), "p"))
    _sfradon_files(["adj=n", "parab=y", "x0=3000", f"nx={NX}",
                    f"offset={tmp_path / 'off.rsf'}"],
                   tmp_path / "masked.rsf", tmp_path / "out.rsf")
    _, by_hand = _read_rsf_file(tmp_path / "out.rsf")
    np.testing.assert_allclose(module_out, by_hand, rtol=0, atol=1e-6)


# ----------------------------------------------------------------------------
# options, log, errors
# ----------------------------------------------------------------------------
@needs_sfradon
def test_command_lines():
    m = RadonDemult(**PARAMS)
    m.lo, m.hi, m.n, m.units = m._axis()
    m.executable = "sfradon"
    assert m.forward_command("o.rsf") == [
        "sfradon", "adj=y", "parab=y", "x0=3000", "np=126", "p0=-0.1", "dp=0.004",
        "offset=o.rsf", "inv=y", "spk=y", "eps=1", "ns=1", "niter=100", "tol=1e-06",
        "perc=50", "fact=0.5"]
    assert m.inverse_command("o.rsf", 48) == ["sfradon", "adj=n", "parab=y", "x0=3000",
                                              "nx=48", "offset=o.rsf"]
    lin = RadonDemult(type="linear", pmin=-0.5, pmax=0.5, np=11, cut=0.1, out="R",
                      inversion="adjoint")
    lin.lo, lin.hi, lin.n, lin.units = lin._axis()
    lin.executable = "sfradon"
    assert lin.forward_command("o.rsf")[2:8] == ["parab=n", "x0=1000", "np=11", "p0=-0.5",
                                                 "dp=0.1", "offset=o.rsf"]
    assert lin.forward_command("o.rsf")[8:] == ["inv=n", "spk=n"]


@needs_sfradon
def test_linear_runs(tmp_path):
    ds = make_cmps(tmp_path / "a.wiz")
    _, cap = run_radon(ds, type="linear", x0=None, qmin=None, qmax=None, nq=None,
                       pmin=-0.6, pmax=0.6, np=61, cut=0.3, taper=0.05)
    assert gathers(cap).shape == (2 * NX, NT) and np.isfinite(gathers(cap)).all()


@needs_sfradon
def test_energy_log_and_process_count(tmp_path):
    ds = make_cmps(tmp_path / "a.wiz")
    cap = Capture()
    stats = Flow([In(file=ds.path), RadonDemult(**PARAMS), cap]).run(
        progress_interval=1e9, log_path=tmp_path / "r.log")
    log = (tmp_path / "r.log").read_text()
    assert log.count("radon_demult: gather (") == 2
    assert "model energy primaries side (q < 60 ms)" in log and "multiples side" in log
    assert "radon_demult: 2 gathers, median model energy on the multiples side" in log
    st = next(s for s in stats if s.name == "radon_demult")
    assert st.processes == 4                                   # forward + inverse per gather


@pytest.mark.parametrize("params, msg", [
    ({"x0": None}, "type=parabolic needs x0="),
    ({"pmin": -1}, "parameter 'pmin': not used by type=parabolic"),
    ({"type": "linear"}, "parameter 'x0': not used by type=linear"),
    ({"nq": 1}, "parameter 'nq': must be at least 2"),
    ({"qmax": -200}, "parameter 'qmax': must be larger than qmin"),
    ({"taper": -1}, "parameter 'taper': must be >= 0"),
    ({"out": "TRACE"}, "vector TRACE already exists"),
    ({"out": "low"}, "'low' is not a vector name"),
])
def test_validation_errors(tmp_path, params, msg):
    ds = make_cmps(tmp_path / "a.wiz")
    with pytest.raises(WizError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        Flow([In(file=ds.path), RadonDemult(**{**PARAMS, **params})]).validate(static=True)


def test_sfradon_missing(tmp_path, monkeypatch):
    ds = make_cmps(tmp_path / "a.wiz")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("RSFROOT", raising=False)
    with pytest.raises(WizError, match=r"sfradon not found on PATH or in \$RSFROOT/bin "
                                       r"\(RSFROOT is not set\); radon_demult runs "
                                       r"Madagascar's sfradon"):
        Flow([In(file=ds.path), RadonDemult(**PARAMS)]).validate(static=True)


@needs_sfradon
def test_cut_outside_the_axis_warns(tmp_path):
    ds = make_cmps(tmp_path / "a.wiz")
    flow = Flow([In(file=ds.path), RadonDemult(**{**PARAMS, "cut": 900})])
    flow.validate(static=True)
    assert any("outside the model axis [-100, 400] ms" in w.msg for w in flow.warnings)


@needs_sfradon
def test_needs_gathers(tmp_path):
    ds = make_cmps(tmp_path / "a.wiz")
    flow = Flow([In(file=ds.path), Traces("compute", name="Y", expr="TRACE"),
                 RadonDemult(**PARAMS)])
    flow.validate(static=True)                                  # sorted input: gathers
    with wiz.DatasetWriter(tmp_path / "u.wiz", nt=NT, dt=DT, t0=0.0) as w:
        w.define("offset", "f32")
        w.append(np.zeros((2, NT), np.float32), {"offset": np.array([0, 1], np.float32)})
    with pytest.raises(WizError, match="requires gathers"):
        Flow([In(file=tmp_path / "u.wiz"), RadonDemult(**PARAMS)]).validate(static=True)


@needs_sfradon
def test_workers_same_output_and_log(tmp_path):
    xs = [offsets(25.0, seed) for seed in range(6)]
    data = np.concatenate([sum(parts(x)) for x in xs]).astype(np.float32)
    with wiz.DatasetWriter(tmp_path / "six.wiz", nt=NT, dt=DT, t0=0.0, sorted_by=["cdp"]) as w:
        w.define("offset", "f32", units="m")
        w.append(data, {"cdp": np.repeat(np.arange(6), NX).astype(np.int32),
                        "offset": np.concatenate(xs).astype(np.float32)})
    ds = wiz.open(tmp_path / "six.wiz")
    results, logs = [], []
    for workers in (1, 3):
        log = tmp_path / f"w{workers}.log"
        cap = Capture()
        stats = Flow([In(file=ds.path), RadonDemult(**PARAMS, workers=workers), cap]).run(
            progress_interval=1e9, log_path=log)
        results.append(gathers(cap))
        logs.append([ln.split(" ", 2)[2] for ln in log.read_text().splitlines()
                     if "radon_demult: gather" in ln])
        assert next(s for s in stats if s.name == "radon_demult").processes == 12
    np.testing.assert_array_equal(results[0], results[1])
    assert logs[0] == logs[1] and len(logs[0]) == 6        # same lines, same order
    assert not list((tmp_path).glob("wiz-radon-*"))


def test_workers_must_be_positive(tmp_path):
    ds = make_cmps(tmp_path / "a.wiz")
    with pytest.raises(WizError, match="parameter 'workers': must be >= 1"):
        Flow([In(file=ds.path), RadonDemult(**PARAMS, workers=0)]).validate(static=True)
