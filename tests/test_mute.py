"""The `mute` module: sides, time sources, tapers, mask, headers; and against SU's sumute."""
import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.cli import main
from wiz.modules.io import In, Out
from wiz.modules.mute import TAPER_SHAPES, Mute
from wiz.runtime import Flow, get_module

from test_io import Capture
from test_su_adapters import NT as SU_NT, data, run_direct, su, su_only  # noqa: F401 (fixtures)

NT, DT = 26, 4.0      # 0 .. 100 ms
TIMES = DT * np.arange(NT)


def make_ones(path, t0=0.0, delrt=None, extra=None):
    """2 shots x 3 traces of ones; offsets -500, 300, 100 / 100, 300, 500; wb 40 .. 60 ms."""
    hdr = {"fldr": np.repeat([1, 2], 3).astype(np.int32),
           "tracf": np.tile([1, 2, 3], 2).astype(np.int32),
           "offset": np.array([-500, 300, 100, 100, 300, 500], np.float32),
           "wb": np.array([40, 44, 48, 52, 56, 60], np.float32), **(extra or {})}
    if delrt is not None:
        hdr["delrt"] = np.asarray(delrt, np.float32)
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=t0, sorted_by=["fldr"]) as w:
        w.define("offset", "f32", units="m")
        w.define("wb", "f32", units="ms")
        if delrt is not None:
            w.define("delrt", "f32", units="ms")
        w.append(np.ones((6, NT), np.float32), hdr)
    return wiz.open(path)


def run_mute(ds, **params):
    if params.get("apply", True):
        params.setdefault("vectors", "TRACE")
    cap = Capture()
    flow = Flow([In(file=ds.path), Mute(**params), cap])
    flow.run(progress_interval=1e9)
    return flow, cap


def traces(cap, name="TRACE"):
    return np.concatenate([g.vectors[name] for g in cap.gathers])


def header(cap, name):
    return np.concatenate([g.headers[name] for g in cap.gathers])


@pytest.fixture
def ones(tmp_path):
    return make_ones(tmp_path / "a.wiz")


# ----------------------------------------------------------------------------
# sides, hard mutes
# ----------------------------------------------------------------------------
def test_above_and_below_hard(ones):
    _, cap = run_mute(ones, time="40")
    np.testing.assert_array_equal(traces(cap)[0], (TIMES > 40).astype(np.float32))
    _, cap = run_mute(ones, side="below", time="40")
    np.testing.assert_array_equal(traces(cap)[0], (TIMES < 40).astype(np.float32))


def test_above_attribute_expression(ones):
    _, cap = run_mute(ones, time="wb-10")
    want = (TIMES[None, :] > ones.header("wb")[:, None] - 10).astype(np.float32)
    np.testing.assert_array_equal(traces(cap), want)
    np.testing.assert_array_equal(header(cap, "muts"), ones.header("wb") - 10)


def test_inside_and_outside(ones):
    _, cap = run_mute(ones, side="inside", **{"from": "wb", "to": "wb+20"})
    wb = ones.header("wb")[:, None]
    zone = (TIMES >= wb) & (TIMES <= wb + 20)
    np.testing.assert_array_equal(traces(cap), (~zone).astype(np.float32))
    _, cap = run_mute(ones, side="outside", **{"from": "wb", "to": "wb+20"})
    keep = (TIMES > wb) & (TIMES < wb + 20)
    np.testing.assert_array_equal(traces(cap), keep.astype(np.float32))


def test_inverted_band_is_counted_and_logged(ones, tmp_path):
    flow = Flow([In(file=ones.path), Mute(side="inside", vectors="TRACE", **{"from": "60", "to": "40"}),
                 Out(file=tmp_path / "b.wiz")])
    flow.run(progress_interval=1e9, log_path=tmp_path / "m.log")
    log = (tmp_path / "m.log").read_text()
    assert "warning: 6 traces have an inverted band (start after end): nothing muted" in log
    assert np.all(wiz.open(tmp_path / "b.wiz").vector("TRACE") == 1)


def test_per_trace_delrt(tmp_path):
    delrt = [0, 8, 16, 0, 8, 16]
    ds = make_ones(tmp_path / "a.wiz", t0=None, delrt=delrt)
    _, cap = run_mute(ds, time="40")
    t = np.asarray(delrt, np.float64)[:, None] + TIMES
    np.testing.assert_array_equal(traces(cap), (t > 40).astype(np.float32))


def test_mute_time_off_the_trace(ones):
    _, cap = run_mute(ones, time="-50", taper=8)
    assert np.all(traces(cap) == 1)
    _, cap = run_mute(ones, time="500", taper=8)
    assert np.all(traces(cap) == 0)


# ----------------------------------------------------------------------------
# tapers
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("shape", sorted(TAPER_SHAPES))
def test_taper_shapes_go_from_0_to_1(shape):
    u = np.linspace(0, 1, 101)
    w = TAPER_SHAPES[shape](u)
    assert w[0] == pytest.approx(0, abs=1e-12) and w[-1] == pytest.approx(1)
    assert np.all(np.diff(w) >= -1e-12)


@pytest.mark.parametrize("at, start", [("data", 40), ("mute", 24), ("center", 32)])
@pytest.mark.parametrize("shape", sorted(TAPER_SHAPES))
def test_taper_position_and_shape(ones, at, start, shape):
    _, cap = run_mute(ones, time="40", taper=16, taper_at=at, taper_shape=shape)
    want = TAPER_SHAPES[shape](np.clip((TIMES - start) / 16, 0, 1))
    np.testing.assert_allclose(traces(cap)[0], want, atol=1e-6)
    _, cap = run_mute(ones, side="below", time="40", taper=16, taper_at=at, taper_shape=shape)
    want = TAPER_SHAPES[shape](np.clip((80 - start - TIMES) / 16, 0, 1))
    np.testing.assert_allclose(traces(cap)[0], want, atol=1e-6)


def test_cosine_taper_is_sumute_sin2(ones):
    """sumute: sample nmute + k (k = 0..n-1) times sin^2((k+1) pi / 2n), zero before."""
    n = 4
    _, cap = run_mute(ones, time=str(40 - DT), taper=n * DT)
    w = traces(cap)[0]
    assert np.all(w[:10] == 0) and np.all(w[10 + n:] == 1)
    np.testing.assert_allclose(w[10:10 + n],
                               np.sin((np.arange(n) + 1) * np.pi / (2 * n)) ** 2, atol=1e-6)


def test_band_tapers_on_both_edges(ones):
    _, cap = run_mute(ones, side="outside", taper=8, **{"from": "20", "to": "80"})
    w = traces(cap)[0]
    np.testing.assert_allclose(w[5:8], [0, 0.5, 1], atol=1e-6)        # 20, 24, 28 ms
    np.testing.assert_allclose(w[18:21], [1, 0.5, 0], atol=1e-6)      # 72, 76, 80 ms


# ----------------------------------------------------------------------------
# curve table
# ----------------------------------------------------------------------------
def test_curve_table_interpolates_absolute_key(ones):
    _, cap = run_mute(ones, x=[100, 500], t=[20, 60])
    # |offset| -500, 300, 100 -> 60, 40, 20 ms
    np.testing.assert_array_equal(header(cap, "muts")[:3], [60, 40, 20])
    np.testing.assert_array_equal(traces(cap)[1], (TIMES > 40).astype(np.float32))
    _, cap = run_mute(ones, x=[100, 500], t=[20, 60], absolute=False)
    assert header(cap, "muts")[0] == 20                   # constant beyond the ends


def test_curve_table_with_twindow(ones):
    _, cap = run_mute(ones, side="inside", x=[0, 1000], t=[40, 40], twindow=[16, 16],
                      key="tracf")
    zone = (TIMES >= 32) & (TIMES <= 48)
    np.testing.assert_array_equal(traces(cap)[0], (~zone).astype(np.float32))


def test_job_file_table(ones, tmp_path):
    job = tmp_path / "m.job"
    job.write_text(f"in file={ones.path}\n"
                   "mute side=above key=offset taper=8 vectors=TRACE mask=W\n"
                   "        x=100  t=20\n"
                   "        x=500  t=60\n"
                   f"out file={tmp_path / 'b.wiz'}\n")
    assert main(["run", str(job)]) == 0
    b = wiz.open(tmp_path / "b.wiz")
    np.testing.assert_array_equal(b.header("muts"), [60, 40, 20, 20, 40, 60])
    np.testing.assert_array_equal(b.vector("W"), b.vector("TRACE"))


# ----------------------------------------------------------------------------
# mask, vectors, headers
# ----------------------------------------------------------------------------
def test_mask_only(ones):
    flow, cap = run_mute(ones, time="40", taper=8, mask="MASK", apply=False)
    assert np.all(traces(cap) == 1)
    want = TAPER_SHAPES["cosine"](np.clip((TIMES - 40) / 8, 0, 1))
    np.testing.assert_allclose(traces(cap, "MASK")[0], want, atol=1e-6)
    assert flow.infos[1].vectors["MASK"] == {"type": "f32"}


def test_several_vectors(ones):
    cap = Capture()
    from wiz.modules.traces import Traces
    Flow([In(file=ones.path), Traces("compute", name="MODEL", expr="TRACE*2"),
          Mute(time="40", vectors="TRACE,MODEL"), cap]).run(progress_interval=1e9)
    np.testing.assert_array_equal(traces(cap, "MODEL"), 2 * traces(cap))
    assert traces(cap)[0, 0] == 0


def test_headers(ones, tmp_path):
    flow, cap = run_mute(ones, side="below", time="wb")
    np.testing.assert_array_equal(header(cap, "mute"), ones.header("wb"))
    assert flow.infos[1].attributes["mute"] == {"type": "f32", "units": "ms",
                                                "created_by": "mute"}
    flow, cap = run_mute(ones, time="40", set_headers=False)
    assert "muts" not in flow.infos[1].attributes
    flow, cap = run_mute(ones, side="inside", **{"from": "20", "to": "40"})
    assert not {"muts", "mute"} & set(flow.infos[1].attributes)
    ds = make_ones(tmp_path / "i.wiz", extra={"muts": np.zeros(6, np.int32)})
    _, cap = run_mute(ds, time="40.6")
    assert header(cap, "muts").dtype == np.int32 and header(cap, "muts")[0] == 41


# ----------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("params, msg", [
    ({}, "side=above needs time= or an x/t table"),
    ({"side": "inside", "from": "1"}, "side=inside needs from= and to="),
    ({"side": "inside", "time": "1"}, "parameter 'time': not used by side=inside"),
    ({"from": "1", "to": "2"}, "parameter 'from': not used by side=above"),
    ({"time": "1", "x": [0], "t": [1]}, "either the expression(s) or the x/t table"),
    ({"x": [0, 1]}, "the x/t table needs t= in every row"),
    ({"x": [1, 0], "t": [1, 2]}, "rows must be in strictly increasing x"),
    ({"side": "inside", "x": [0], "t": [1]}, "needs twindow= in every row for side=inside"),
    ({"x": [0], "t": [1], "twindow": [5]}, "only used by side=inside/outside"),
    ({"time": "1", "key": "offset"}, "parameter 'key': only used with an x/t table"),
    ({"x": [0], "t": [1], "key": "nope"}, "unknown attribute(s) nope"),
    ({"time": "nope"}, "unknown attribute(s) nope"),
    ({"time": "1", "taper": -1}, "parameter 'taper': must be >= 0"),
    ({"time": "1", "mask": "lower"}, "'lower' is not a vector name"),
    ({"time": "1", "mask": "TRACE"}, "vector TRACE already exists"),
    ({"time": "1", "apply": False, "vectors": None}, "apply=false needs mask="),
    ({"time": "1", "vectors": None}, "missing parameter 'vectors': name the vectors to mute"),
    ({"time": "1", "apply": False, "mask": "W"}, "parameter 'vectors': not used with apply=false"),
    ({"time": "1", "vectors": "NOPE"}, "NOPE"),
])
def test_validation_errors(ones, params, msg):
    with pytest.raises(WizError) as e:
        Flow([In(file=ones.path), Mute(**{"vectors": "TRACE", **params})]).validate()
    assert msg in str(e.value)


def test_no_sample_times(tmp_path):
    ds = make_ones(tmp_path / "a.wiz", t0=None)
    with pytest.raises(WizError, match="no fixed t0 and no delrt"):
        Flow([In(file=ds.path), Mute(time="1", vectors="TRACE")]).validate()


# ----------------------------------------------------------------------------
# against sumute (the curated SU adapter runs the real program)
# ----------------------------------------------------------------------------
# sumute rounds mute times to samples, keeps the sample at a top mute time (wiz
# mutes it) and zeroes the band [center - w/2, center + w/2) in samples. Times
# below are on the 4 ms grid; the wiz side states the same mute in its own
# terms. hmute=key is time=key. The data: offsets 100..700, dt 4 ms, 64 samples.
SUMUTE_CASES = {
    "mode0 taper": (["xmute=100,700", "tmute=0.04,0.16", "ntaper=3"],
                    {"x": [100, 700], "t": [36, 156], "taper": 12}),
    "mode1 taper": (["mode=1", "xmute=100,700", "tmute=0.04,0.16", "ntaper=3"],
                    {"side": "below", "x": [100, 700], "t": [40, 160], "taper": 12}),
    "mode2 line": (["mode=2", "xmute=0,1000", "tmute=0.04,0.04", "linvel=2500"],
                   {"side": "inside", "from": "abs(offset)/2.5-20",
                    "to": "abs(offset)/2.5+16"}),
    "mode3 hyperbola": (["mode=3", "xmute=0,1000", "tmute=0.04,0.04", "linvel=2500",
                         "tm0=0.08"],
                        {"side": "inside",
                         "from": "4*round(sqrt(80**2+(offset/2.5)**2)/4)-20",
                         "to": "4*round(sqrt(80**2+(offset/2.5)**2)/4)+16"}),
    "mode4 band": (["mode=4", "xmute=100,700", "tmute=0.08,0.2", "twindow=0.04,0.04"],
                   {"side": "inside", "x": [100, 700], "t": [78, 198], "twindow": [36, 36]}),
}


@su_only
@pytest.mark.parametrize("case", list(SUMUTE_CASES))
def test_equals_sumute(su, data, tmp_path, case):  # noqa: F811
    src, su_file = data
    args, params = SUMUTE_CASES[case]
    ref = run_direct(su["sumute"], args, su_file)
    cap = Capture()
    Flow([In(file=str(src)), Mute(vectors="TRACE", **params), cap]).run(progress_interval=1e9)
    got = traces(cap)
    assert got.shape == (len(ref), SU_NT)
    np.testing.assert_allclose(got, ref["data"], atol=1e-6)
    assert not np.array_equal(got, wiz.open(src).vector("TRACE"))


def test_registered_next_to_the_sumute_adapter():
    assert get_module("mute") is Mute


def test_editor_support(ones, tmp_path):
    from wiz.lsp import analysis, semantic
    path = str(tmp_path / "t.job")
    job = f"in file={ones.path}\nmute time=wb-10 vectors=TRACE mask=MUTE_W\n"
    assert analysis.diagnostics(job, path, {}) == []
    toks = {(t.line, job.splitlines()[t.line - 1][t.start:t.end]): t
            for t in semantic.tokens(job, path, {})}
    assert toks[(2, "wb")].type == "attribute"
    assert toks[(2, "MUTE_W")].type == "vector" and "declaration" in toks[(2, "MUTE_W")].mods
    labels = [i.label for i in analysis.complete(job + "mute side=", path, 3, 10, {})]
    assert labels == ["above", "below", "inside", "outside"]


def test_editor_marks_muted_vectors_as_modified(ones, tmp_path):
    from wiz.lsp import semantic
    path = str(tmp_path / "t.job")
    job = (f"in file={ones.path}\n"
           "traces copy from=TRACE to=MODEL\n"
           "mute time=wb-10 vectors=TRACE,MODEL mask=W\n"
           "traces compute name=D expr=TRACE-MODEL\n"
           f"out file={tmp_path / 'o.wiz'} vectors=TRACE\n")
    toks = {}
    for t in semantic.tokens(job, path, {}):
        toks.setdefault((t.line, job.splitlines()[t.line - 1][t.start:t.end]), []).append(
            (t.type, set(t.mods)))
    assert toks[(3, "TRACE")] == [("vector", {"modification"})]
    assert toks[(3, "MODEL")] == [("vector", {"modification"})]
    assert toks[(3, "W")] == [("vector", {"declaration"})]
    assert toks[(4, "TRACE")] == [("vector", set())]          # read after the mute
    assert toks[(5, "TRACE")] == [("vector", set())]          # out only reads it
