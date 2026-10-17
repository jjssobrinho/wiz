"""rankreduce: f-x rank reduction per gather (kernel tests in test_fxrank.py)."""
import numpy as np
import pytest

import wiz
from wiz import WizError, fxrank
from wiz.modules.io import In
from wiz.modules.mute import TAPER_SHAPES
from wiz.modules.rankreduce import RankReduce
from wiz.modules.traces import Traces
from wiz.runtime import Flow, get_module

from test_fxrank import DT, NT, events
from test_io import Capture

SIZES = (48, 30, 5)             # the last gather is smaller than 2*rank+1
PARAMS = dict(rank=3, twin=256, tover=64, xwin=24, xover=8)


def make(path, t0=0.0, delrt=None, dead=()):
    """Gathers cdp 1..3 of linear events + noise, a second vector EXTRA."""
    rng = np.random.default_rng(0)
    data = np.concatenate([events(nx=n) + 0.1 * rng.standard_normal((n, NT))
                           for n in SIZES]).astype(np.float32)
    data[list(dead)] = 0
    ntr = len(data)
    hdr = {"cdp": np.repeat(np.arange(1, 4), SIZES).astype(np.int32),
           "offset": np.arange(ntr, dtype=np.float32)}
    if delrt is not None:
        hdr["delrt"] = np.asarray(delrt, np.float32)
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=t0, sorted_by=["cdp"]) as w:
        w.append({"TRACE": data, "EXTRA": data * 2}, hdr)
    return wiz.open(path)


@pytest.fixture
def ds(tmp_path):
    return make(tmp_path / "a.wiz")


def run(ds, log=None, **params):
    cap = Capture()
    flow = Flow([In(file=ds.path), RankReduce(**{**PARAMS, **params}), cap])
    stats = flow.run(progress_interval=1e9, log_path=log)
    return flow, cap, stats


def stacked(cap, name="TRACE"):
    return np.concatenate([g.vectors[name] for g in cap.gathers])


def expected(ds, rank=3, damping=None, **kw):
    """The kernel run by hand on each gather large enough."""
    data, out, i = ds.vector("TRACE"), [], 0
    for n in SIZES:
        g = data[i:i + n]
        out.append(g if n < 2 * rank + 1 else fxrank.fx_rank_reduce(
            g, DT, rank, damping, 0.0, 500 / DT, 64, 16, 24, 8, TAPER_SHAPES["cosine"], **kw))
        i += n
    return np.concatenate(out)


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("method, extra", [("mssa", {}), ("drr", {"damping": 3.0})])
def test_overwrites_vector_by_default(ds, method, extra):
    flow, cap, _ = run(ds, method=method, **extra)
    assert set(flow.infos[1].vectors) == {"TRACE", "EXTRA"}
    np.testing.assert_array_equal(stacked(cap), expected(ds, damping=extra.get("damping")))
    assert not np.array_equal(stacked(cap), ds.vector("TRACE"))


def test_out_and_noise(ds):
    flow, cap, _ = run(ds, out="DEN", noise="NOISE")
    assert set(flow.infos[1].vectors) == {"TRACE", "EXTRA", "DEN", "NOISE"}
    np.testing.assert_array_equal(stacked(cap), ds.vector("TRACE"))
    np.testing.assert_array_equal(stacked(cap, "NOISE"),
                                  stacked(cap, "TRACE") - stacked(cap, "DEN"))
    np.testing.assert_array_equal(stacked(cap, "DEN"), expected(ds))


def test_headers_wiz_id_other_vectors_and_gathers_unchanged(ds):
    _, cap, stats = run(ds, noise="N")
    assert [g.key for g in cap.gathers] == [(1,), (2,), (3,)]
    assert [g.ntr for g in cap.gathers] == list(SIZES)
    for name in ("cdp", "offset", "wiz_id"):
        np.testing.assert_array_equal(np.concatenate([g.headers[name] for g in cap.gathers]),
                                      ds.header(name))
    np.testing.assert_array_equal(stacked(cap, "EXTRA"), ds.vector("EXTRA"))
    st = next(s for s in stats if s.name == "rankreduce")
    assert st.traces_in == st.traces_out == sum(SIZES)


def test_small_gather_unchanged_and_logged(ds, tmp_path):
    _, cap, _ = run(ds, log=tmp_path / "r.log")
    np.testing.assert_array_equal(cap.gathers[2].vectors["TRACE"],
                                  ds.vector("TRACE")[-SIZES[2]:])
    log = (tmp_path / "r.log").read_text()
    assert "1 gathers had fewer than 2*rank+1 = 7 traces and pass unchanged" in log
    assert ("rankreduce: method=mssa rank=3, 0..125 Hz, windows 64 samples (256 ms) "
            "overlap 16, 24 traces overlap 8: 3 gathers, 83 traces, removed") in log


def test_gather_smaller_than_xwin_is_one_window(ds):
    _, cap, _ = run(ds, xwin=40, xover=10)
    g = ds.vector("TRACE")[48:78]
    expect = fxrank.fx_rank_reduce(g, DT, 3, None, 0.0, 125.0, 64, 16, 30, 0)
    np.testing.assert_array_equal(cap.gathers[1].vectors["TRACE"], expect)


def test_dead_traces_and_dead_gather_stay_zero(tmp_path):
    ds = make(tmp_path / "d.wiz", dead=[0, 10, 11, *range(48, 78)])
    _, cap, _ = run(ds, method="drr", damping=2.0, log=tmp_path / "d.log")
    out = stacked(cap)
    assert not out[[0, 10, 11]].any() and out[1].any()
    assert not cap.gathers[1].vectors["TRACE"].any()
    assert np.isfinite(out).all()
    assert "33 dead (all-zero) traces kept zero" in (tmp_path / "d.log").read_text()


def test_fmax_limits_the_band(ds):
    """Exact with one time window (with several, each window's band limit leaks a
    little across the merged trace's spectrum)."""
    _, cap, _ = run(ds, fmin=10, fmax=60, twin=NT * DT, tover=0, out="D", noise="N")
    noise = cap.gathers[0].vectors["N"].astype(np.float64)
    spec = np.abs(np.fft.rfft(noise, axis=1))
    freqs = np.fft.rfftfreq(NT, DT / 1000)
    assert spec[:, (freqs < 10) | (freqs > 60)].max() < 1e-6 * spec[:, (freqs > 20) & (freqs < 50)].max()


# ----------------------------------------------------------------------------
# time axis
# ----------------------------------------------------------------------------
def test_t0_does_not_matter(ds, tmp_path):
    _, a, _ = run(ds)
    _, b, _ = run(make(tmp_path / "t.wiz", t0=100.0))
    np.testing.assert_array_equal(stacked(a), stacked(b))


def test_per_trace_delrt(ds, tmp_path):
    delrt = np.repeat([0.0, 40.0, 80.0], SIZES)
    _, a, _ = run(ds)
    _, b, _ = run(make(tmp_path / "v.wiz", t0=None, delrt=delrt))
    np.testing.assert_array_equal(stacked(a), stacked(b))
    delrt[5] = 4.0
    with pytest.raises(WizError, match=r"delrt varies within gather \(1,\); f-x rank "
                                       r"reduction needs one time axis per gather"):
        run(make(tmp_path / "w.wiz", t0=None, delrt=delrt))


# ----------------------------------------------------------------------------
# workers
# ----------------------------------------------------------------------------
def test_workers_same_output_and_log(tmp_path):
    rng = np.random.default_rng(1)
    data = np.concatenate([events(nx=30) + 0.1 * rng.standard_normal((30, NT))
                           for _ in range(6)]).astype(np.float32)
    with wiz.DatasetWriter(tmp_path / "six.wiz", nt=NT, dt=DT, t0=0.0, sorted_by=["cdp"]) as w:
        w.append(data, {"cdp": np.repeat(np.arange(6), 30).astype(np.int32)})
    ds = wiz.open(tmp_path / "six.wiz")
    results, logs = [], []
    for workers in (1, 3):
        log = tmp_path / f"w{workers}.log"
        _, cap, _ = run(ds, log=log, workers=workers)
        results.append(stacked(cap))
        logs.append([ln.split(" ", 2)[2] for ln in log.read_text().splitlines()
                     if "rankreduce:" in ln])
    np.testing.assert_array_equal(results[0], results[1])
    assert logs[0] == logs[1] and any("gather (5,)" in ln for ln in logs[0])


# ----------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("params, msg", [
    ({"rank": 0}, "parameter 'rank': must be >= 1"),
    ({"damping": 3}, "parameter 'damping': not used by method=mssa (it takes rank=)"),
    ({"method": "drr"}, "method=drr needs damping="),
    ({"method": "drr", "damping": 0}, "parameter 'damping': must be > 0"),
    ({"fmin": -1}, "parameter 'fmin': must be >= 0"),
    ({"fmax": 300}, "parameter 'fmax': 300 Hz is above Nyquist (125 Hz for dt=4 ms)"),
    ({"fmin": 50, "fmax": 50}, "parameter 'fmax': must be larger than fmin (50)"),
    ({"fmin": 125}, "parameter 'fmin': must be smaller than Nyquist (125 Hz for dt=4 ms)"),
    ({"twin": 4}, "parameter 'twin': 4 ms is less than 2 samples (dt=4 ms)"),
    ({"tover": -4}, "parameter 'tover': must be >= 0"),
    ({"tover": 256}, "parameter 'tover': must be smaller than twin (256 ms)"),
    ({"xwin": 5}, "parameter 'xwin': 5 traces is too few for rank=3 (needs at least "
                  "2*rank+1 = 7)"),
    ({"xover": -1}, "parameter 'xover': must be >= 0"),
    ({"xover": 24}, "parameter 'xover': must be smaller than xwin (24)"),
    ({"out": "low"}, "parameter 'out': 'low' is not a vector name"),
    ({"out": "EXTRA"}, "parameter 'out': vector EXTRA already exists"),
    ({"noise": "EXTRA"}, "parameter 'noise': vector EXTRA already exists"),
    ({"noise": "TRACE"}, "parameter 'noise': must differ from vector and out (TRACE)"),
    ({"out": "D", "noise": "D"}, "parameter 'noise': must differ from vector and out "
                                 "(TRACE, D)"),
    ({"workers": 0}, "parameter 'workers': must be >= 1"),
    ({"vector": "NOPE"}, "NOPE"),
    ({"method": "cadzow"}, "'cadzow' is not one of ['mssa', 'drr']"),
])
def test_validation_errors(ds, params, msg, no_samples):
    with pytest.raises(WizError) as e:
        Flow([In(file=ds.path), RankReduce(**{**PARAMS, **params})]).validate(static=True)
    assert msg in str(e.value)


def test_static_validation_reads_no_samples(ds, no_samples):
    flow = Flow([In(file=ds.path), RankReduce(**PARAMS, out="D", noise="N")])
    flow.validate(static=True)
    assert flow.warnings == []


def test_twin_longer_than_traces_warns(ds):
    flow = Flow([In(file=ds.path), RankReduce(**{**PARAMS, "twin": 2000})])
    flow.validate(static=True)
    assert any("twin=2000 is longer than the traces (1024 ms): one time window" in w.msg
               for w in flow.warnings)


def test_no_sample_times(tmp_path):
    with wiz.DatasetWriter(tmp_path / "n.wiz", nt=NT, dt=DT, t0=None, sorted_by=["cdp"]) as w:
        w.append(np.zeros((8, NT), np.float32), {"cdp": np.ones(8, np.int32)})
    with pytest.raises(WizError, match="no fixed t0 and no delrt"):
        Flow([In(file=tmp_path / "n.wiz"), RankReduce(**PARAMS)]).validate(static=True)


def test_needs_gathers(ds, tmp_path):
    with wiz.DatasetWriter(tmp_path / "u.wiz", nt=NT, dt=DT, t0=0.0) as w:
        w.append(np.zeros((8, NT), np.float32), {"cdp": np.ones(8, np.int32)})
    with pytest.raises(WizError, match="requires gathers"):
        Flow([In(file=tmp_path / "u.wiz"), RankReduce(**PARAMS)]).validate(static=True)


# ----------------------------------------------------------------------------
# registry and editors
# ----------------------------------------------------------------------------
def test_registered():
    assert get_module("rankreduce") is RankReduce
    d = RankReduce.describe()
    assert d["trace_behavior"] == "1:1" and d["requires_gathers"] is True


def test_editor_support(ds, tmp_path):
    from wiz.lsp import analysis, semantic
    path = str(tmp_path / "t.job")
    job = (f"in file={ds.path}\n"
           "rankreduce method=drr rank=3 damping=4 noise=NOISE\n"
           "rankreduce rank=2 out=DEN\n")
    assert analysis.diagnostics(job, path, {}) == []
    toks = {}
    for t in semantic.tokens(job, path, {}):
        toks.setdefault((t.line, job.splitlines()[t.line - 1][t.start:t.end]), []).append(
            (t.type, set(t.mods)))
    assert toks[(2, "NOISE")] == [("vector", {"declaration"})]
    assert toks[(3, "DEN")] == [("vector", {"declaration"})]
    labels = [i.label for i in analysis.complete(job + "rankreduce method=", path, 4, 18, {})]
    assert labels == ["mssa", "drr"]


def test_after_a_vector_made_in_the_flow(ds):
    flow = Flow([In(file=ds.path), Traces("compute", name="Y", expr="TRACE*2"),
                 RankReduce(**PARAMS, vector="Y")])
    flow.validate(static=True)
    assert set(flow.infos[-1].vectors) == {"TRACE", "EXTRA", "Y"}
