"""autocorr: each trace's autocorrelation appended after its last sample."""
import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.job import load_job

NTR, NT, DT = 4, 876, 4.0          # 3500 ms


def make(path, t0=0.0):
    """TRACE: trace i has spikes at 1000 ms (amplitude 2) and 1000 + 40 (i+1) ms
    (amplitude -1); MODEL: noise; wb_twt: 900 ms on every trace."""
    tr = np.zeros((NTR, NT), np.float32)
    for i in range(NTR):
        tr[i, 250] = 2.0
        tr[i, 250 + 10 * (i + 1)] = -1.0
    model = np.random.default_rng(5).standard_normal((NTR, NT)).astype(np.float32)
    hdr = {"fldr": np.ones(NTR, np.int32), "tracf": np.arange(1, NTR + 1, dtype=np.int32),
           "wb_twt": np.full(NTR, 900.0, np.float32)}
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=t0, sorted_by=["fldr"]) as w:
        w.define("wb_twt", "f32", units="ms")
        w.append({"TRACE": tr, "MODEL": model}, hdr)
    return wiz.open(path)


def run(tmp_path, body, name="t.job"):
    p = tmp_path / name
    p.write_text(body)
    load_job(p).run(progress_interval=1e9, log_path=tmp_path / f"{name}.log")
    return (tmp_path / f"{name}.log").read_text()


def fails(tmp_path, body, match, name="f.job"):
    p = tmp_path / name
    p.write_text(body)
    with pytest.raises(WizError, match=match):
        load_job(p).run(progress_interval=1e9)


def direct(x, nac):
    """Lags -(nac/2 - 1) .. nac/2 by np.correlate (time domain)."""
    full = np.correlate(x.astype(np.float64), x.astype(np.float64), "full")   # lag 0 at n-1
    half, n = nac // 2, len(x)
    return np.array([full[n - 1 + lag] if abs(lag) < n else 0.0
                     for lag in range(-(half - 1), half + 1)])


def test_appended_after_the_data_lag0_in_the_middle(tmp_path):
    src = make(tmp_path / "a.wiz")
    log = run(tmp_path, "in file=a.wiz\nautocorr length=1000 scale=none\nout file=o.wiz\n")
    o = wiz.open(tmp_path / "o.wiz")
    assert (o.nt, o.t0) == (NT + 250, 0.0)                     # 4500 ms
    np.testing.assert_array_equal(o.header("ac_lag0"), 4000.0)
    t, d = o.vector("TRACE"), src.vector("TRACE")
    np.testing.assert_array_equal(t[:, :NT], d)
    j0 = NT + 124                                              # 3504 + 124*4 = 4000 ms
    for i in range(NTR):
        ac = t[i, NT:]
        assert ac[124] == pytest.approx(5.0, abs=1e-5)         # 2**2 + 1**2
        lag = 10 * (i + 1)                                     # samples between the spikes
        assert t[i, j0 + lag] == pytest.approx(-2.0, abs=1e-5)
        assert t[i, j0 - lag] == pytest.approx(-2.0, abs=1e-5)
        np.testing.assert_allclose(ac, direct(d[i], 250), atol=1e-5)
    np.testing.assert_array_equal(o.vector("MODEL")[:, :NT], src.vector("MODEL"))
    assert not o.vector("MODEL")[:, NT:].any()                 # not named: zeros
    assert "autocorrelation of TRACE appended, 3500 -> 4500 ms, lag 0 at 4000 ms" in log


def test_several_vectors_scale_and_window(tmp_path):
    src = make(tmp_path / "a.wiz", t0=100.0)                   # 100 .. 3600 ms
    run(tmp_path, "in file=a.wiz\nautocorr length=400 vectors=TRACE,MODEL "
                  "from=wb_twt+200 to=3000\nout file=o.wiz\n")
    o = wiz.open(tmp_path / "o.wiz")
    np.testing.assert_array_equal(o.header("ac_lag0"), 3800.0)
    t = 100.0 + DT * np.arange(NT)
    win = (t >= 1100) & (t <= 3000)
    for v in ("TRACE", "MODEL"):
        d = src.vector(v).astype(np.float64)
        for i in range(NTR):
            want = direct(np.where(win, d[i], 0), 100)
            want *= np.abs(d[i]).max() / want[49]              # scale=peak
            np.testing.assert_allclose(o.vector(v)[i, NT:], want, rtol=1e-4, atol=1e-5)
    run(tmp_path, "in file=a.wiz\nautocorr length=400 scale=one\nout file=one.wiz\n", "1.job")
    np.testing.assert_allclose(wiz.open(tmp_path / "one.wiz").vector("TRACE")[:, NT + 49], 1.0,
                               rtol=1e-6)


def test_timegate_takes_it_away(tmp_path):
    src = make(tmp_path / "a.wiz")
    run(tmp_path, "in file=a.wiz\nautocorr length=1000 vectors=TRACE,MODEL\n"
                  "timegate time=3500\nout file=o.wiz\n")
    o = wiz.open(tmp_path / "o.wiz")
    for v in ("TRACE", "MODEL"):
        np.testing.assert_array_equal(o.vector(v), src.vector(v))


def test_empty_window_and_zero_traces(tmp_path):
    make(tmp_path / "a.wiz")
    log = run(tmp_path, "in file=a.wiz\nautocorr length=200 from=5000\nout file=o.wiz\n")
    o = wiz.open(tmp_path / "o.wiz")
    assert not o.vector("TRACE")[:, NT:].any()
    assert np.isfinite(o.vector("TRACE")).all()
    assert "4 of 4 traces have an empty window" in log


def test_checks(tmp_path):
    make(tmp_path / "a.wiz")
    fails(tmp_path, "in file=a.wiz\nautocorr length=1004\n",
          r"parameter 'length': 1004 ms is not a positive multiple of 2\*dt=8 ms", "a.job")
    fails(tmp_path, "in file=a.wiz\nautocorr length=0\n",
          r"parameter 'length': 0 ms is not a positive multiple", "b.job")
    fails(tmp_path, "in file=a.wiz\nautocorr length=200 from=TRACE\n",
          r"parameter 'from': uses vector\(s\) TRACE", "c.job")
    fails(tmp_path, "in file=a.wiz\nautocorr length=200 to=nope\n",
          r"unknown attribute\(s\) nope", "d.job")
    fails(tmp_path, "in file=a.wiz\nautocorr length=200 vectors=NOPE\n", r"NOPE", "e.job")
