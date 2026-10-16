"""timegate (trace length) and shift (samples along the time axis)."""
import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.job import load_job
from wiz.su import SuLayout

NTR, NT, DT = 6, 876, 4.0          # 3500 ms


def make(path, t0=0.0, nt=NT):
    """Two vectors with non-zero data from the first to the last sample, and a
    time attribute wb_twt (f32) and an integer one muts (i32)."""
    rng = np.random.default_rng(3)
    data = rng.standard_normal((NTR, nt)).astype(np.float32)
    hdr = {"fldr": np.ones(NTR, np.int32), "tracf": np.arange(1, NTR + 1, dtype=np.int32),
           "wb_twt": (600 + 41 * np.arange(NTR)).astype(np.float32),     # 641 is off the grid
           "muts": np.full(NTR, 100, np.int32)}
    with wiz.DatasetWriter(path, nt=nt, dt=DT, t0=t0, sorted_by=["fldr"]) as w:
        w.define("wb_twt", "f32", units="ms")
        w.append({"TRACE": data, "MODEL": 2 * data}, hdr)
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


# ----------------------------------------------------------------------------
# the round trip of the two together
# ----------------------------------------------------------------------------
def test_extend_shift_and_back_is_exact(tmp_path):
    src = make(tmp_path / "a.wiz")
    log = run(tmp_path, "in file=a.wiz\ntimegate time=4500\nshift time=500\nout file=mid.wiz\n"
                  "shift time=-500\ntimegate time=3500\nout file=back.wiz\n")
    mid, back = wiz.open(tmp_path / "mid.wiz"), wiz.open(tmp_path / "back.wiz")
    assert (mid.nt, mid.t0) == (1126, 0.0)
    m = mid.vector("TRACE")
    assert not m[:, :125].any() and not m[:, 125 + NT:].any()        # 0..496, 4004..4500 ms
    np.testing.assert_array_equal(m[:, 125:125 + NT], src.vector("TRACE"))
    assert (back.nt, back.t0) == (NT, 0.0)
    for v in ("TRACE", "MODEL"):
        np.testing.assert_array_equal(back.vector(v), src.vector(v))
    for n in src.attributes(hidden=True):
        np.testing.assert_array_equal(back.header(n), src.header(n), err_msg=n)
    assert "timegate: 6 traces extended 3500 -> 4500 ms (876 -> 1126 samples)" in log
    assert "timegate: 6 traces cut 4500 -> 3500 ms (1126 -> 876 samples)" in log
    assert "shift: 6 of 6 traces shifted (500 ms)" in log
    assert "warning" not in log


# ----------------------------------------------------------------------------
# timegate
# ----------------------------------------------------------------------------
def test_timegate_cut_keeps_t0_and_warns_about_data(tmp_path):
    src = make(tmp_path / "a.wiz", t0=100.0)                   # 100 .. 3600 ms
    log = run(tmp_path, "in file=a.wiz\ntimegate time=2100\nout file=o.wiz\n")
    o = wiz.open(tmp_path / "o.wiz")
    assert (o.nt, o.t0) == (501, 100.0)
    np.testing.assert_array_equal(o.vector("TRACE"), src.vector("TRACE")[:, :501])
    assert "6 of 6 traces had non-zero samples after 2100 ms, now cut" in log


def test_timegate_writes_su(tmp_path):
    make(tmp_path / "a.wiz")
    run(tmp_path, "in file=a.wiz\ntimegate time=4000\nout file=o.su\n")
    su = SuLayout(tmp_path / "o.su")
    assert su.nt == 1001 and su.ntr == NTR


def test_timegate_checks(tmp_path):
    make(tmp_path / "a.wiz")
    fails(tmp_path, "in file=a.wiz\ntimegate time=4002\n",
          r"parameter 'time': 4002 ms is not on the sample grid \(t0=0, dt=4 ms\)", "a.job")
    fails(tmp_path, "in file=a.wiz\ntimegate time=-8\n",
          r"parameter 'time': -8 ms is before t0=0 ms", "b.job")


# ----------------------------------------------------------------------------
# shift
# ----------------------------------------------------------------------------
def test_shift_fills_zeros_and_loses_past_the_ends(tmp_path):
    src = make(tmp_path / "a.wiz")
    d = src.vector("TRACE")
    log = run(tmp_path, "in file=a.wiz\nshift time=-40\nout file=up.wiz\n", "u.job")
    up = wiz.open(tmp_path / "up.wiz").vector("TRACE")
    np.testing.assert_array_equal(up[:, :-10], d[:, 10:])
    assert not up[:, -10:].any()
    assert "6 of 6 traces lost non-zero samples past the ends" in log
    run(tmp_path, f"in file=a.wiz\nshift time={DT * NT}\nout file=gone.wiz\n", "g.job")
    assert not wiz.open(tmp_path / "gone.wiz").vector("TRACE").any()   # nothing wraps


def test_shift_per_trace_vectors_and_attributes(tmp_path):
    src = make(tmp_path / "a.wiz")
    run(tmp_path, "in file=a.wiz\nshift time=4*(tracf-1) vectors=TRACE "
                  "attributes=wb_twt,muts\nout file=o.wiz\n")
    o = wiz.open(tmp_path / "o.wiz")
    d, t = src.vector("TRACE"), o.vector("TRACE")
    for i in range(NTR):                                       # trace i moved i samples
        np.testing.assert_array_equal(t[i, i:], d[i, :NT - i])
        assert not t[i, :i].any()
    np.testing.assert_array_equal(o.vector("MODEL"), src.vector("MODEL"))   # not named
    np.testing.assert_allclose(o.header("wb_twt"), src.header("wb_twt") + 4 * np.arange(NTR))
    assert o.header("muts").dtype == np.int32
    np.testing.assert_array_equal(o.header("muts"), 100 + 4 * np.arange(NTR))


def test_shift_whole_samples_only(tmp_path):
    make(tmp_path / "a.wiz")
    fails(tmp_path, "in file=a.wiz\nshift time=2\n",
          r"parameter 'time': shift 2 ms is not a whole number of samples \(dt=4 ms\)",
          "a.job")
    fails(tmp_path, "in file=a.wiz\nshift time=-wb_twt\n",
          r"shift -641 ms \(gather \(1,\), trace 2\) is not a whole number of samples "
          r"\(dt=4 ms\); round it, e.g. time=round\(x/4\)\*4", "b.job")
    run(tmp_path, "in file=a.wiz\nshift time=-round(wb_twt/4)*4 attributes=wb_twt\n"
                  "out file=o.wiz\n")


def test_shift_checks(tmp_path):
    make(tmp_path / "a.wiz")
    fails(tmp_path, "in file=a.wiz\nshift time=TRACE\n",
          r"parameter 'time': uses vector\(s\) TRACE", "a.job")
    fails(tmp_path, "in file=a.wiz\nshift time=nope\n", r"unknown attribute\(s\) nope", "b.job")
    fails(tmp_path, "in file=a.wiz\nshift time=4 attributes=wiz_id\n",
          r"parameter 'attributes': wiz_id is managed by wiz", "c.job")
