import csv
import math

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.modules.io import In
from wiz.modules.qc import Qcamp
from wiz.runtime import Flow

from test_io import Capture

NT, DT = 101, 4.0     # 0 .. 400 ms


def make_ramp(path, nshot=2, per_shot=3, t0=0.0, delrt=None, sorted_by=("fldr",)):
    """Trace k holds the samples i + k (i = 0..100), so window sums are easy by hand."""
    n = nshot * per_shot
    k = np.arange(n)
    data = (np.arange(NT)[None, :] + k[:, None]).astype(np.float32)
    hdr = {"fldr": np.repeat(np.arange(1, nshot + 1), per_shot).astype(np.int32),
           "tracf": np.tile(np.arange(1, per_shot + 1), nshot).astype(np.int32),
           "wb": (40 + 8 * k).astype(np.float32)}
    if delrt is not None:
        hdr["delrt"] = np.asarray(delrt, np.float32)
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=t0,
                           sorted_by=list(sorted_by) if sorted_by else None) as w:
        w.define("wb", "f32", units="ms")
        if delrt is not None:
            w.define("delrt", "f32", units="ms")
        w.append(data, hdr)
    return wiz.open(path)


def hand_rms(values):
    values = list(values)
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else math.nan


def run_qc(ds, log=None, **params):
    cap = Capture()
    flow = Flow([In(file=ds.path), Qcamp(**params), cap])
    flow.run(progress_interval=1e9, log_path=log)
    rms = np.concatenate([g.headers[params["out"]] for g in cap.gathers])
    return flow, cap, rms


def test_rms_constant_window_hand_computed(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz")
    flow, cap, rms = run_qc(ds, **{"from": "100", "to": "200", "out": "rms"})
    # trace 0: samples 25..50 hold 25..50 -> sqrt((sum of squares 25..50) / 26)
    assert rms[0] == pytest.approx(math.sqrt(38025 / 26), rel=1e-6)    # 38.2426...
    for k in range(6):
        assert rms[k] == pytest.approx(hand_rms(i + k for i in range(25, 51)), rel=1e-6)
    assert rms.dtype == np.float32
    assert flow.infos[1].attributes["rms"] == {"type": "f32", "created_by": "qcamp"}


def test_gathers_pass_through_unchanged(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz")
    flow, cap, _ = run_qc(ds, **{"from": "0", "to": "400", "out": "rms"})
    np.testing.assert_array_equal(np.concatenate([g.vectors["TRACE"] for g in cap.gathers]), ds.traces)
    assert [g.key for g in cap.gathers] == [(1,), (2,)]
    for name in ("fldr", "tracf", "wb", "wiz_id"):
        np.testing.assert_array_equal(np.concatenate([g.headers[name] for g in cap.gathers]),
                                      ds.header(name))


def test_attribute_driven_windows(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz")
    flow, cap, rms = run_qc(ds, **{"from": "wb", "to": "wb + 20", "out": "rms_wb"})
    for k in range(6):   # wb = 40 + 8k ms -> samples 10+2k .. 15+2k
        assert rms[k] == pytest.approx(hand_rms(i + k for i in range(10 + 2 * k, 16 + 2 * k)),
                                       rel=1e-6)
    assert len(set(rms.tolist())) == 6


def test_window_clipped_to_trace(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz")
    _, _, rms = run_qc(ds, **{"from": "-50", "to": "8", "out": "a"})
    assert rms[0] == pytest.approx(hand_rms([0, 1, 2]), rel=1e-6)
    _, _, rms = run_qc(ds, **{"from": "380", "to": "1e4", "out": "b"})
    assert rms[2] == pytest.approx(hand_rms(i + 2 for i in range(95, 101)), rel=1e-6)


def test_delrt_based_timing(tmp_path):
    delrt = [0, 100, 200, 300, 400, -100]
    ds = make_ramp(tmp_path / "a.wiz", t0=None, delrt=delrt)
    assert ds.t0 is None
    _, _, rms = run_qc(ds, **{"from": "200", "to": "240", "out": "rms"})
    # sample i of trace k sits at delrt_k + 4 i ms
    expected = [hand_rms(i + k for i in range(101) if 200 <= delrt[k] + DT * i <= 240)
                for k in range(6)]
    np.testing.assert_allclose(rms, expected, rtol=1e-6)   # NaN == NaN here
    assert rms[0] == pytest.approx(hand_rms(range(50, 61)), rel=1e-6)       # i = 50..60
    assert rms[2] == pytest.approx(hand_rms(i + 2 for i in range(0, 11)), rel=1e-6)
    assert rms[5] == pytest.approx(hand_rms(i + 5 for i in range(75, 86)), rel=1e-6)
    assert np.isnan(rms[3]) and np.isnan(rms[4])   # these traces start after the window


def test_empty_and_inverted_windows_give_nan(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz")
    log = tmp_path / "x.log"
    # tracf 1: window after the trace; tracf 2: inverted; tracf 3: between two samples
    params = {"from": "where(tracf == 1, 1000, where(tracf == 2, 300, 101))",
              "to": "where(tracf == 1, 2000, where(tracf == 2, 200, 103))", "out": "rms"}
    _, _, rms = run_qc(ds, log=log, **params)
    assert np.all(np.isnan(rms))
    assert "warning: 6 of 6 traces have an empty or inverted window (rms = NaN)" \
        in log.read_text()

    params = {"from": "where(tracf == 2, 300, 0)", "to": "200", "out": "rms"}
    _, _, rms = run_qc(ds, log=log, **params)
    assert list(np.isnan(rms)) == [False, True, False] * 2
    assert "2 of 6 traces" in log.read_text()


def test_no_warning_when_all_windows_valid(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz")
    log = tmp_path / "x.log"
    run_qc(ds, log=log, **{"from": "0", "to": "100", "out": "rms"})
    assert "qcamp: warning" not in log.read_text()
    assert "qcamp: rms computed for 6 traces" in log.read_text()


def test_summary_csv(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz", nshot=3, per_shot=4)
    out = tmp_path / "qc.csv"
    params = {"from": "where(fldr == 2 * (tracf == 1), 1000, 100)", "to": "200",
              "out": "rms", "summary": out}
    flow, cap, rms = run_qc(ds, **params)
    rows = list(csv.reader(out.open()))
    assert rows[0] == ["fldr", "ntr", "mean_rms", "median_rms", "nan_count"]
    assert [r[0] for r in rows[1:]] == ["1", "2", "3"]
    assert [r[1] for r in rows[1:]] == ["4", "4", "4"]
    assert [r[4] for r in rows[1:]] == ["0", "1", "0"]      # fldr 2, tracf 1 is NaN
    for r, g in zip(rows[1:], cap.gathers):
        good = g.headers["rms"][~np.isnan(g.headers["rms"])].astype(np.float64)
        assert float(r[2]) == pytest.approx(good.mean(), rel=1e-6)   # CSV is float64
        assert float(r[3]) == pytest.approx(np.median(good), rel=1e-6)
    # trace k of the ramp: rms of (25..50) + k
    assert float(rows[1][3]) == pytest.approx(
        np.median([hand_rms(i + k for i in range(25, 51)) for k in range(4)]), rel=1e-6)


def test_summary_needs_gathers(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz", sorted_by=None)
    with pytest.raises(WizError, match="requires gathers.*add a sort"):
        Flow([In(file=ds.path), Qcamp(**{"from": "0", "to": "1", "out": "r",
                                         "summary": tmp_path / "s.csv"})]).validate()
    Flow([In(file=ds.path), Qcamp(**{"from": "0", "to": "1", "out": "r"})]).validate()


@pytest.mark.parametrize("params, msg", [
    ({"from": "wbx", "to": "wb+400", "out": "r"},
     r"^step 2 \(qcamp\): parameter 'from': unknown attribute\(s\) wbx"),
    ({"from": "0", "to": "1", "out": "wb"}, "attribute 'wb' already exists"),
    ({"from": "0", "to": "1", "out": "wiz_id"}, "cannot be used as an attribute name"),
    ({"from": "0", "to": "1", "out": "r", "summary": "/nonexistent/dir/s.csv"},
     "does not exist"),
])
def test_validation_errors(tmp_path, params, msg):
    ds = make_ramp(tmp_path / "a.wiz")
    with pytest.raises(WizError, match=msg):
        Flow([In(file=ds.path), Qcamp(**params)]).validate()


def test_no_t0_and_no_delrt(tmp_path):
    ds = make_ramp(tmp_path / "a.wiz", t0=None)
    with pytest.raises(WizError, match="no fixed t0 and no delrt"):
        Flow([In(file=ds.path), Qcamp(**{"from": "0", "to": "1", "out": "r"})]).validate()
