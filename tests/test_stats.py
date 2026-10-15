"""stats / wiz stats: sfattr's statistics over the stream, per gather, per trace."""
import csv
import re
import subprocess

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.adapters import find_program, rsf
from wiz.cli import main
from wiz.modules.io import In, Out
from wiz.modules.stats import Accumulator, Stats, per_trace, stats_dataset
from wiz.runtime import Flow

from test_io import Capture

SFATTR, _ = find_program("sfattr", "madagascar")
needs_sfattr = pytest.mark.skipif(SFATTR is None, reason="Madagascar's sfattr not found")
NT, DT = 50, 4.0


def make(path, data=None, nshot=3, per=4, t0=0.0, delrt=None):
    """nshot gathers (fldr) of `per` traces; samples with zeros, positive and negative."""
    n = nshot * per
    if data is None:
        rng = np.random.default_rng(3)
        data = rng.normal(size=(n, NT)).astype(np.float32)
        data[:, :5] = 0                                    # some zeros
        data[7, 33] = 9.5                                  # the max
        data[2, 11] = -8.25                                # the min
    hdr = {"fldr": np.repeat(np.arange(1, nshot + 1), per).astype(np.int32),
           "offset": np.tile(np.arange(per) * 100.0, nshot).astype(np.float32),
           "wiz_id": np.arange(n, dtype=np.int64) + 1000,
           "wb": np.full(n, 40.0, np.float32)}
    if delrt is not None:
        hdr["delrt"] = np.asarray(delrt, np.float32)
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=t0, sorted_by=["fldr"]) as w:
        w.define("offset", "f32", units="m")
        w.define("wb", "f32", units="ms")
        if delrt is not None:
            w.define("delrt", "f32", units="ms")
        w.append(np.asarray(data, np.float32), hdr)
    return wiz.open(path)


def run(ds, log=None, **params):
    cap = Capture()
    m = Stats(**params)
    Flow([In(file=ds.path), m, cap]).run(progress_interval=1e9, log_path=log)
    return m, cap


def sfattr(data, *args) -> str:
    raw = rsf.encode(np.asarray(data, np.float32), DT, 0.0, 0.0, 1.0, "trace")
    return subprocess.run([SFATTR, *args], input=raw, capture_output=True, check=True
                          ).stdout.decode()


def field(text, label):
    m = re.search(rf"{re.escape(label)} =\s*(\S+)", text)
    return float(m.group(1))


# ----------------------------------------------------------------------------
# the same numbers as sfattr
# ----------------------------------------------------------------------------
@needs_sfattr
@pytest.mark.parametrize("lval", [0, 1, 2, 3])
def test_equals_sfattr(tmp_path, lval):
    ds = make(tmp_path / "a.wiz")
    x = ds.vector("TRACE")
    ref = sfattr(x, f"lval={lval}")
    m, _ = run(ds, lval=lval)
    got = m.acc.values()
    for key, label in [("rms", "rms"), ("mean", "mean"), ("norm", f"{lval}-norm"),
                       ("var", "variance"), ("std", "std dev"), ("max", "max"),
                       ("min", "min")]:
        # sfattr prints 6 significant digits (%13.6g)
        assert got[key] == pytest.approx(field(ref, label), rel=1e-5, abs=1e-12), key
    assert got["nonzero"] == int(field(ref, "nonzero samples"))
    assert got["samples"] == int(field(ref, "total samples"))
    # positions: sfattr prints 1-based sample and trace indices
    mx = re.search(r"max =\s*\S+ at (\d+) (\d+)", ref).groups()
    assert m.acc.max[1]["sample"] == int(mx[0])
    assert m.acc.max[1]["wiz_id"] == ds.header("wiz_id")[int(mx[1]) - 1]
    mn = re.search(r"min =\s*\S+ at (\d+) (\d+)", ref).groups()
    assert m.acc.min[1]["wiz_id"] == ds.header("wiz_id")[int(mn[1]) - 1]


@needs_sfattr
def test_short_equals_sfattr(tmp_path):
    ds = make(tmp_path / "a.wiz")
    ref = sfattr(ds.vector("TRACE"), "want=short").strip()
    lines = []
    stats_dataset(ds.path, want="short", emit=lines.append)
    assert ref in [ln.strip() for ln in lines]


def test_variance_is_stable_where_the_one_pass_formula_is_not():
    rng = np.random.default_rng(0)
    x = (1e4 + rng.normal(scale=1e-3, size=(200, 500))).astype(np.float32)
    acc = Accumulator()
    for a in range(0, 200, 7):                          # chunks of 7 traces
        acc.add(x[a:a + 7], None, lambda i, j: {})
    ref = np.var(x.astype(np.float64), ddof=1)
    assert acc.values()["var"] == pytest.approx(ref, rel=1e-6)
    n = x.size                                          # sfattr's formula, for contrast
    one_pass = abs(float(np.dot(x.ravel().astype(np.float64), x.ravel())) -
                   n * (x.astype(np.float64).mean()) ** 2) / (n - 1)
    assert abs(one_pass - ref) > 100 * abs(acc.values()["var"] - ref)


# ----------------------------------------------------------------------------
# per=all (default), per=gather, per=trace
# ----------------------------------------------------------------------------
def test_per_all_report_in_the_log_and_summary(tmp_path):
    ds = make(tmp_path / "a.wiz")
    m, cap = run(ds, log=tmp_path / "s.log", summary=tmp_path / "s.csv")
    log = (tmp_path / "s.log").read_text()
    assert "stats: TRACE, the stream (12 traces):" in log
    assert re.search(r"max =\s+9\.5 at wiz_id 1007 \(fldr 2, offset 300\), t = 132 ms", log)
    assert re.search(r"min =\s+-8\.25 at wiz_id 1002 \(fldr 1, offset 200\), t = 44 ms", log)
    rows = list(csv.reader((tmp_path / "s.csv").open()))
    assert rows[0][:4] == ["fldr", "ntr", "rms", "mean"] and rows[1][:2] == ["all", "12"]
    assert "max_wiz_id" in rows[0] and rows[1][rows[0].index("max_wiz_id")] == "1007"
    np.testing.assert_array_equal(np.concatenate([g.vectors["TRACE"] for g in cap.gathers]),
                                  ds.vector("TRACE"))           # data passes through


def test_per_gather(tmp_path):
    ds = make(tmp_path / "a.wiz")
    m, _ = run(ds, per="gather", want=["rms", "max", "samples"], summary=tmp_path / "g.csv")
    rows = list(csv.DictReader((tmp_path / "g.csv").open()))
    assert [r["fldr"] for r in rows] == ["1", "2", "3"]
    x = ds.vector("TRACE")
    for r, g in zip(rows, range(3)):
        part = x[g * 4:(g + 1) * 4].astype(np.float64)
        assert float(r["rms"]) == pytest.approx(np.sqrt(np.mean(part ** 2)), rel=1e-6)
        assert float(r["max"]) == pytest.approx(part.max())
        assert r["samples"] == str(part.size)
    assert m.acc.values()["samples"] == x.size          # and the whole stream at the end


def test_per_trace_attributes(tmp_path):
    ds = make(tmp_path / "a.wiz")
    flow = Flow([In(file=ds.path), Stats(per="trace", want=["rms", "max", "nonzero", "var"],
                                         out="s"), Out(file=tmp_path / "o.wiz")])
    flow.run(progress_interval=1e9)
    o = wiz.open(tmp_path / "o.wiz")
    x = ds.vector("TRACE").astype(np.float64)
    np.testing.assert_allclose(o.header("s_rms"), np.sqrt((x ** 2).mean(axis=1)), rtol=1e-6)
    np.testing.assert_allclose(o.header("s_max"), x.max(axis=1), rtol=1e-6)
    np.testing.assert_allclose(o.header("s_var"), x.var(axis=1, ddof=1), rtol=1e-5)
    np.testing.assert_array_equal(o.header("s_nonzero"), (x != 0).sum(axis=1))
    assert o.attributes()["s_nonzero"]["type"] == "i32"
    assert o.attributes()["s_rms"] == {"type": "f32", "created_by": "stats"}
    np.testing.assert_array_equal(o.vector("TRACE"), ds.vector("TRACE"))


def test_window_and_nan(tmp_path):
    rng = np.random.default_rng(1)
    data = rng.normal(size=(12, NT)).astype(np.float32)
    data[0, 12] = np.nan
    data[1, 30] = np.inf
    ds = make(tmp_path / "a.wiz", data=data)
    m, _ = run(ds, **{"from": "wb", "to": "wb+40"})            # samples 10..20 (40..80 ms)
    win = data[:, 10:21].astype(np.float64)
    ok = win[np.isfinite(win)]
    assert m.acc.values()["samples"] == ok.size and m.acc.nan == 1
    assert m.acc.values()["mean"] == pytest.approx(ok.mean())
    t = per_trace(data, None, 2)
    assert np.isfinite(t["rms"][0]) and t["samples"][0] == NT - 1


@pytest.mark.parametrize("params, msg", [
    ({"per": "trace"}, "per=trace needs out="),
    ({"out": "s"}, "parameter 'out': only used with per=trace"),
    ({"per": "trace", "out": "s", "summary": "x.csv"}, "parameter 'summary': not used"),
    ({"per": "trace", "out": "wb", "want": ["max"]}, None),
    ({"per": "trace", "out": "s", "want": ["short"]}, "short is a report line"),
    ({"from": "10"}, "give both from= and to="),
    ({"lval": -1}, "parameter 'lval': must be >= 0"),
    ({"want": ["rsm"]}, "'rsm' is not one of"),
])
def test_validation(tmp_path, params, msg):
    ds = make(tmp_path / "a.wiz")
    if msg is None:                                        # wb_max is a new attribute: fine
        Flow([In(file=ds.path), Stats(**params)]).validate()
        return
    with pytest.raises(WizError, match=re.escape(msg)):
        Flow([In(file=ds.path), Stats(**params)]).validate()


# ----------------------------------------------------------------------------
# wiz stats
# ----------------------------------------------------------------------------
def test_cli(tmp_path, capsys):
    ds = make(tmp_path / "a.wiz")
    assert main(["stats", str(ds.path)]) == 0
    out = capsys.readouterr().out
    assert "stats: TRACE, the stream (12 traces):" in out and "total samples = 600" in out
    assert main(["stats", str(ds.path), "per=gather", "want=rms,samples",
                 "select=list(fldr, 2, 3)"]) == 0
    out = capsys.readouterr().out
    assert "stats: gather (2,): rms=" in out and "gather (1,)" not in out
    assert "all 2 gathers (8 traces)" in out
    assert main(["stats", str(ds.path), "per=trace", "out=s"]) == 1
    assert "per=trace (attributes) is for jobs" in capsys.readouterr().err
    assert main(["stats", str(ds.path), "vector=NOPE"]) == 1
