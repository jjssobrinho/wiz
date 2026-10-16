"""stack: one trace per gather (after SU's sustack), every attribute reduced."""
import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.adapters import find_program
from wiz.job import load_job
from wiz.su import SuLayout

SUSTACK, _ = find_program("sustack", "su")
needs_sustack = pytest.mark.skipif(SUSTACK is None, reason="SU's sustack not found")

NT, DT = 200, 4.0
FOLDS = (5, 4, 6)                  # traces per cdp


def make(path, nhs=None):
    """Three CMPs (cdp 10, 11, 12) with a top mute growing with offset, TRACE and
    MODEL = 3 TRACE; per trace: offset (f32), fldr (i32), sx (f64) varying, and
    per cdp: wb_twt (f32), line (i32) constant."""
    rng = np.random.default_rng(7)
    n = sum(FOLDS)
    cdp = np.repeat([10, 11, 12], FOLDS).astype(np.int32)
    k = np.concatenate([np.arange(f) for f in FOLDS])
    data = rng.standard_normal((n, NT)).astype(np.float32)
    for i in range(n):
        data[i, :10 * k[i]] = 0.0                                  # muted top
    hdr = {"cdp": cdp, "offset": (100.0 + 200 * k).astype(np.float32),
           "fldr": (100 + k + cdp).astype(np.int32), "sx": 1000.0 + 25.0 * k + cdp,
           "wb_twt": (500.0 + cdp).astype(np.float32), "line": np.full(n, 7, np.int32),
           "wiz_id": np.arange(n, dtype=np.int64) + 50}
    if nhs is not None:
        hdr["nhs"] = np.asarray(nhs, np.int32)
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=0.0, sorted_by=["cdp", "offset"]) as w:
        w.define("offset", "f32", units="m")
        w.define("sx", "f64", units="m")
        w.define("wb_twt", "f32", units="ms")
        w.append({"TRACE": data, "MODEL": 3 * data}, hdr)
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
        load_job(p).validate(static=True)


def by_cdp(ds, name):
    col, cdp = ds.header(name), ds.header("cdp")
    return [col[cdp == c] for c in (10, 11, 12)]


def test_samples_and_attributes(tmp_path):
    src = make(tmp_path / "a.wiz")
    log = run(tmp_path, "in file=a.wiz\nstack\nout file=o.wiz\n")
    o = wiz.open(tmp_path / "o.wiz")
    assert o.ntr == 3 and o.sorted_by == ["cdp"]
    d, cdp = src.vector("TRACE").astype(np.float64), src.header("cdp")
    for j, c in enumerate((10, 11, 12)):
        g = d[cdp == c]
        nnz = np.count_nonzero(g, axis=0)
        want = np.where(nnz > 0, g.sum(0) / np.maximum(nnz, 1), 0)
        np.testing.assert_allclose(o.vector("TRACE")[j], want, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(o.vector("MODEL"), 3 * o.vector("TRACE"), rtol=1e-5, atol=1e-6)
    # every attribute kept: constant ones exactly, varying ones reduced
    assert set(o.attributes(hidden=True)) == set(src.attributes(hidden=True)) | {"nhs"}
    np.testing.assert_array_equal(o.header("cdp"), [10, 11, 12])
    np.testing.assert_array_equal(o.header("wb_twt"), [510, 511, 512])
    np.testing.assert_array_equal(o.header("line"), 7)
    np.testing.assert_array_equal(o.header("nhs"), FOLDS)
    np.testing.assert_array_equal(o.header("offset"), 0)               # as sustack
    np.testing.assert_allclose(o.header("sx"), [s.mean() for s in by_cdp(src, "sx")])
    np.testing.assert_array_equal(o.header("fldr"), [f[0] for f in by_cdp(src, "fldr")])
    ids = o.header("wiz_id")
    assert len(set(ids)) == 3 and not set(ids) & set(src.header("wiz_id"))
    assert "stack: 15 traces stacked into 3 (normpow=1)" in log
    assert ("attributes varying within gathers, reduced: fldr (first, 3 gathers), "
            "offset (set to 0, 3 gathers), sx (mean, 3 gathers)") in log


def test_reduce_rules_and_normpow(tmp_path):
    src = make(tmp_path / "a.wiz")
    run(tmp_path, "in file=a.wiz\nstack normpow=0 reduce=offset:max,fldr:median,sx:min\n"
                  "out file=o.wiz\n")
    o = wiz.open(tmp_path / "o.wiz")
    d, cdp = src.vector("TRACE").astype(np.float64), src.header("cdp")
    np.testing.assert_allclose(o.vector("TRACE"), [d[cdp == c].sum(0) for c in (10, 11, 12)],
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(o.header("offset"), [x.max() for x in by_cdp(src, "offset")])
    np.testing.assert_array_equal(o.header("fldr"),
                                  [np.rint(np.median(f)) for f in by_cdp(src, "fldr")])
    assert o.header("fldr").dtype == np.int32
    np.testing.assert_array_equal(o.header("sx"), [x.min() for x in by_cdp(src, "sx")])
    for rule, fn in (("mean", np.mean), ("last", lambda x: x[-1]), ("sum", np.sum)):
        run(tmp_path, f"in file=a.wiz\nstack reduce=wb_twt:{rule},offset:{rule}\n"
                      f"out file={rule}.wiz\n", f"{rule}.job")
        np.testing.assert_allclose(wiz.open(tmp_path / f"{rule}.wiz").header("offset"),
                                   [fn(x) for x in by_cdp(src, "offset")])


def test_fold_adds_up_nhs_of_stacked_traces(tmp_path):
    make(tmp_path / "a.wiz", nhs=[2] * 5 + [0] * 4 + [1, 3, 1, 1, 1, 1])
    run(tmp_path, "in file=a.wiz\nstack\nout file=o.wiz\nout file=o.su\n")
    o = wiz.open(tmp_path / "o.wiz")
    np.testing.assert_array_equal(o.header("nhs"), [10, 4, 8])
    su = SuLayout(tmp_path / "o.su")
    assert su.ntr == 3 and su.nt == NT


@needs_sustack
def test_same_samples_as_sustack(tmp_path):
    make(tmp_path / "a.wiz")
    for p in ("1", "0", "0.5"):
        run(tmp_path, f"in file=a.wiz\nstack normpow={p}\nout file=w{p}.wiz\n", f"w{p}.job")
        run(tmp_path, f"in file=a.wiz\nsustack normpow={p}\nout file=s{p}.wiz\n", f"s{p}.job")
        w, s = wiz.open(tmp_path / f"w{p}.wiz"), wiz.open(tmp_path / f"s{p}.wiz")
        for v in ("TRACE", "MODEL"):
            np.testing.assert_allclose(w.vector(v), s.vector(v), rtol=1e-5, atol=1e-6)
        for n in ("cdp", "nhs", "offset"):
            np.testing.assert_array_equal(w.header(n), s.header(n), err_msg=n)


def test_checks(tmp_path):
    make(tmp_path / "a.wiz")
    fails(tmp_path, "in file=a.wiz\nstack reduce=sx:mode\n",
          r"parameter 'reduce': 'sx:mode' is not name:rule", "a.job")
    fails(tmp_path, "in file=a.wiz\nstack reduce=nhs:max\n",
          r"parameter 'reduce': nhs is set by stack \(the fold\)", "b.job")
    fails(tmp_path, "in file=a.wiz\nstack reduce=cdp:max\n",
          r"parameter 'reduce': cdp is the gather key", "c.job")
    fails(tmp_path, "in file=a.wiz\nstack reduce=nope:max\n", r"unknown attribute\(s\) nope",
          "d.job")
    fails(tmp_path, "in file=a.wiz\nstack reduce=sx:max,sx:min\n",
          r"parameter 'reduce': sx given twice", "e.job")
