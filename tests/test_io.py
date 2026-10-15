import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.cli import main
from wiz.job import build_flow, parse_job
from wiz.modules.io import In, Out
from wiz.runtime import Flow, JobError, Module
from wiz.select import Selector, SelectorError, parse_selectors
from wiz.su import su2wiz, wiz2su

from test_wiz import make_su  # 500 traces: fldr 1..10 x tracf 1..50, ns 251


def make_wiz(path, nshot=6, ntr=20, nt=64, sorted_by=("fldr", "offset"), seed=1):
    rng = np.random.default_rng(seed)
    n = nshot * ntr
    hdr = {
        "fldr": np.repeat(np.arange(1, nshot + 1), ntr).astype(np.int32),
        "tracf": np.tile(np.arange(1, ntr + 1), nshot).astype(np.int32),
        "offset": (np.tile(np.arange(1, ntr + 1), nshot) * 25.0).astype(np.float32),
        "wb_twt": rng.uniform(500, 900, n).astype(np.float32),
        "wiz_id": np.arange(n, dtype=np.int64) * 7 + 1000,   # explicit, non-trivial
    }
    data = rng.standard_normal((n, nt)).astype(np.float32)
    with wiz.DatasetWriter(path, nt=nt, dt=2.0, t0=0.0,
                           sorted_by=list(sorted_by) if sorted_by else None) as w:
        w.define("offset", "f32", units="m")
        w.define("wb_twt", "f32", units="ms")
        w.append(data, hdr)
    return wiz.open(path)


class Capture(Module):
    """Test-only: records every gather (and keeps the flow going after out)."""
    name = "capture"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gathers = []

    def process(self, g):
        self.gathers.append(g)
        yield g


def run(*modules, **kw):
    flow = Flow(list(modules))
    flow.run(progress_interval=1e9, **kw)
    return flow


def same_dataset(a, b):
    assert (a.ntr, a.nt, a.dt, a.t0) == (b.ntr, b.nt, b.dt, b.t0)
    assert a.attributes(hidden=True) == b.attributes(hidden=True)
    for name in a.attributes(hidden=True):
        np.testing.assert_array_equal(a.header(name), b.header(name), err_msg=name)
    np.testing.assert_array_equal(a.traces, b.traces)


# ----------------------------------------------------------------------------
# selectors
# ----------------------------------------------------------------------------
def test_parse_selectors():
    sels = parse_selectors(" list(fldr, 1, 3, -5);range(offset, 0, 1e3, 12.5) ; ")
    assert sels == [Selector("list", "fldr", (1, 3, -5)),
                    Selector("range", "offset", (0, 1000.0, 12.5))]
    assert [str(s) for s in sels] == ["list(fldr, 1, 3, -5)", "range(offset, 0, 1000.0, 12.5)"]


@pytest.mark.parametrize("text, msg, offset", [
    ("", "empty", 0),
    ("fldr", "expected list\\(key, ...\\) or range", 0),
    ("pick(fldr, 1)", "expected list", 0),
    ("list(1, 2)", "first argument must be an attribute name", 0),
    ("list(fldr)", "at least one value", 0),
    ("list(fldr, a)", "values must be numbers", 11),
    ("list(fldr, '1')", "values must be numbers", 11),
    ("list(fldr, True)", "values must be numbers", 11),
    ("range(fldr, 1)", "got 1 value$", 0),
    ("range(fldr, 1, 2, 3, 4)", "got 4 values", 0),
    ("range(fldr, 5, 1)", "min 5 is greater than max 1", 0),
    ("range(fldr, 1, 5, 0)", "step must be positive", 18),
    ("list(fldr, 1); range(x=1)", "keyword arguments", 15),
    ("list(fldr, 1); range(fldr", "invalid selector", 20),   # at the unclosed paren
    ("list(__class__, 1)", "invalid attribute name", 5),
    ("__import__('os')", "expected list", 0),
])
def test_selector_errors(text, msg, offset):
    with pytest.raises(SelectorError, match=msg) as ei:
        parse_selectors(text)
    assert ei.value.offset == offset


def test_selector_masks():
    col = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int32)
    assert list(np.flatnonzero(Selector("list", "k", (3, 7, 99)).mask(col))) == [2, 6]
    assert list(col[Selector("range", "k", (2, 8)).mask(col)]) == [2, 3, 4, 5, 6, 7, 8]
    assert list(col[Selector("range", "k", (2, 9, 3)).mask(col)]) == [2, 5, 8]
    off = (np.arange(10) * 0.1).astype(np.float32)        # inexact in binary
    assert np.count_nonzero(Selector("range", "o", (0, 1, 0.3)).mask(off)) == 4


# ----------------------------------------------------------------------------
# in -> out on wiz
# ----------------------------------------------------------------------------
def test_writer_accepts_explicit_wiz_id(tmp_path):
    ds = make_wiz(tmp_path / "a.wiz")
    np.testing.assert_array_equal(ds.header("wiz_id"), np.arange(ds.ntr) * 7 + 1000)


def test_wiz_identity(tmp_path):
    a = make_wiz(tmp_path / "a.wiz")
    cap = Capture()
    run(In(file=a.path), Out(file=tmp_path / "b.wiz"), cap)
    b = wiz.open(tmp_path / "b.wiz")
    same_dataset(a, b)
    assert b.sorted_by == ["fldr", "offset"]
    h = b.meta["history"][-1]
    assert h["op"] == "wiz run" and h["job"] is None and h["step"] == 2
    assert h["log"] is None                     # Flow.run() without a log file
    assert h["flow"] == [f"in file={a.path} chunk=1000",
                         f"out file={tmp_path / 'b.wiz'} overwrite=true", "capture"]
    # sorted input gives real gathers, passed through out unchanged
    assert [g.key for g in cap.gathers] == [(k,) for k in range(1, 7)]
    assert all(g.ntr == 20 for g in cap.gathers)


def test_unsorted_input_gives_chunks(tmp_path):
    a = make_wiz(tmp_path / "a.wiz", sorted_by=None)
    cap = Capture()
    flow = run(In(file=a.path, chunk=50), cap)
    assert not flow.infos[0].grouped and flow.infos[0].sort_keys is None
    assert [g.ntr for g in cap.gathers] == [50, 50, 20]
    assert all(g.key is None for g in cap.gathers)


def test_requires_gathers_after_unsorted_input(tmp_path):
    class NeedsGathers(Capture):
        requires_gathers = True

    a = make_wiz(tmp_path / "a.wiz", sorted_by=None)
    with pytest.raises(WizError, match="add a sort"):
        Flow([In(file=a.path), NeedsGathers()]).validate()


def test_selection_on_wiz(tmp_path):
    a = make_wiz(tmp_path / "a.wiz")
    cap = Capture()
    run(In(file=a.path, select="list(fldr, 2, 5); range(tracf, 1, 20, 4)"),
        Out(file=tmp_path / "b.wiz"), cap)
    b = wiz.open(tmp_path / "b.wiz")
    assert b.ntr == 10
    assert list(np.unique(b.header("fldr"))) == [2, 5]
    assert list(b.header("tracf")[:5]) == [1, 5, 9, 13, 17]
    # wiz_id and traces follow the selected input traces
    picked = np.flatnonzero(np.isin(a.header("fldr"), [2, 5]) & ((a.header("tracf") - 1) % 4 == 0))
    np.testing.assert_array_equal(b.header("wiz_id"), a.header("wiz_id")[picked])
    np.testing.assert_array_equal(b.traces, a.traces[picked])
    assert [g.key for g in cap.gathers] == [(2,), (5,)]


def test_repeated_select_parameter(tmp_path):
    make_wiz(tmp_path / "a.wiz")
    text = "in file=a.wiz select=list(fldr, 1, 2, 3) select=range(offset, 100, 200)\n"
    flow = build_flow(parse_job(text, "x.job"), "x.job", base_dir=tmp_path)
    cap = Capture()
    flow.add(cap)
    flow.run(progress_interval=1e9)
    assert sum(g.ntr for g in cap.gathers) == 3 * 5     # offsets 100..200 step 25


def test_empty_selection(tmp_path):
    a = make_wiz(tmp_path / "a.wiz")
    log = tmp_path / "x.log"
    flow = run(In(file=a.path, select="list(fldr, 999)"), Out(file=tmp_path / "b.wiz"),
               log_path=log)
    b = wiz.open(tmp_path / "b.wiz")
    assert b.ntr == 0 and b.attributes(hidden=True) == a.attributes(hidden=True)
    text = log.read_text()
    assert "0 of 120 traces selected" in text and "matched no traces" in text
    assert flow.infos[0].grouped


def test_selector_on_unknown_attribute_fails_before_reading(tmp_path):
    make_wiz(tmp_path / "a.wiz")
    line = "in file=a.wiz select=range(cdp, 1, 10)"
    flow = build_flow(parse_job(line, "x.job"), "x.job", base_dir=tmp_path)
    with pytest.raises(JobError, match=r"^x.job:1:22: in: parameter 'select': unknown "
                                       r"attribute\(s\) cdp"):
        flow.validate()


def test_selector_syntax_error_located_in_job(tmp_path):
    line = 'in file=a.wiz select="list(fldr, 1); range(fldr, 9, 2)"'
    with pytest.raises(JobError) as ei:
        build_flow(parse_job(line, "x.job"), "x.job")
    assert ei.value.col == line.index("range") + 1
    assert "min 9 is greater than max 2" in str(ei.value)


def test_missing_input(tmp_path):
    with pytest.raises(WizError, match="does not exist"):
        Flow([In(file=tmp_path / "nope.wiz")]).validate()


# ----------------------------------------------------------------------------
# SU input
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("endian", ["<", ">"])
def test_su_in_wiz_out_wiz2su_byte_identical(tmp_path, endian):
    src = tmp_path / "a.su"
    make_su(src, endian=endian)
    run(In(file=src, chunk=64), Out(file=tmp_path / "b.wiz"))
    wiz2su(tmp_path / "b.wiz", tmp_path / "back.su", endian=endian)
    assert (tmp_path / "back.su").read_bytes() == src.read_bytes()
    # and the dataset is the one su2wiz would have written
    same_dataset(wiz.open(tmp_path / "b.wiz"), su2wiz(src, tmp_path / "c.wiz"))


def test_su_in_su_out_byte_identical(tmp_path):
    src = tmp_path / "a.su"
    make_su(src)
    run(In(file=src), Out(file=tmp_path / "b.su"))
    assert (tmp_path / "b.su").read_bytes() == src.read_bytes()


def test_su_selection_and_wiz_id(tmp_path):
    src = tmp_path / "a.su"
    tr = make_su(src)
    run(In(file=src, select="range(tracf, 1, 50, 10); list(fldr, 3, 4)"),
        Out(file=tmp_path / "b.wiz"))
    b = wiz.open(tmp_path / "b.wiz")
    picked = np.flatnonzero(np.isin(tr["hdr"]["fldr"], [3, 4])
                            & ((tr["hdr"]["tracf"] - 1) % 10 == 0))
    assert b.ntr == 10
    np.testing.assert_array_equal(b.header("wiz_id"), picked)
    np.testing.assert_array_equal(b.traces, tr["data"][picked])
    np.testing.assert_allclose(b.header("sx"), tr["hdr"]["sx"][picked] / 100)


# ----------------------------------------------------------------------------
# out options and failure handling
# ----------------------------------------------------------------------------
def test_out_overwrites_by_default(tmp_path):
    a = make_wiz(tmp_path / "a.wiz")
    run(In(file=a.path), Out(file=tmp_path / "b.wiz"))
    run(In(file=a.path, select="list(fldr, 1)"), Out(file=tmp_path / "b.wiz"))
    assert wiz.open(tmp_path / "b.wiz").ntr == 20
    with pytest.raises(WizError, match="already exists \\(set overwrite=true"):
        Flow([In(file=a.path), Out(file=tmp_path / "b.wiz", overwrite=False)]).validate()
    assert wiz.open(tmp_path / "b.wiz").ntr == 20


def test_out_drop_and_sorted_by(tmp_path):
    a = make_wiz(tmp_path / "a.wiz")
    run(In(file=a.path), Out(file=tmp_path / "b.wiz", drop_attributes="wb_twt,offset"))
    b = wiz.open(tmp_path / "b.wiz")
    assert set(b.attributes()) == {"fldr", "tracf"}
    assert b.sorted_by == ["fldr"]          # offset dropped: only the prefix survives
    with pytest.raises(WizError, match="wiz_id is managed by wiz"):
        Flow([In(file=a.path), Out(file=tmp_path / "c.wiz", drop_attributes="wiz_id")]).validate()
    with pytest.raises(WizError, match="unknown attribute\\(s\\) cdp"):
        Flow([In(file=a.path), Out(file=tmp_path / "c.wiz", drop_attributes="cdp")]).validate()


def test_out_su_format_and_lost_attributes(tmp_path):
    a = make_wiz(tmp_path / "a.wiz")
    log = tmp_path / "x.log"
    run(In(file=a.path), Out(file=tmp_path / "b.dat", format="su"), log_path=log)
    back = su2wiz(tmp_path / "b.dat", tmp_path / "c.wiz")
    np.testing.assert_array_equal(back.traces, a.traces)
    np.testing.assert_array_equal(back.header("fldr"), a.header("fldr"))
    assert "not representable in SU are not written: wb_twt" in log.read_text()


def test_failed_run_leaves_no_output(tmp_path):
    class Boom(Capture):
        def process(self, g):
            if g.key == (3,):
                raise RuntimeError("boom")
            yield g

    a = make_wiz(tmp_path / "a.wiz")
    for target in ("b.wiz", "b.su"):
        with pytest.raises(WizError, match="boom"):
            run(In(file=a.path), Out(file=tmp_path / target), Boom())
        assert not (tmp_path / target).exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.wiz"]   # no temp leftovers


# ----------------------------------------------------------------------------
# end to end
# ----------------------------------------------------------------------------
def test_wiz_run_end_to_end(tmp_path, capsys):
    make_su(tmp_path / "shots.su")
    job = tmp_path / "qc.job"
    job.write_text("# select a few traces and keep them\n"
                   "in  file=shots.su select=range(tracf, 1, 50, 5) \\\n"
                   "    select=list(fldr, 1, 2, 3)\n"
                   "out file=qc.wiz\n")
    assert main(["run", str(job), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert 'select="range(tracf, 1, 50, 5); list(fldr, 1, 2, 3)"' in out
    assert "wiz_id" not in out and not (tmp_path / "qc.wiz").exists()

    assert main(["run", str(job)]) == 0
    ds = wiz.open(tmp_path / "qc.wiz")
    assert ds.ntr == 30
    h = ds.meta["history"][-1]
    assert h["job"] == str(job.resolve())
    assert h["flow"][1] == f"out file={tmp_path / 'qc.wiz'} overwrite=true"
    log = (tmp_path / "qc.log").read_text()
    assert "30 of 500 traces selected" in log and "wrote 30 traces" in log

    # running again replaces the output; with overwrite=false it fails cleanly
    # at validation, pointing at the file= value
    assert main(["run", str(job)]) == 0
    capsys.readouterr()
    job.write_text(job.read_text().replace("out file=qc.wiz", "out file=qc.wiz overwrite=false"))
    assert main(["run", str(job)]) == 1
    err = capsys.readouterr().err
    assert f"{job}:4:10: out: parameter 'file':" in err and "already exists" in err


def test_history_records_the_run_log(tmp_path, monkeypatch):
    a = make_wiz(tmp_path / "a.wiz")
    (tmp_path / "jobs").mkdir()
    job = tmp_path / "jobs" / "copy.job"
    job.write_text(f"in file={a.path}\nout file=../b.wiz\n")
    monkeypatch.chdir(tmp_path)
    assert main(["run", "jobs/copy.job"]) == 0              # a relative job path
    h = wiz.open(tmp_path / "b.wiz").meta["history"][-1]
    assert h["job"] == str(job.resolve())
    assert h["log"] == str((tmp_path / "jobs" / "copy.log").resolve())
    assert (tmp_path / "jobs" / "copy.log").is_file()
    # a flow run from Python with a log file records it too
    from wiz.runtime import Flow
    Flow([In(file=a.path), Out(file=tmp_path / "c.wiz")]).run(log_path="c.log")
    assert wiz.open(tmp_path / "c.wiz").meta["history"][-1]["log"] == \
        str((tmp_path / "c.log").resolve())
