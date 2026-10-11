import os

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.cli import main
from wiz.job import build_flow, parse_job
from wiz.modules.io import In, Out
from wiz.modules.sort import Sort
from wiz.runtime import Flow, JobError
from wiz.sorting import read_ordered, runs, sort_permutation

from test_io import Capture
from test_wiz import make_su

NSHOT, NREC = 8, 24


def make_shots(path, sorted_by=("fldr", "tracf"), seed=3):
    """Shot-ordered data with a CMP number: cdp = 2*fldr + tracf."""
    rng = np.random.default_rng(seed)
    n = NSHOT * NREC
    fldr = np.repeat(np.arange(1, NSHOT + 1), NREC).astype(np.int32)
    tracf = np.tile(np.arange(1, NREC + 1), NSHOT).astype(np.int32)
    hdr = {"fldr": fldr, "tracf": tracf, "cdp": 2 * fldr + tracf,
           "offset": (tracf * 25.0 - 12.5).astype(np.float32),
           "grp": (np.arange(n) % 3).astype(np.int32)}          # heavy ties
    data = rng.standard_normal((n, 32)).astype(np.float32)
    with wiz.DatasetWriter(path, nt=32, dt=4.0,
                           sorted_by=list(sorted_by) if sorted_by else None) as w:
        w.define("offset", "f32", units="m")
        w.append(data, hdr)
    return wiz.open(path)


def run(*modules, optimize=True, **kw):
    flow = Flow(list(modules), optimize=optimize)
    flow.run(progress_interval=1e9, **kw)
    return flow


def same_gathers(a, b):
    assert [g.key for g in a] == [g.key for g in b]
    for ga, gb in zip(a, b):
        assert ga.headers.keys() == gb.headers.keys()
        for k in ga.headers:
            np.testing.assert_array_equal(ga.headers[k], gb.headers[k], err_msg=k)
        np.testing.assert_array_equal(ga.vectors["TRACE"], gb.vectors["TRACE"])


def check_cdp_minus_offset(gathers, ds):
    keys = [g.key[0] for g in gathers]
    assert keys == sorted(set(keys))                                   # one gather per cdp
    for g in gathers:
        assert np.all(g.headers["cdp"] == g.key[0])
        assert np.all(np.diff(g.headers["offset"]) < 0)                # descending offset
    ids = np.concatenate([g.headers["wiz_id"] for g in gathers])
    assert sorted(ids) == list(range(ds.ntr))
    data = np.concatenate([g.vectors["TRACE"] for g in gathers])
    np.testing.assert_array_equal(data, ds.traces[ids])                # samples follow wiz_id


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def test_sort_permutation_descending_and_stable():
    a = np.array([2, 1, 2, 1, 3])
    b = np.array([0.5, 0.1, 0.2, 0.9, 0.0])
    assert list(sort_permutation({"a": a, "b": b}, ["a", "-b"])) == [3, 1, 0, 2, 4]
    assert list(sort_permutation({"a": a}, ["-a"])) == [4, 0, 2, 1, 3]   # ties keep order
    big = np.array([2**62, -2**63, 2**63 - 1, 0, -2**63], dtype=np.int64)
    assert list(sort_permutation({"k": big}, ["-k"])) == [2, 0, 3, 1, 4]
    assert list(sort_permutation({"k": big}, ["k"])) == [1, 4, 3, 0, 2]
    assert len(sort_permutation({"k": np.empty(0)}, ["k"])) == 0


def test_runs_and_read_ordered():
    assert runs([5, 5, 1, 1, 1, 5]) == [slice(0, 2), slice(2, 5), slice(5, 6)]
    assert runs([]) == []
    rows = np.arange(10) * 10.0
    calls = []

    def read(index):
        calls.append(index)
        return rows[index][:, None], {"x": rows[index]}

    data, hdr = read_ordered(read, np.array([7, 2, 9, 3]))
    assert list(hdr["x"]) == [70, 20, 90, 30] and list(data[:, 0]) == [70, 20, 90, 30]
    assert list(calls[0]) == [2, 3, 7, 9]                      # file touched in order
    read_ordered(read, np.array([4, 5, 6]))
    assert calls[-1] == slice(4, 7)                            # contiguous -> slice


# ----------------------------------------------------------------------------
# fused vs barrier
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("select", [None, "range(tracf, 2, 20, 3); list(fldr, 1, 4, 5, 8)"])
def test_fused_and_barrier_identical(tmp_path, select):
    ds = make_shots(tmp_path / "a.wiz")
    keys = "cdp,-offset"
    sel = {"select": select} if select else {}

    fused, c1 = None, Capture()
    fused = run(In(file=ds.path, **sel), Sort(keys=keys), c1, log_path=tmp_path / "f.log")
    assert [s.name for s in fused.steps] == ["in+sort", "capture"]
    assert "sort: fused with in" in (tmp_path / "f.log").read_text()

    c2 = Capture()
    barrier = run(In(file=ds.path, **sel), Capture(), Sort(keys=keys), c2,
                  log_path=tmp_path / "b.log")
    assert [s.name for s in barrier.steps] == ["in", "capture", "sort", "capture"]
    ntr = sum(g.ntr for g in c2.gathers)
    assert f"sort: barrier, spilled {ntr} traces" in (tmp_path / "b.log").read_text()

    c3 = Capture()
    unplanned = run(In(file=ds.path, **sel), Sort(keys=keys), c3, optimize=False)
    assert [s.name for s in unplanned.steps] == ["in", "sort", "capture"]

    same_gathers(c1.gathers, c2.gathers)
    same_gathers(c1.gathers, c3.gathers)
    assert fused.infos[0].sort_keys == ["cdp", "-offset"] and fused.infos[0].grouped
    if select is None:
        check_cdp_minus_offset(c1.gathers, ds)
    else:
        assert ntr == 4 * 7


def test_descending_primary_key(tmp_path):
    ds = make_shots(tmp_path / "a.wiz")
    for optimize in (True, False):
        cap = Capture()
        run(In(file=ds.path), Sort(keys="-cdp,offset"), cap, optimize=optimize)
        keys = [g.key[0] for g in cap.gathers]
        assert keys == sorted(set(keys), reverse=True)
        assert all(np.all(np.diff(g.headers["offset"]) > 0) for g in cap.gathers)


def test_sort_is_stable(tmp_path):
    ds = make_shots(tmp_path / "a.wiz")
    for keys in ("grp", "-grp"):
        for optimize in (True, False):
            cap = Capture()
            run(In(file=ds.path), Sort(keys=keys), cap, optimize=optimize)
            assert len(cap.gathers) == 3
            for g in cap.gathers:   # ties keep input (wiz_id) order
                assert np.all(np.diff(g.headers["wiz_id"]) > 0)


def test_fused_sort_on_su_input(tmp_path):
    tr = make_su(tmp_path / "a.su")
    cap = Capture()
    flow = run(In(file=tmp_path / "a.su", select="list(fldr, 2, 3)"),
               Sort(keys="offset,-tracf"), cap)
    assert flow.steps[0].name == "in+sort"
    ids = np.concatenate([g.headers["wiz_id"] for g in cap.gathers])
    np.testing.assert_array_equal(np.concatenate([g.vectors["TRACE"] for g in cap.gathers]),
                                  tr["data"][ids])
    keys = [g.key[0] for g in cap.gathers]
    assert keys == sorted(set(keys))


@pytest.mark.parametrize("optimize", [True, False])
def test_empty_stream(tmp_path, optimize):
    ds = make_shots(tmp_path / "a.wiz")
    cap = Capture()
    run(In(file=ds.path, select="list(fldr, 99)"), Sort(keys="cdp"), cap, optimize=optimize)
    assert cap.gathers == []


# ----------------------------------------------------------------------------
# scope=gather
# ----------------------------------------------------------------------------
def test_scope_gather_keeps_boundaries(tmp_path):
    ds = make_shots(tmp_path / "a.wiz")
    before, after = Capture(), Capture()
    flow = run(In(file=ds.path), before, Sort(keys="-offset", scope="gather"), after)
    assert [s.name for s in flow.steps] == ["in", "capture", "sort", "capture"]
    assert [g.key for g in after.gathers] == [g.key for g in before.gathers]
    assert [g.ntr for g in after.gathers] == [NREC] * NSHOT
    for g in after.gathers:
        assert np.all(np.diff(g.headers["offset"]) < 0)
    # the gather key stays primary in the declared order
    assert flow.infos[2].sort_keys == ["fldr", "-offset"] and flow.infos[2].grouped

    flow = Flow([In(file=ds.path), Sort(keys="fldr,-offset", scope="gather")])
    assert flow.validate()[-1].sort_keys == ["fldr", "-offset"]


def test_scope_gather_is_not_fused_and_needs_gathers(tmp_path):
    ds = make_shots(tmp_path / "a.wiz", sorted_by=None)
    with pytest.raises(WizError, match=r"step 2 \(sort\): requires gathers.*add a sort"):
        Flow([In(file=ds.path), Sort(keys="offset", scope="gather")]).validate()
    # sorting first makes it valid
    Flow([In(file=ds.path), Sort(keys="fldr"), Sort(keys="offset", scope="gather")]).validate()


# ----------------------------------------------------------------------------
# temporary dataset
# ----------------------------------------------------------------------------
class SeeSpill(Capture):
    """Records what is in the spill directory while gathers flow."""

    def __init__(self, spill, *a, **kw):
        super().__init__(*a, **kw)
        self.spill, self.seen = spill, []

    def process(self, g):
        self.seen.append(sorted(os.listdir(self.spill)))
        yield g


def test_temp_dataset_removed_after_success(tmp_path):
    ds = make_shots(tmp_path / "a.wiz")
    spill = tmp_path / "spill"
    spill.mkdir()
    probe = SeeSpill(spill)
    run(In(file=ds.path), Capture(), Sort(keys="cdp", tmpdir=spill), probe)
    assert probe.seen and all(len(s) == 1 and s[0].startswith("wiz-sort-") for s in probe.seen)
    assert os.listdir(spill) == []


def test_temp_dataset_removed_after_downstream_error(tmp_path):
    class Boom(SeeSpill):
        def process(self, g):
            self.seen.append(sorted(os.listdir(self.spill)))
            if len(self.seen) == 3:
                raise RuntimeError("downstream failure")
            yield g

    ds = make_shots(tmp_path / "a.wiz")
    spill = tmp_path / "spill"
    spill.mkdir()
    boom = Boom(spill)
    with pytest.raises(WizError, match="downstream failure"):
        run(In(file=ds.path), Capture(), Sort(keys="cdp", tmpdir=spill), boom)
    assert len(boom.seen) == 3 and boom.seen[0] != []
    assert os.listdir(spill) == []


def test_temp_dataset_removed_after_upstream_error(tmp_path):
    class Boom(Capture):
        def process(self, g):
            if g.key == (5,):
                raise RuntimeError("upstream failure")
            yield g

    ds = make_shots(tmp_path / "a.wiz")
    spill = tmp_path / "spill"
    spill.mkdir()
    with pytest.raises(WizError, match="upstream failure"):
        run(In(file=ds.path), Boom(), Sort(keys="cdp", tmpdir=spill))
    assert os.listdir(spill) == []


def test_missing_tmpdir_fails_validation(tmp_path):
    ds = make_shots(tmp_path / "a.wiz")
    with pytest.raises(WizError, match="tmpdir.*is not an existing directory"):
        Flow([In(file=ds.path), Capture(), Sort(keys="cdp", tmpdir=tmp_path / "nope")]).validate()


# ----------------------------------------------------------------------------
# job files
# ----------------------------------------------------------------------------
def test_resort_job(tmp_path, capsys):
    src = make_shots(tmp_path / "a.wiz")
    job = tmp_path / "resort.job"
    job.write_text("in   file=a.wiz\nsort keys=cdp,-offset\nout  file=b.wiz\n")

    assert main(["run", str(job), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "fused: in+sort runs as one step" in out
    assert "[2] sort keys=cdp,-offset scope=all" in out

    assert main(["run", str(job)]) == 0
    err = capsys.readouterr().err
    assert "1 in+sort" in err and "3 out" in err
    assert "sort: fused with in" in (tmp_path / "resort.log").read_text()

    b = wiz.open(tmp_path / "b.wiz")
    assert b.sorted_by == ["cdp", "-offset"]
    assert b.meta["history"][-1]["flow"][1] == "sort keys=cdp,-offset scope=all"
    # re-read alone: in groups by the stored order
    cap = Capture()
    flow = run(In(file=b.path), cap)
    assert flow.infos[0].grouped and flow.infos[0].sort_keys == ["cdp", "-offset"]
    check_cdp_minus_offset(cap.gathers, src)


def test_errors_in_fused_parts_point_at_the_part(tmp_path):
    make_shots(tmp_path / "a.wiz")
    text = "in file=a.wiz\nsort keys=cdpx\n"
    flow = build_flow(parse_job(text, "x.job"), "x.job", base_dir=tmp_path)
    with pytest.raises(JobError) as ei:
        flow.validate()
    assert str(ei.value).startswith("x.job:2:11: sort: parameter 'keys': unknown "
                                    "attribute(s) cdpx")
    with pytest.raises(WizError, match=r"^step 2 \(sort\): parameter 'keys'"):
        Flow([In(file=tmp_path / "a.wiz"), Sort(keys="cdpx")]).validate()
    with pytest.raises(WizError, match=r"^step 1 \(in\): parameter 'file'"):
        Flow([In(file=tmp_path / "nope.wiz"), Sort(keys="cdp")]).validate()


def test_out_after_barrier_sort(tmp_path):
    src = make_shots(tmp_path / "a.wiz")
    run(In(file=src.path), Capture(), Sort(keys="cdp,-offset"), Out(file=tmp_path / "b.wiz"))
    b = wiz.open(tmp_path / "b.wiz")
    assert b.sorted_by == ["cdp", "-offset"] and b.ntr == src.ntr
    cap = Capture()
    run(In(file=b.path), cap)
    check_cdp_minus_offset(cap.gathers, src)


def test_behavior_drives_fusion_and_reporting(tmp_path, capsys):
    ds = make_shots(tmp_path / "a.wiz")
    assert Sort(keys="cdp").behavior() == "barrier"
    assert Sort(keys="cdp", scope="gather").behavior() == "1:1"
    assert Sort.behavior_is_param_dependent()

    class Streaming(Sort):          # a sort that claims to stream must not be fused
        def behavior(self):
            return "1:1"

    flow = Flow([In(file=ds.path), Streaming(keys="cdp", scope="gather")])
    flow.validate()
    assert [s.name for s in flow.steps] == ["in", "sort"]
    flow = Flow([In(file=ds.path), Sort(keys="cdp")])
    flow.validate()
    assert flow.steps[0].behavior() == "fused"

    assert main(["modules"]) == 0
    lines = {l.split()[0]: l for l in capsys.readouterr().out.splitlines()}
    assert "barrier (param-dependent)" in lines["sort"]
    assert "param-dependent" not in lines["in"] and "generating" in lines["in"]
