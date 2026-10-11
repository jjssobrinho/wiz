"""Vectors in flows: merge, the traces module, drop=, out vector subsets, behavior."""
import warnings

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.cli import main
from wiz.job import load_job
from wiz.modules.attributes import Attributes
from wiz.modules.io import In, Out, _WizSource
from wiz.modules.qc import Qcamp
from wiz.modules.sort import Sort
from wiz.modules.traces import Traces
from wiz.runtime import Flow, JobError

from test_io import Capture, make_wiz     # 6 shots x 20 traces, nt 64, sorted fldr,offset

NTR, NT = 120, 64


@pytest.fixture
def data(tmp_path):
    """data.wiz (TRACE), pred.wiz (TRACE = 0.5 * data, a few zeros), pred.su (TRACE = -data)."""
    ds = make_wiz(tmp_path / "data.wiz", nt=NT)
    tr = np.array(ds.traces)
    model = tr * 0.5
    model[0, :4] = 0.0                                        # zero denominators
    hdr = ds.headers(["fldr", "tracf", "offset"])
    with wiz.DatasetWriter(tmp_path / "pred.wiz", nt=NT, dt=ds.dt, t0=ds.t0,
                           sorted_by=["fldr", "offset"]) as w:
        w.append(model, hdr)
    with wiz.DatasetWriter(tmp_path / "neg.wiz", nt=NT, dt=ds.dt, t0=ds.t0) as w:
        w.append(-tr, hdr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wiz.wiz2su(tmp_path / "neg.wiz", tmp_path / "pred.su")
    return ds, tr, model


def run(*modules, log=None, optimize=True):
    flow = Flow(list(modules), optimize=optimize)
    flow.run(progress_interval=1e9, log_path=log)
    return flow


def all_vectors(gathers):
    return {k: np.concatenate([g.vectors[k] for g in gathers]) for k in gathers[0].vectors}


# ----------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------
def test_merge_job_end_to_end(data, tmp_path, capsys):
    ds, tr, model = data
    job = tmp_path / "sub.job"
    job.write_text("in file=data.wiz merge=vec(pred.wiz, TRACE, MODEL) \\\n"
                   "   merge=vec(pred.su, TRACE, NEG)\n"
                   'traces compute name=DIFF expr="TRACE - MODEL"\n'
                   "out file=out.wiz\n")
    assert main(["run", str(job), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "vectors: TRACE MODEL NEG" in out and "vectors: TRACE MODEL NEG +DIFF" in out
    assert main(["run", str(job)]) == 0
    res = wiz.open(tmp_path / "out.wiz")
    assert list(res.vectors()) == ["TRACE", "MODEL", "NEG", "DIFF"]
    np.testing.assert_array_equal(res.vector("TRACE"), tr)
    np.testing.assert_array_equal(res.vector("MODEL"), model)
    np.testing.assert_array_equal(res.vector("NEG"), -tr)
    np.testing.assert_allclose(res.vector("DIFF"), tr - model, rtol=1e-6)
    assert set(res.attributes()) == set(ds.attributes())           # attributes: primary only
    log = (tmp_path / "sub.log").read_text()
    assert "merging TRACE from" in log and "as MODEL" in log


def test_match_key_mismatch_caught_before_reading(data, tmp_path, monkeypatch):
    ds, tr, model = data
    rev = slice(None, None, -1)
    hdr = {k: v[rev] for k, v in ds.headers(["fldr", "tracf"]).items()}
    with wiz.DatasetWriter(tmp_path / "rev.wiz", nt=NT, dt=ds.dt) as w:
        w.append(model[rev], hdr)
    reads = []
    monkeypatch.setattr(_WizSource, "read", lambda self, *a, **k: reads.append(a))
    job = tmp_path / "x.job"
    line = "in file=data.wiz merge=vec(rev.wiz, TRACE, MODEL)"
    job.write_text(line + "\nout file=o.wiz\n")
    with pytest.raises(JobError) as ei:
        load_job(job).run(progress_interval=1e9)
    msg = str(ei.value)
    assert msg.startswith(f"{job}:1:{line.index('vec(') + 1}: in: parameter 'merge': "
                          f"vec(rev.wiz, TRACE, MODEL): match keys differ at trace 0 "
                          f"(primary fldr=1 tracf=1, rev.wiz fldr=6 tracf=20)")
    assert "resort rev.wiz to the primary's order (sorted_by fldr,offset)" in msg
    assert reads == [] and not (tmp_path / "o.wiz").exists()


def test_match_check_only_covers_selected_traces(data, tmp_path):
    ds, tr, model = data
    hdr = ds.headers(["fldr", "tracf"])
    hdr["tracf"] = hdr["tracf"].copy()
    hdr["tracf"][hdr["fldr"] == 6] += 100                     # shot 6 differs
    with wiz.DatasetWriter(tmp_path / "part.wiz", nt=NT, dt=ds.dt) as w:
        w.append(model, hdr)
    merge = f"vec({tmp_path / 'part.wiz'}, TRACE, MODEL)"
    with pytest.raises(WizError, match="match keys differ at trace 100 "
                                       "\\(primary fldr=6 tracf=1, .* fldr=6 tracf=101\\)"):
        Flow([In(file=ds.path, merge=merge)]).validate()
    Flow([In(file=ds.path, merge=merge, select="range(fldr, 1, 5)")]).validate()
    Flow([In(file=ds.path, merge=merge, match="fldr")]).validate()


@pytest.mark.parametrize("merge, msg", [
    ("vec(short.wiz, TRACE, MODEL)", "short.wiz has 20 traces, the primary has 120"),
    ("vec(pred.wiz, TRACE, TRACE)", "vector TRACE already exists in the stream"),
    ("vec(pred.wiz, NOPE, MODEL)", "pred.wiz has no vector NOPE \\(vectors: TRACE\\)"),
    ("vec(pred.su, RAW, MODEL)", "pred.su has no vector RAW \\(vectors: TRACE\\)"),
    ("vec(nope.wiz, TRACE, MODEL)", "nope.wiz does not exist"),
    ("vec(pred.wiz, TRACE)", "vec\\(\\) takes path, SOURCE_VECTOR, NEW_NAME"),
    ("pred.wiz", "expected vec\\(path, SOURCE_VECTOR, NEW_NAME\\)"),
    ("vec(pred.wiz, TRACE, model)", "'model' is not a vector name"),
])
def test_merge_validation_errors(data, tmp_path, merge, msg):
    ds, tr, _ = data
    with wiz.DatasetWriter(tmp_path / "short.wiz", nt=NT, dt=ds.dt) as w:
        w.append(tr[:20], ds.headers(["fldr", "tracf"], slice(0, 20)))
    with pytest.raises(WizError, match=msg):
        Flow([In(file=ds.path, merge=merge, base_dir=tmp_path)]).validate()


def test_merge_match_key_missing(data, tmp_path):
    ds, tr, _ = data
    with pytest.raises(WizError, match="parameter 'match': unknown attribute\\(s\\) cdp"):
        Flow([In(file=ds.path, merge="vec(pred.wiz, TRACE, M)", match="cdp",
                 base_dir=tmp_path)]).validate()
    with pytest.raises(WizError, match="pred.wiz has no match key\\(s\\) wb_twt"):
        Flow([In(file=ds.path, merge="vec(pred.wiz, TRACE, M)", match="fldr,wb_twt",
                 base_dir=tmp_path)]).validate()


def test_merge_with_select_and_fused_sort(data, tmp_path):
    ds, tr, model = data
    results = []
    for optimize in (True, False):
        cap = Capture()
        flow = run(In(file=ds.path, select="list(fldr, 2, 4, 5); range(tracf, 1, 20, 3)",
                      merge="vec(pred.wiz, TRACE, MODEL)", base_dir=tmp_path),
                   Sort(keys="tracf,-fldr"), cap, optimize=optimize)
        results.append((flow, cap))
    fused, barrier = results
    assert fused[0].steps[0].name == "in+sort" and fused[0].steps[0].behavior() == "fused"
    assert [s.name for s in barrier[0].steps] == ["in", "sort", "capture"]
    a, b = all_vectors(fused[1].gathers), all_vectors(barrier[1].gathers)
    assert a.keys() == b.keys() == {"TRACE", "MODEL"}
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    ids = np.concatenate([g.headers["wiz_id"] for g in fused[1].gathers]) - 1000
    ids //= 7                                                 # make_wiz: wiz_id = 7*i + 1000
    np.testing.assert_array_equal(a["MODEL"], model[ids])     # merged vector follows the sort
    np.testing.assert_array_equal(a["TRACE"], tr[ids])
    assert [g.key for g in fused[1].gathers][:2] == [(1,), (4,)]


# ----------------------------------------------------------------------------
# traces
# ----------------------------------------------------------------------------
def merged(ds, tmp_path, **kw):
    return In(file=ds.path, merge="vec(pred.wiz, TRACE, MODEL)", base_dir=tmp_path, **kw)


@pytest.mark.parametrize("expr, ref", [
    ("TRACE + MODEL", lambda t, m, s: t + m),
    ("TRACE - MODEL", lambda t, m, s: t - m),
    ("TRACE * MODEL", lambda t, m, s: t * m),
    ("(TRACE - MODEL) / 2", lambda t, m, s: (t - m) / 2),
    ("TRACE * scale", lambda t, m, s: t * s[:, None]),
    ("TRACE * scale + offset", None),
])
def test_traces_compute(data, tmp_path, expr, ref):
    ds, tr, model = data
    cap = Capture()
    run(merged(ds, tmp_path), Attributes("add", name="scale", expr="fldr * 0.5"),
        Traces("compute", name="DIFF", expr=expr), cap)
    v = all_vectors(cap.gathers)
    scale = np.asarray(ds.header("fldr")) * 0.5
    if ref is None:
        ref = lambda t, m, s: t * s[:, None] + np.asarray(ds.header("offset"))[:, None]
    np.testing.assert_allclose(v["DIFF"], ref(tr, model, scale), rtol=1e-5, atol=1e-6)
    assert v["DIFF"].dtype == np.float32


def test_traces_divide_by_zero(data, tmp_path):
    ds, tr, model = data
    log = tmp_path / "x.log"
    cap = Capture()
    run(merged(ds, tmp_path), Traces("compute", name="RATIO", expr="TRACE / MODEL"), cap,
        log=log)
    ratio = all_vectors(cap.gathers)["RATIO"]
    assert np.all(ratio[0, :4] == 0)
    np.testing.assert_allclose(ratio[0, 4:], 2.0, rtol=1e-6)
    assert "traces: warning: RATIO: 4 zero-denominator samples set to 0 (120 traces)" \
        in log.read_text()
    run(merged(ds, tmp_path), Traces("compute", name="HALF", expr="TRACE / 2"), log=log)
    assert "traces: HALF: 0 zero-denominator samples set to 0" in log.read_text()
    run(merged(ds, tmp_path), Traces("compute", name="T2", expr="TRACE * 2"), log=log)
    assert "zero-denominator" not in log.read_text()          # no division, no message


def test_traces_copy_rename_delete(data, tmp_path):
    ds, tr, model = data
    cap = Capture()
    flow = run(merged(ds, tmp_path), Traces("copy", **{"from": "TRACE", "to": "INPUT"}),
               Traces("rename", **{"from": "MODEL", "to": "MULT"}),
               Traces("compute", name="TRACE", expr="TRACE - MULT", overwrite=True),
               Traces("delete", names="MULT"), cap)
    assert list(flow.infos[-1].vectors) == ["TRACE", "INPUT"]
    v = all_vectors(cap.gathers)
    np.testing.assert_array_equal(v["INPUT"], tr)
    np.testing.assert_allclose(v["TRACE"], tr - model, rtol=1e-6)
    assert list(flow.infos[2].vectors) == ["TRACE", "MULT", "INPUT"]   # rename keeps position


@pytest.mark.parametrize("module, msg", [
    (Traces("compute", name="TRACE", expr="TRACE*2"), "vector TRACE already exists"),
    (Traces("compute", name="Diff", expr="TRACE*2"), "'Diff' is not a vector name"),
    (Traces("compute", name="D", expr="TRACE*NOPE"), "no vector NOPE in the stream"),
    (Traces("compute", name="D", expr="TRACE*nope"), "unknown attribute\\(s\\) nope"),
    (Traces("copy", **{"from": "TRACE", "to": "MODEL"}), "vector MODEL already exists"),
    (Traces("copy", **{"from": "NOPE", "to": "X"}), "parameter 'from': no vector NOPE"),
    (Traces("rename", **{"from": "TRACE", "to": "MODEL"}), "vector MODEL already exists"),
    (Traces("delete", names="TRACE,MODEL"), "would delete every vector"),
    (Traces("delete", names="NOPE"), "parameter 'names': no vector NOPE"),
])
def test_traces_validation(data, tmp_path, module, msg):
    ds, _, _ = data
    with pytest.raises(WizError, match=msg):
        Flow([merged(ds, tmp_path), module]).validate()


def test_traces_overwrite_by_rename(data, tmp_path):
    ds, tr, model = data
    cap = Capture()
    flow = run(merged(ds, tmp_path),
               Traces("rename", overwrite=True, **{"from": "MODEL", "to": "TRACE"}), cap)
    assert list(flow.infos[-1].vectors) == ["TRACE"]
    np.testing.assert_array_equal(all_vectors(cap.gathers)["TRACE"], model)


# ----------------------------------------------------------------------------
# drop=
# ----------------------------------------------------------------------------
def test_drop_on_any_module(data, tmp_path):
    ds, tr, model = data
    cap = Capture()
    flow = run(merged(ds, tmp_path),
               Qcamp(**{"from": "0", "to": "50", "out": "rms", "vector": "MODEL",
                        "drop": "MODEL"}),
               cap, Out(file=tmp_path / "o.wiz"))
    assert list(flow.infos[1].vectors) == ["TRACE"]
    assert all(set(g.vectors) == {"TRACE"} for g in cap.gathers)
    assert list(wiz.open(tmp_path / "o.wiz").vectors()) == ["TRACE"]
    assert "rms" in wiz.open(tmp_path / "o.wiz").attributes()  # qcamp still measured MODEL


def test_drop_on_source_and_fused_sort(data, tmp_path):
    ds, _, _ = data
    cap = Capture()
    # dropping TRACE on in, and then the last vector on the sort part, is refused
    with pytest.raises(WizError, match="this would remove the last vector"):
        Flow([merged(ds, tmp_path, drop="TRACE"), Sort(keys="tracf", drop="MODEL")]).validate()
    flow = run(merged(ds, tmp_path, drop="TRACE"), Sort(keys="tracf"), cap)
    assert flow.steps[0].name == "in+sort"
    assert all(set(g.vectors) == {"MODEL"} for g in cap.gathers)


def test_use_after_drop_names_the_module(data, tmp_path):
    ds, _, _ = data
    job = tmp_path / "x.job"
    line = 'traces compute name=D expr="MODEL*2"'
    job.write_text("in file=data.wiz merge=vec(pred.wiz, TRACE, MODEL)\n"
                   "qcamp from=0 to=50 out=rms drop=MODEL\n" + line + "\n")
    with pytest.raises(JobError) as ei:
        load_job(job).validate()
    assert str(ei.value).startswith(
        f"{job}:3:{line.index('MODEL') + 1}: traces: parameter 'expr': vector MODEL is not "
        f"in the stream "
        f"(removed by {job}:2 (qcamp)); vectors: TRACE")
    with pytest.raises(WizError, match=r"^step 3 \(qcamp\): parameter 'vector': vector MODEL "
                                       r"is not in the stream \(removed by step 2 \(traces\)\)"):
        Flow([merged(ds, tmp_path), Traces("delete", names="MODEL"),
              Qcamp(**{"from": "0", "to": "1", "out": "r", "vector": "MODEL"})]).validate()


def test_drop_errors(data, tmp_path):
    ds, _, _ = data
    with pytest.raises(WizError, match="parameter 'drop': no vector NOPE in the stream"):
        Flow([merged(ds, tmp_path), Traces("copy", **{"from": "TRACE", "to": "X"},
                                           drop="NOPE")]).validate()
    with pytest.raises(WizError, match="this would remove the last vector"):
        Flow([In(file=ds.path, drop="TRACE")]).validate()
    with pytest.raises(WizError, match="'model' is not a vector name"):
        Traces("delete", names="TRACE", drop="model")


# ----------------------------------------------------------------------------
# out
# ----------------------------------------------------------------------------
def test_out_vector_subset(data, tmp_path):
    ds, tr, model = data
    run(merged(ds, tmp_path), Traces("compute", name="DIFF", expr="TRACE - MODEL"),
        Out(file=tmp_path / "o.wiz", vectors="TRACE,DIFF"))
    o = wiz.open(tmp_path / "o.wiz")
    assert list(o.vectors()) == ["TRACE", "DIFF"]
    np.testing.assert_allclose(o.vector("DIFF"), tr - model, rtol=1e-6)


def test_out_su_one_vector(data, tmp_path):
    ds, tr, model = data
    log = tmp_path / "x.log"
    run(merged(ds, tmp_path), Out(file=tmp_path / "t.su"), log=log)
    assert "SU holds one vector; writing TRACE, leaving out: MODEL" in log.read_text()
    np.testing.assert_array_equal(wiz.su2wiz(tmp_path / "t.su", tmp_path / "t.wiz").traces, tr)
    run(merged(ds, tmp_path), Out(file=tmp_path / "m.su", vector="MODEL"))
    np.testing.assert_array_equal(wiz.su2wiz(tmp_path / "m.su", tmp_path / "m.wiz").traces,
                                  model)
    with pytest.raises(WizError, match=r"format=su exports one vector: vector TRACE is not "
                                       r"in the stream \(removed by step 2 \(traces\)\); "
                                       r"vectors: MODEL; choose one with vector="):
        Flow([merged(ds, tmp_path), Traces("delete", names="TRACE"),
              Out(file=tmp_path / "x.su")]).validate()
    with pytest.raises(WizError, match="writes exactly one vector"):
        Flow([merged(ds, tmp_path), Out(file=tmp_path / "x.su", vectors="TRACE,MODEL")]).validate()
    with pytest.raises(WizError, match="only used with format=su"):
        Flow([merged(ds, tmp_path), Out(file=tmp_path / "x.wiz", vector="MODEL")]).validate()


# ----------------------------------------------------------------------------
# descriptors and behavior
# ----------------------------------------------------------------------------
def test_descriptors_and_behavior(data, tmp_path, capsys):
    import wiz.modules  # noqa: F401
    from wiz.runtime import list_modules
    for cls in list_modules():
        params = cls.describe()["params"]
        assert params[-1]["name"] == "drop" and params[-1]["common"] is True
    d = {p["name"]: p for p in Traces.describe()["params"]}
    assert d["from"]["type"] == "vector" and d["names"]["type"] == "vectors"
    assert Sort(keys="fldr").behavior() == "barrier"
    assert Sort(keys="fldr", scope="gather").behavior() == "1:1"

    job = tmp_path / "s.job"
    job.write_text("in file=data.wiz\nsort keys=tracf\nsort keys=offset scope=gather\n")
    assert main(["run", str(job), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "[2] sort keys=tracf scope=all  — fused" in out
    assert "[3] sort keys=offset scope=gather  — 1:1" in out
    assert main(["run", str(job)]) == 0
    log = (tmp_path / "s.log").read_text()
    assert "1 in+sort  fused" in log and "3 sort     1:1" in log
