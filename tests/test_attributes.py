import os

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.cli import main
from wiz.job import load_job
from wiz.modules.attributes import Attributes, load_table
from wiz.modules.io import In, Out
from wiz.runtime import Flow, JobError

from test_io import Capture, make_wiz   # 6 shots x 20 traces; offset 25..500; sorted fldr,offset

TABLE = """\
# water-bottom twt picked at a few offsets
# offset   twt (ms)
  100      610.0
  300      650.0   # a pick
  200,     625.5
"""
XS, YS = np.array([100.0, 200.0, 300.0]), np.array([610.0, 625.5, 650.0])
WB2 = "1000*sqrt(900**2 + offset**2)/1500"


@pytest.fixture
def ds(tmp_path):
    return make_wiz(tmp_path / "a.wiz")


@pytest.fixture
def table(tmp_path):
    p = tmp_path / "wb.txt"
    p.write_text(TABLE)
    return p


def flow_out(ds, module, tmp_path, name="b.wiz"):
    """Run in -> module -> out; return (flow, output dataset)."""
    flow = Flow([In(file=ds.path), module, Out(file=tmp_path / name)])
    flow.run(progress_interval=1e9)
    return flow, wiz.open(tmp_path / name)


def unchanged_traces(before: bytes, ds) -> None:
    assert (ds.path / "vectors" / "TRACE.f32").read_bytes() == before


# ----------------------------------------------------------------------------
# flow mode
# ----------------------------------------------------------------------------
def test_flow_add_expr(ds, tmp_path):
    flow, b = flow_out(ds, Attributes("add", name="wb2", units="ms", expr=WB2), tmp_path)
    off = ds.header("offset").astype(np.float64)
    np.testing.assert_allclose(b.header("wb2"), 1000 * np.sqrt(900**2 + off**2) / 1500,
                               rtol=1e-6)
    assert b.attributes()["wb2"] == {"type": "f32", "units": "ms",
                                     "created_by": "attributes add"}
    assert flow.infos[1].attributes["wb2"]["units"] == "ms"
    assert flow.infos[1].sort_keys == ["fldr", "offset"]


def test_flow_add_value_typed(ds, tmp_path):
    flow, b = flow_out(ds, Attributes("add", name="line", type="i32", value="7"), tmp_path)
    assert b.attributes()["line"]["type"] == "i32"
    assert b.header("line").dtype == np.int32 and np.all(b.header("line") == 7)


def test_flow_add_from_file(ds, table, tmp_path):
    flow, b = flow_out(ds, Attributes("add", name="wb", units="ms", file=table, key="offset"),
                       tmp_path)
    off = ds.header("offset")
    expect = np.interp(off, XS, YS)
    np.testing.assert_allclose(b.header("wb"), expect)
    # constant extrapolation at both ends, linear in between
    assert np.all(b.header("wb")[off <= 100] == 610.0)
    assert np.all(b.header("wb")[off >= 300] == 650.0)
    np.testing.assert_allclose(b.header("wb")[off == 150][0], 617.75)


def test_flow_delete(ds, tmp_path):
    flow, b = flow_out(ds, Attributes("delete", names="wb_twt,tracf"), tmp_path)
    assert set(b.attributes()) == {"fldr", "offset"}
    assert "tracf" not in flow.infos[1].attributes
    np.testing.assert_array_equal(b.header("wiz_id"), ds.header("wiz_id"))


def test_flow_delete_sort_key_shortens_order(ds, tmp_path):
    flow, b = flow_out(ds, Attributes("delete", names="offset"), tmp_path)
    assert flow.infos[1].sort_keys == ["fldr"] and b.sorted_by == ["fldr"]


def test_flow_rename(ds, tmp_path):
    flow, b = flow_out(ds, Attributes("rename", **{"from": "offset", "to": "dist"}), tmp_path)
    assert "offset" not in b.attributes() and b.attributes()["dist"]["units"] == "m"
    np.testing.assert_array_equal(b.header("dist"), ds.header("offset"))
    assert flow.infos[1].sort_keys == ["fldr", "dist"] and b.sorted_by == ["fldr", "dist"]
    assert list(flow.infos[1].attributes)[:4] == ["fldr", "tracf", "dist", "wb_twt"]


def test_flow_overwrite(ds, tmp_path):
    with pytest.raises(WizError, match="attribute 'wb_twt' already exists \\(set overwrite"):
        Flow([In(file=ds.path), Attributes("add", name="wb_twt", value=1)]).validate()
    flow, b = flow_out(ds, Attributes("add", name="offset", expr="offset * 2",
                                      overwrite="true"), tmp_path)
    np.testing.assert_array_equal(b.header("offset"), ds.header("offset") * 2)
    assert b.sorted_by == ["fldr"]     # offset values changed: order beyond fldr is unknown
    flow, c = flow_out(ds, Attributes("rename", overwrite=True,
                                      **{"from": "wb_twt", "to": "tracf"}), tmp_path, "c.wiz")
    np.testing.assert_array_equal(c.header("tracf"), ds.header("wb_twt"))
    assert "wb_twt" not in c.attributes()


def test_flow_in_job_file(ds, table, tmp_path):
    job = tmp_path / "x.job"
    job.write_text("in file=a.wiz\n"
                   'attributes add name=wb2 units=ms expr="1000*sqrt(900**2 + offset**2)/1500"\n'
                   "attributes add name=wb file=wb.txt key=offset\n"
                   "attributes rename from=wb2 to=wb_model\n"
                   "attributes delete names=tracf\n"
                   "out file=b.wiz\n")
    assert main(["run", str(job)]) == 0
    b = wiz.open(tmp_path / "b.wiz")
    assert set(b.attributes()) == {"fldr", "offset", "wb_twt", "wb_model", "wb"}


# ----------------------------------------------------------------------------
# validation errors (before any data moves)
# ----------------------------------------------------------------------------
def test_unknown_attribute_in_expression_reported_before_running(ds, tmp_path):
    job = tmp_path / "x.job"
    line = "attributes add name=wb2 expr=sqrt(offst**2 + 900**2)"
    job.write_text(f"in file=a.wiz\n{line}\nout file=b.wiz\n")
    assert main(["run", str(job)]) == 1
    assert not (tmp_path / "b.wiz").exists() and not (tmp_path / "x.log").exists()
    with pytest.raises(JobError) as ei:
        load_job(job).validate()
    assert str(ei.value).startswith(
        f"{job}:2:{line.index('sqrt') + 1}: attributes: parameter 'expr': unknown "
        f"attribute(s) offst; the input stream has: fldr, offset, tracf, wb_twt, wiz_id")
    with pytest.raises(WizError, match=r"^step 2 \(attributes\): parameter 'expr': "
                                       r"unknown attribute\(s\) offst"):
        Flow([In(file=ds.path), Attributes("add", name="x", expr="offst+1")]).validate()


@pytest.mark.parametrize("action, kw, msg", [
    ("add", {"name": "x"}, "give exactly one of expr=, value=, file= \\(got none\\)"),
    ("add", {"name": "x", "value": 1, "expr": "1"}, "got expr=, value="),
    ("add", {"name": "x", "value": 1, "key": "offset"}, "key= is only used with file="),
    ("add", {"name": "x", "file": "t.txt"}, "file= needs key="),
    ("add", {"name": "x", "file": "t.txt", "key": "cdp"}, "parameter 'key': unknown attribute"),
    ("add", {"name": "x", "file": "nope.txt", "key": "offset"}, "cannot read"),
    ("add", {"name": "1x", "value": 1}, "'1x' is not a valid attribute name"),
    ("add", {"name": "wiz_id", "value": 1}, "'wiz_id' is managed by wiz"),
    ("add", {"name": "fldr", "value": 1}, "'fldr' already exists"),
    ("delete", {"names": "wiz_id"}, "'wiz_id' is managed by wiz"),
    ("delete", {"names": "fldr,cdp"}, "parameter 'names': unknown attribute\\(s\\) cdp"),
    ("rename", {"from": "wiz_id", "to": "x"}, "'wiz_id' is managed by wiz"),
    ("rename", {"from": "offset", "to": "wiz_id"}, "'wiz_id' is managed by wiz"),
    ("rename", {"from": "cdp", "to": "x"}, "parameter 'from': unknown attribute"),
    ("rename", {"from": "offset", "to": "fldr"}, "'fldr' already exists"),
])
def test_validation_errors(ds, tmp_path, action, kw, msg):
    (tmp_path / "t.txt").write_text("1 2\n")
    kw = {k: (tmp_path / v if k == "file" else v) for k, v in kw.items()}
    with pytest.raises(WizError, match=msg):
        Flow([In(file=ds.path), Attributes(action, **kw)]).validate()


def test_parameters_belong_to_actions():
    with pytest.raises(WizError, match="parameter 'units' is not used by 'attributes delete'"):
        Attributes("delete", names="a", units="ms")
    with pytest.raises(WizError, match="missing required parameter 'to'"):
        Attributes("rename", **{"from": "a"})
    with pytest.raises(WizError, match="missing action"):
        Attributes(name="x", value=1)


def test_integer_type_refuses_fractions_at_runtime(ds, tmp_path):
    with pytest.raises(WizError, match=r"step 2 \(attributes\).*non-integer values"):
        flow_out(ds, Attributes("add", name="half", type="i32", expr="offset / 7"), tmp_path)


def test_load_table(tmp_path, table):
    xs, ys = load_table(table)
    np.testing.assert_array_equal(xs, XS)
    np.testing.assert_array_equal(ys, YS)
    bad = tmp_path / "bad.txt"
    for text, msg in [("1 2 3\n", "bad.txt:1: expected two numbers"),
                      ("# only\n\n", "no \\(key value\\) pairs"),
                      ("1 2\nx 3\n", "bad.txt:2: expected two numbers"),
                      ("1 2\n1 3\n", "key 1 appears more than once")]:
        bad.write_text(text)
        with pytest.raises(WizError, match=msg):
            load_table(bad)


# ----------------------------------------------------------------------------
# in place: Dataset.rename_attribute / add_attribute_chunks
# ----------------------------------------------------------------------------
def test_dataset_rename(tmp_path):
    ds = make_wiz(tmp_path / "a.wiz", sorted_by=("fldr", "-offset"))
    rw = wiz.open(ds.path, "r+")
    before = np.array(rw.header("offset"))
    rw.rename_attribute("offset", "dist")
    again = wiz.open(ds.path)
    assert again.sorted_by == ["fldr", "-dist"]
    assert list(again.attributes())[2] == "dist"            # keeps its position
    assert again.attributes()["dist"] == {"type": "f32", "units": "m"}
    np.testing.assert_array_equal(again.header("dist"), before)
    files = sorted(os.listdir(ds.path / "headers"))
    assert "dist.f32" in files and "offset.f32" not in files
    assert not [f for f in os.listdir(ds.path / "headers") if f.startswith(".")]
    for args, msg in [(("dist", "fldr"), "already exists"), (("nope", "x"), "no attribute"),
                      (("wiz_id", "x"), "managed by wiz"), (("dist", "wiz_id"), "managed by wiz"),
                      (("dist", "1x"), "invalid attribute name")]:
        with pytest.raises(WizError, match=msg):
            rw.rename_attribute(*args)
    with pytest.raises(WizError, match="read-only"):
        wiz.open(ds.path).rename_attribute("dist", "x")


def test_dataset_add_attribute_chunks(ds):
    rw = wiz.open(ds.path, "r+")
    rw.add_attribute_chunks("k", (np.arange(a, min(a + 7, ds.ntr)) for a in range(0, ds.ntr, 7)),
                            "i64", units="n")
    np.testing.assert_array_equal(wiz.open(ds.path).header("k"), np.arange(ds.ntr))
    meta_before = (ds.path / "meta.json").read_text()
    with pytest.raises(WizError, match="chunks provided 10 values for 120 traces"):
        rw.add_attribute_chunks("short", [np.zeros(10)], "f32")
    with pytest.raises(WizError, match="chunks provided 121"):
        rw.add_attribute_chunks("long", [np.zeros(100), np.zeros(21)], "f32")
    assert (ds.path / "meta.json").read_text() == meta_before
    assert not [f for f in os.listdir(ds.path / "headers") if f.startswith(".")]
    assert not (ds.path / "headers" / "short.f32").exists()


# ----------------------------------------------------------------------------
# in place: wiz attr
# ----------------------------------------------------------------------------
def test_cli_attr_add_expr(ds, capsys):
    traces = (ds.path / "vectors" / "TRACE.f32").read_bytes()
    assert main(["attr", "add", str(ds.path), "name=wb2", "units=ms", f"expr={WB2}"]) == 0
    assert "attributes add name=wb2 type=f32 units=ms" in capsys.readouterr().out
    after = wiz.open(ds.path)
    off = ds.header("offset").astype(np.float64)
    np.testing.assert_allclose(after.header("wb2"), 1000 * np.sqrt(900**2 + off**2) / 1500,
                               rtol=1e-6)
    assert after.attributes()["wb2"]["units"] == "ms"
    h = after.meta["history"][-1]
    assert h["op"] == "wiz attr" and h["command"].startswith("attributes add name=wb2")
    unchanged_traces(traces, after)


def test_in_place_add_is_chunked(ds, table):
    m = Attributes("add", name="wb", file=table, key="offset")
    m.apply_in_place(wiz.open(ds.path, "r+"), chunk=7)
    np.testing.assert_allclose(wiz.open(ds.path).header("wb"), np.interp(ds.header("offset"), XS, YS))
    m = Attributes("add", name="wb3", expr="wb_twt + fldr")
    m.apply_in_place(wiz.open(ds.path, "r+"), chunk=11)
    np.testing.assert_allclose(wiz.open(ds.path).header("wb3"),
                               ds.header("wb_twt") + ds.header("fldr"), rtol=1e-6)


def test_cli_attr_add_value_and_file(ds, table):
    traces = (ds.path / "vectors" / "TRACE.f32").read_bytes()
    assert main(["attr", "add", str(ds.path), "name=line", "type=i32", "value=3"]) == 0
    assert main(["attr", "add", str(ds.path), "name=wb", "units=ms",
                 f"file={table}", "key=offset"]) == 0
    after = wiz.open(ds.path)
    assert after.header("line").dtype == np.int32 and np.all(after.header("line") == 3)
    np.testing.assert_allclose(after.header("wb"), np.interp(ds.header("offset"), XS, YS))
    assert [h["op"] for h in after.meta["history"][-2:]] == ["wiz attr", "wiz attr"]
    unchanged_traces(traces, after)


def test_cli_attr_overwrite_sort_key(ds):
    off = np.array(ds.header("offset"))
    assert main(["attr", "add", str(ds.path), "name=offset", "expr=offset*2",
                 "overwrite=true"]) == 0
    after = wiz.open(ds.path)
    np.testing.assert_array_equal(after.header("offset"), off * 2)
    assert after.sorted_by == ["fldr"]


def test_cli_attr_delete(ds):
    traces = (ds.path / "vectors" / "TRACE.f32").read_bytes()
    assert main(["attr", "delete", str(ds.path), "names=wb_twt,offset"]) == 0
    after = wiz.open(ds.path)
    assert set(after.attributes()) == {"fldr", "tracf"}
    assert after.sorted_by == ["fldr"]
    assert sorted(os.listdir(ds.path / "headers")) == ["fldr.i32", "tracf.i32", "wiz_id.i64"]
    assert after.meta["history"][-1]["command"] == "attributes delete names=wb_twt,offset"
    unchanged_traces(traces, after)


def test_cli_attr_rename(ds):
    traces = (ds.path / "vectors" / "TRACE.f32").read_bytes()
    off, wb = np.array(ds.header("offset")), np.array(ds.header("wb_twt"))
    assert main(["attr", "rename", str(ds.path), "from=offset", "to=dist"]) == 0
    after = wiz.open(ds.path)
    assert after.sorted_by == ["fldr", "dist"]
    np.testing.assert_array_equal(after.header("dist"), off)
    assert after.meta["history"][-1]["command"] == "attributes rename from=offset to=dist overwrite=false"
    unchanged_traces(traces, after)
    assert main(["attr", "rename", str(ds.path), "from=wb_twt", "to=tracf",
                 "overwrite=true"]) == 0
    np.testing.assert_array_equal(wiz.open(ds.path).header("tracf"), wb)


def test_cli_attr_errors_leave_dataset_unchanged(ds, capsys):
    meta = (ds.path / "meta.json").read_text()
    cases = [
        (["add", "name=x", "expr=offst+1"],
         "wiz attr: error: attributes: parameter 'expr': unknown attribute(s) offst"),
        (["add", "name=x", "expr=__import__('os')"], "attributes: parameter 'expr': "),
        (["add", "name=fldr", "value=1"], "'fldr' already exists"),
        (["delete", "names=wiz_id"], "managed by wiz"),
        (["rename", "from=nope", "to=x"], "unknown attribute(s) nope"),
        (["add", "name=x", "valu=1"], "unknown parameter 'valu' (did you mean 'value'?)"),
        (["add", "name=x", "units"], "expected key=value, got 'units'"),
        (["delete", "names=a", "units=ms"], "not used by 'attributes delete'"),
    ]
    for args, msg in cases:
        assert main(["attr", args[0], str(ds.path), *args[1:]]) == 1
        err = capsys.readouterr().err
        assert msg in err, (args, err)
    assert (ds.path / "meta.json").read_text() == meta
