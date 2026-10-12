"""Format 0.2: named vectors, naming rules, 0.1 compatibility, wiz upgrade."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.cli import main
from wiz.dataset import is_attribute_name, is_vector_name, upgrade
from wiz.modules.attributes import Attributes
from wiz.modules.io import In, Out
from wiz.modules.qc import Qcamp
from wiz.runtime import Flow

from test_io import Capture
from test_wiz import make_su

FIXTURE = Path(__file__).resolve().parent / "data" / "v01.wiz"
NTR, NT = 6, 10


def make_multi(path, vectors=("RAW", "FILT"), define=True):
    raw = np.arange(NTR * NT, dtype=np.float32).reshape(NTR, NT)
    data = {v: raw * (i + 1) for i, v in enumerate(vectors)}
    with wiz.DatasetWriter(path, nt=NT, dt=4.0, sorted_by=["fldr"]) as w:
        if define:
            for v in vectors:
                w.define_vector(v)
        w.append({v: d[:4] for v, d in data.items()},
                 {"fldr": np.array([1, 1, 2, 2]), "offset": np.arange(4.0)})
        w.append({v: d[4:] for v, d in data.items()},
                 {"fldr": np.array([3, 3]), "offset": np.arange(4.0, 6.0)})
    return wiz.open(path), data


@pytest.fixture
def v01(tmp_path):
    """A writable copy of the committed 0.1 fixture."""
    dst = tmp_path / "v01.wiz"
    shutil.copytree(FIXTURE, dst)
    return dst


# ----------------------------------------------------------------------------
# writing and reading several vectors
# ----------------------------------------------------------------------------
def test_multi_vector_write_and_read(tmp_path):
    ds, data = make_multi(tmp_path / "m.wiz")
    assert ds.format == "0.2"
    assert ds.vectors() == {"RAW": {"type": "f32"}, "FILT": {"type": "f32"}}
    for v in data:
        np.testing.assert_array_equal(ds.vector(v), data[v])
    assert sorted(os.listdir(ds.path / "vectors")) == ["FILT.f32", "RAW.f32"]
    assert not (ds.path / "traces.f32").exists()
    meta = json.loads((ds.path / "meta.json").read_text())
    assert meta["wiz_version"] == "0.2" and list(meta["vectors"]) == ["RAW", "FILT"]

    vecs, hdr = ds.read([4, 1], names=["offset"])
    assert set(vecs) == {"RAW", "FILT"} and list(hdr) == ["offset"]
    np.testing.assert_array_equal(vecs["FILT"], data["FILT"][[4, 1]])
    vecs, _ = ds.read(slice(0, 2), vectors=["RAW"])
    assert list(vecs) == ["RAW"]
    with pytest.raises(WizError, match="no vector 'TRACE' \\(vectors: RAW, FILT\\)"):
        ds.traces
    with pytest.raises(WizError, match="no vector 'NOPE'"):
        ds.read(vectors=["NOPE"])


def test_vectors_from_first_append_without_define(tmp_path):
    ds, data = make_multi(tmp_path / "m.wiz", vectors=("A", "B"), define=False)
    assert list(ds.vectors()) == ["A", "B"]


def test_append_shorthand_is_trace(tmp_path):
    with wiz.DatasetWriter(tmp_path / "t.wiz", nt=NT, dt=1.0) as w:
        w.append(np.ones((3, NT), np.float32), {"fldr": np.arange(3)})
        w.append(np.ones(NT, np.float32), {"fldr": 9})            # one trace
    ds = wiz.open(tmp_path / "t.wiz")
    assert list(ds.vectors()) == ["TRACE"] and ds.traces.shape == (4, NT)
    assert (tmp_path / "t.wiz" / "vectors" / "TRACE.f32").is_file()


def test_writer_vector_errors(tmp_path):
    w = wiz.DatasetWriter(tmp_path / "a.wiz", nt=NT, dt=1.0)
    w.define_vector("RAW")
    with pytest.raises(WizError, match="do not match the defined vectors"):
        w.append({"RAW": np.zeros((1, NT)), "X": np.zeros((1, NT))}, {"fldr": [1]})
    w.append({"RAW": np.zeros((1, NT))}, {"fldr": [1]})
    with pytest.raises(WizError, match="define_vector\\(\\) must be called before"):
        w.define_vector("LATE")
    with pytest.raises(WizError, match="vectors changed after first append"):
        w.append(np.zeros((1, NT)), {"fldr": [1]})                # TRACE shorthand
    w.abort()

    w = wiz.DatasetWriter(tmp_path / "b.wiz", nt=NT, dt=1.0)
    with pytest.raises(WizError, match="different numbers of traces"):
        w.append({"A": np.zeros((2, NT)), "B": np.zeros((3, NT))}, {"fldr": [1, 2]})
    with pytest.raises(WizError, match="vector B: data must have shape"):
        w.append({"A": np.zeros((2, NT)), "B": np.zeros((2, NT + 1))}, {"fldr": [1, 2]})
    with pytest.raises(WizError, match="defined twice"):
        w.define_vector("A")
        w.define_vector("A")
    w.abort()
    assert os.listdir(tmp_path) == []


def test_empty_dataset_vectors(tmp_path):
    with wiz.DatasetWriter(tmp_path / "e.wiz", nt=NT, dt=1.0) as w:
        pass
    assert list(wiz.open(tmp_path / "e.wiz").vectors()) == ["TRACE"]
    with wiz.DatasetWriter(tmp_path / "f.wiz", nt=NT, dt=1.0) as w:
        w.define_vector("RAW")
    ds = wiz.open(tmp_path / "f.wiz")
    assert list(ds.vectors()) == ["RAW"] and ds.vector("RAW").shape == (0, NT)


# ----------------------------------------------------------------------------
# add / delete / rename
# ----------------------------------------------------------------------------
def test_add_vector(tmp_path):
    ds, data = make_multi(tmp_path / "m.wiz")
    rw = wiz.open(ds.path, "r+")
    rw.add_vector("DIFF", rw.vector("FILT"))          # from a memmap
    np.testing.assert_array_equal(wiz.open(ds.path).vector("DIFF"), data["FILT"])
    assert list(wiz.open(ds.path).vectors()) == ["RAW", "FILT", "DIFF"]
    with pytest.raises(WizError, match="vector 'DIFF' already exists"):
        rw.add_vector("DIFF", np.zeros((NTR, NT)))
    rw.add_vector("DIFF", np.full((NTR, NT), 2.5), overwrite=True)
    assert np.all(wiz.open(ds.path).vector("DIFF") == 2.5)
    with pytest.raises(WizError, match="expected shape \\(6, 10\\), got \\(6, 9\\)"):
        rw.add_vector("BAD", np.zeros((NTR, NT - 1)))
    with pytest.raises(WizError, match="read-only"):
        wiz.open(ds.path).add_vector("X", np.zeros((NTR, NT)))
    assert not [f for f in os.listdir(ds.path / "vectors") if f.startswith(".")]


def test_add_vector_in_chunks(tmp_path, monkeypatch):
    import wiz.dataset as dsmod
    monkeypatch.setattr(dsmod, "_ROW_BYTES", 4 * NT * 2)       # 2 rows per chunk
    ds, data = make_multi(tmp_path / "m.wiz")
    rw = wiz.open(ds.path, "r+")
    rw.add_vector("COPY", data["RAW"] + 1)
    np.testing.assert_array_equal(wiz.open(ds.path).vector("COPY"), data["RAW"] + 1)
    st = wiz.open(ds.path).vector_stats("COPY", rows=4)
    ref = (data["RAW"] + 1).astype(np.float64)
    assert st["min"] == ref.min() and st["max"] == ref.max()
    assert st["rms"] == pytest.approx(np.sqrt(np.mean(ref ** 2)))


def test_delete_vector(tmp_path):
    ds, _ = make_multi(tmp_path / "m.wiz")
    rw = wiz.open(ds.path, "r+")
    rw.delete_vector("RAW")
    assert list(wiz.open(ds.path).vectors()) == ["FILT"]
    assert os.listdir(ds.path / "vectors") == ["FILT.f32"]
    with pytest.raises(WizError, match="cannot delete 'FILT', the last vector"):
        rw.delete_vector("FILT")
    with pytest.raises(WizError, match="no vector 'RAW'"):
        rw.delete_vector("RAW")


def test_rename_vector(tmp_path):
    ds, data = make_multi(tmp_path / "m.wiz")
    rw = wiz.open(ds.path, "r+")
    rw.rename_vector("RAW", "TRACE")
    again = wiz.open(ds.path)
    assert list(again.vectors()) == ["TRACE", "FILT"]           # position kept
    np.testing.assert_array_equal(again.traces, data["RAW"])
    assert sorted(os.listdir(ds.path / "vectors")) == ["FILT.f32", "TRACE.f32"]
    for args, msg in [(("TRACE", "FILT"), "already exists"), (("NOPE", "X"), "no vector"),
                      (("TRACE", "trace"), "invalid vector name")]:
        with pytest.raises(WizError, match=msg):
            rw.rename_vector(*args)


# ----------------------------------------------------------------------------
# naming rules
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("name, ok", [("TRACE", True), ("PICK_2", True), ("A", True),
                                      ("trace", False), ("2X", False), ("Trace", False),
                                      ("_X", False), ("X-1", False), ("", False)])
def test_vector_names(tmp_path, name, ok):
    assert is_vector_name(name) is ok
    w = wiz.DatasetWriter(tmp_path / "a.wiz", nt=NT, dt=1.0)
    if ok:
        w.define_vector(name)
    else:
        with pytest.raises(WizError, match="invalid vector name"):
            w.define_vector(name)
    w.abort()


@pytest.mark.parametrize("name, ok", [("wiz_id", True), ("offset", True), ("wb2", True),
                                      ("sX", True), ("X", False), ("AB_1", False),
                                      ("2a", False), ("TRACE", False)])
def test_attribute_names(tmp_path, name, ok):
    assert is_attribute_name(name) is ok
    ds, _ = make_multi(tmp_path / "m.wiz")
    rw = wiz.open(ds.path, "r+")
    if ok:
        if name != "wiz_id":
            rw.add_attribute(name, np.zeros(NTR), overwrite=True)
        return
    match = "invalid attribute name"
    with pytest.raises(WizError, match=match):
        rw.add_attribute(name, np.zeros(NTR))
    with pytest.raises(WizError, match=match):
        rw.rename_attribute("offset", name)
    with wiz.DatasetWriter(tmp_path / "w.wiz", nt=NT, dt=1.0) as w:
        with pytest.raises(WizError, match=match):
            w.define(name, "f32")
    with pytest.raises(WizError, match="not a valid attribute name"):
        Flow([In(file=ds.path, vectors="RAW"), Attributes("add", name=name, value=1)]).validate()
    with pytest.raises(WizError, match="cannot be used as an attribute name"):
        Flow([In(file=ds.path, vectors="RAW"),
              Qcamp(**{"from": "0", "to": "1", "out": name, "vector": "RAW"})]).validate()


def test_attribute_name_rule_in_writer_headers(tmp_path):
    w = wiz.DatasetWriter(tmp_path / "a.wiz", nt=NT, dt=1.0)
    with pytest.raises(WizError, match="invalid attribute name 'FLDR'"):
        w.append(np.zeros((1, NT)), {"FLDR": [1]})
    w.abort()


def test_cli_attr_refuses_upper_case_name(tmp_path, capsys):
    ds, _ = make_multi(tmp_path / "m.wiz")
    assert main(["attr", "add", str(ds.path), "name=WB", "value=1"]) == 1
    assert "'WB' is not a valid attribute name" in capsys.readouterr().err


# ----------------------------------------------------------------------------
# format 0.1 compatibility and wiz upgrade
# ----------------------------------------------------------------------------
def expected_fixture():
    data = (np.arange(8)[:, None] * 100 + np.arange(16)[None, :]).astype(np.float32)
    return data


def test_read_v01_fixture():
    ds = wiz.open(FIXTURE)
    assert ds.format == "0.1"
    assert ds.vectors() == {"TRACE": {"type": "f32"}}
    np.testing.assert_array_equal(ds.traces, expected_fixture())
    np.testing.assert_array_equal(ds.vector("TRACE"), expected_fixture())
    vecs, hdr = ds.read([7, 0], names=["fldr", "cdp"])
    np.testing.assert_array_equal(vecs["TRACE"], expected_fixture()[[7, 0]])
    assert list(hdr["cdp"]) == [23, 10]
    assert (ds.ntr, ds.nt, ds.dt, ds.t0) == (8, 16, 2.0, 4.0)
    assert ds.sorted_by == ["fldr", "-offset"]
    assert ds.attributes()["wb_twt"] == {"type": "f32", "created_by": "attributes add",
                                         "units": "ms"}
    np.testing.assert_array_equal(ds.header("sx"), 1000.5 + 25.0 * np.repeat([1, 2], 4))
    assert [h["op"] for h in ds.meta["history"]] == ["su2wiz", "wiz attr"]
    assert "vectors" not in json.loads((FIXTURE / "meta.json").read_text())  # untouched


def test_v01_is_read_only(v01):
    with pytest.raises(WizError, match="format 0.1 is read-only; run `wiz upgrade"):
        wiz.open(v01, "r+")
    assert main(["attr", "add", str(v01), "name=x", "value=1"]) == 1


def test_v01_through_flow_and_wiz2su(v01, tmp_path):
    cap = Capture()
    Flow([In(file=v01), cap]).run(progress_interval=1e9)
    assert [g.key for g in cap.gathers] == [(1,), (2,)]
    np.testing.assert_array_equal(np.concatenate([g.vectors["TRACE"] for g in cap.gathers]),
                                  expected_fixture())
    with pytest.warns(UserWarning) as rec:   # wb_twt is not SU; sx = 1025.5 has no scalco
        wiz.wiz2su(v01, tmp_path / "x.su")
    msgs = " ".join(str(w.message) for w in rec)
    assert "dropped: ['wb_twt']" in msgs and "rounded to fit integer SU fields: ['sx']" in msgs
    back = wiz.su2wiz(tmp_path / "x.su", tmp_path / "x.wiz")
    np.testing.assert_array_equal(back.traces, expected_fixture())


def test_upgrade(v01, capsys):
    before = {n: np.array(wiz.open(v01).header(n)) for n in wiz.open(v01).attributes(True)}
    assert main(["upgrade", str(v01)]) == 0
    assert "upgraded to format 0.2" in capsys.readouterr().out
    ds = wiz.open(v01, "r+")
    assert ds.format == "0.2" and ds.vectors() == {"TRACE": {"type": "f32"}}
    assert not (v01 / "traces.f32").exists()
    assert sorted(os.listdir(v01 / "vectors")) == ["TRACE.f32"]
    np.testing.assert_array_equal(ds.traces, expected_fixture())
    for n, col in before.items():
        np.testing.assert_array_equal(ds.header(n), col)
    meta = json.loads((v01 / "meta.json").read_text())
    assert meta["wiz_version"] == "0.2"
    assert list(meta)[:7] == ["wiz_version", "ntr", "nt", "dt", "t0", "vectors", "sorted_by"]
    assert meta["history"][-1]["op"] == "wiz upgrade" and meta["history"][-1]["from"] == "0.1"
    assert len(meta["history"]) == 3
    ds.add_attribute("new", np.ones(8))                  # writable now
    assert main(["upgrade", str(v01)]) == 0              # idempotent
    assert "already format 0.2" in capsys.readouterr().out
    assert len(json.loads((v01 / "meta.json").read_text())["history"]) == 3


def test_upgrade_after_interruption(v01):
    # crash after linking vectors/TRACE.f32 but before meta.json: still a 0.1 dataset
    (v01 / "vectors").mkdir()
    (v01 / "vectors" / "TRACE.f32").write_bytes(b"garbage")
    assert wiz.open(v01).format == "0.1"
    assert upgrade(v01) is True
    np.testing.assert_array_equal(wiz.open(v01).traces, expected_fixture())
    # crash after meta.json but before unlinking traces.f32: a 0.2 dataset with a leftover
    (v01 / "traces.f32").write_bytes(b"leftover")
    assert upgrade(v01) is False and not (v01 / "traces.f32").exists()


def test_upgrade_refuses_bad_attribute_names(v01):
    meta = json.loads((v01 / "meta.json").read_text())
    meta["attributes"]["CDP"] = meta["attributes"].pop("cdp")
    (v01 / "headers" / "cdp.i64").rename(v01 / "headers" / "CDP.i64")
    (v01 / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(WizError, match="attribute name\\(s\\) CDP are not valid"):
        upgrade(v01)
    assert wiz.open(v01).format == "0.1" and (v01 / "traces.f32").exists()


def test_unknown_versions_refused(v01):
    meta = json.loads((v01 / "meta.json").read_text())
    for version in ("0.3", "1.0", ""):
        meta["wiz_version"] = version
        (v01 / "meta.json").write_text(json.dumps(meta))
        with pytest.raises(WizError, match="unsupported wiz_version"):
            wiz.open(v01)


# ----------------------------------------------------------------------------
# SU and flows
# ----------------------------------------------------------------------------
def test_su_vector_selection(tmp_path):
    tr = make_su(tmp_path / "a.su")
    ds = wiz.su2wiz(tmp_path / "a.su", tmp_path / "a.wiz", vector="RAW")
    assert list(ds.vectors()) == ["RAW"]
    with pytest.raises(WizError, match="no vector 'TRACE' to export \\(vectors: RAW\\)"):
        wiz.wiz2su(ds.path, tmp_path / "x.su")
    wiz.wiz2su(ds.path, tmp_path / "raw.su", vector="RAW")
    assert (tmp_path / "raw.su").read_bytes() == (tmp_path / "a.su").read_bytes()

    rw = wiz.open(ds.path, "r+")
    rw.add_vector("NEG", -np.asarray(rw.vector("RAW")))
    with pytest.warns(UserWarning, match="only vector NEG was exported; not exported: \\['RAW'\\]"):
        wiz.wiz2su(ds.path, tmp_path / "neg.su", vector="NEG")
    back = wiz.su2wiz(tmp_path / "neg.su", tmp_path / "neg.wiz")
    np.testing.assert_array_equal(back.traces, -tr["data"])
    with pytest.raises(WizError, match="invalid vector name"):
        wiz.su2wiz(tmp_path / "a.su", tmp_path / "b.wiz", vector="raw")


def test_cli_vector_options(tmp_path, capsys):
    make_su(tmp_path / "a.su")
    assert main(["su2wiz", str(tmp_path / "a.su"), str(tmp_path / "a.wiz"), "--vector", "RAW"]) == 0
    assert main(["wiz2su", str(tmp_path / "a.wiz"), str(tmp_path / "b.su"), "--vector", "RAW"]) == 0
    assert (tmp_path / "b.su").read_bytes() == (tmp_path / "a.su").read_bytes()
    assert main(["wiz2su", str(tmp_path / "a.wiz"), str(tmp_path / "c.su")]) == 1
    assert "no vector 'TRACE'" in capsys.readouterr().err


def test_info_lists_vectors(tmp_path, capsys):
    ds, data = make_multi(tmp_path / "m.wiz")
    assert main(["info", str(ds.path)]) == 0
    out = capsys.readouterr().out
    assert "format    0.2" in out and "vectors (2):" in out
    assert out.index("vectors (2):") < out.index("attributes (")
    assert "    RAW   f32" in out and "    FILT  f32" in out and "rms" not in out
    assert main(["info", str(ds.path), "--vector-stats"]) == 0
    out = capsys.readouterr().out
    filt = data["FILT"].astype(np.float64)
    assert (f"FILT  f32  min {filt.min():g}  max {filt.max():g}  "
            f"rms {np.sqrt(np.mean(filt ** 2)):g}") in out
    assert main(["info", str(FIXTURE)]) == 0
    assert "format    0.1  (read-only; run `wiz upgrade` to migrate)" in capsys.readouterr().out


def test_flow_vector_selection(tmp_path):
    from wiz.modules.traces import Traces
    ds, data = make_multi(tmp_path / "m.wiz")
    Flow([In(file=ds.path, vectors="FILT"),
          Traces("rename", **{"from": "FILT", "to": "OUT"}),
          Out(file=tmp_path / "o.wiz")]).run(progress_interval=1e9)
    out = wiz.open(tmp_path / "o.wiz")
    assert list(out.vectors()) == ["OUT"]
    np.testing.assert_array_equal(out.vector("OUT"), data["FILT"])
    flow = Flow([In(file=ds.path)])
    assert list(flow.validate()[0].vectors) == ["RAW", "FILT"]          # default: all
    with pytest.raises(WizError, match=r"parameter 'vectors': .* has no vector\(s\) TRACE "
                                       r"\(vectors: RAW, FILT\)"):
        Flow([In(file=ds.path, vectors="TRACE")]).validate()
    with pytest.raises(WizError, match="'out' is not a vector name"):
        Out(file=tmp_path / "p.wiz", vectors="out")
    make_su(tmp_path / "a.su")
    with pytest.raises(WizError, match="has no vector\\(s\\) RAW \\(vectors: TRACE\\)"):
        Flow([In(file=tmp_path / "a.su", vectors="RAW")]).validate()


def test_summary_counts_vectors_per_step(tmp_path, capsys):
    """The run summary's vectors column: the count through each step, in->out
    where a step changed it."""
    from wiz.modules.traces import Traces
    make_multi(tmp_path / "m.wiz")
    flow = Flow([In(file=str(tmp_path / "m.wiz")),
                 Traces("copy", **{"from": "RAW", "to": "COPY"}),
                 Qcamp(**{"from": "0", "to": "20", "out": "rms", "vector": "RAW"},
                       drop=["FILT"]),
                 Out(file=str(tmp_path / "o.wiz"))])
    stats = flow.run(progress_interval=1e9)
    assert [(s.vectors_in, s.vectors_out) for s in stats] == [(0, 2), (2, 3), (3, 2), (2, 2)]
    lines = capsys.readouterr().err.splitlines()
    head = next(i for i, x in enumerate(lines) if x.startswith("module "))
    col = lines[head].index("vectors") + len("vectors")         # right-aligned column
    cells = [x[:col].split()[-1] for x in lines[head + 2:head + 6]]
    assert cells == ["2", "2->3", "3->2", "2"]
    assert sorted(wiz.open(tmp_path / "o.wiz").vectors()) == ["COPY", "RAW"]
