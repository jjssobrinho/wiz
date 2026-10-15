"""External-program adapters (wiz.adapters), run against fake SU/RSF programs.

The fakes (tests/adapters/fakes) are small Python scripts reading SU traces or
an RSF stream on stdin and writing them on stdout; each test installs them as
executables in a temporary bin directory with matching descriptors.
"""
import json
import logging
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.adapters import UNAVAILABLE, PATH_VAR, load_adapters
from wiz.adapters.descriptor import DescriptorError, parse_descriptor
from wiz.adapters.sutrace import decode_ids, encode_ids
from wiz.cli import main
from wiz.job import load_job
from wiz.modules.io import In, Out
from wiz.runtime import Flow, get_module
from wiz.runtime.module import _REGISTRY
from wiz.su import header_dtype

FAKES = Path(__file__).resolve().parent / "adapters" / "fakes"
SCHEMA = Path(__file__).resolve().parents[1] / "docs" / "adapter.schema.json"
NT = 8

SCALE_PARAMS = """
params:
  - {name: factor, type: float, default: 1.0, help: multiplier}
  - {name: tmax, type: float, units: s, default: 2.0, help: last time}
  - {name: wins, type: floats, units: s, help: window times}
  - {name: verbose, type: bool, default: false}
  - {name: key, type: str, kind: su_key, default: cdp}
headers_read: [delrt, "$key"]
"""

# program -> (fake script, descriptor YAML without the program line)
PROGRAMS = {
    "sufake_scale": ("sufake_scale", "package: su\nmode: stream\ntrace_behavior: '1:1'\n"
                     "help: scale samples\n" + SCALE_PARAMS),
    "sufake_scale_g": ("sufake_scale", "package: su\nmode: gather\ntrace_behavior: '1:1'\n"
                       "help: scale samples per gather\n" + SCALE_PARAMS),
    "sufake_slurp": ("sufake_slurp", "package: su\nmode: stream\ntrace_behavior: '1:1'\n"
                     "help: read all, then scale\n"
                     "params: [{name: factor, type: float}]\n"),
    "sufake_slurp_g": ("sufake_slurp", "package: su\nmode: gather\ntrace_behavior: '1:1'\n"
                       "help: read all, then scale\n"
                       "params: [{name: factor, type: float}]\n"),
    "sufake_setkey": ("sufake_setkey", "package: su\nmode: stream\ntrace_behavior: '1:1'\n"
                      "help: set a header\n"
                      "params:\n  - {name: key, type: str, kind: su_key, default: cdp}\n"
                      "  - {name: value, type: int, required: true}\n"
                      "headers_written: [\"$key\"]\n"),
    "sufake_drop": ("sufake_drop", "package: su\nmode: stream\ntrace_behavior: '1:1'\n"
                    "help: loses a trace\nparams: [{name: n, type: int, default: 1}]\n"),
    "sufake_drop_g": ("sufake_drop", "package: su\nmode: gather\ntrace_behavior: '1:1'\n"
                      "help: loses a trace\nparams: [{name: n, type: int, default: 1}]\n"),
    "sufake_swap": ("sufake_swap", "package: su\nmode: stream\ntrace_behavior: '1:1'\n"
                    "help: swaps traces\nparams: [{name: n, type: int, default: 1}]\n"),
    "sufake_swap_g": ("sufake_swap", "package: su\nmode: gather\ntrace_behavior: '1:1'\n"
                      "help: swaps traces\nparams: [{name: n, type: int, default: 1}]\n"),
    "sufake_fail": ("sufake_fail", "package: su\nmode: stream\ntrace_behavior: '1:1'\n"
                    "help: fails\n"),
    "sufake_fail_g": ("sufake_fail", "package: su\nmode: gather\ntrace_behavior: '1:1'\n"
                      "help: fails\n"),
    "sufake_sleep_g": ("sufake_sleep", "package: su\nmode: gather\ntrace_behavior: '1:1'\n"
                       "help: echoes after a pause\n"),
    "sufake_stack": ("sufake_stack", "package: su\nmode: stream\ntrace_behavior: reducing\n"
                     "help: stack by cdp\nheaders_read: [cdp]\n"),
    "sufake_stack_g": ("sufake_stack", "package: su\nmode: gather\ntrace_behavior: reducing\n"
                       "help: stack by cdp\nheaders_read: [cdp]\n"),
    "sffake_scale": ("sffake_scale", "package: madagascar\nmode: gather\n"
                     "trace_behavior: '1:1'\nhelp: scale (RSF)\n"
                     "params: [{name: factor, type: float}]\naxis2: trace\n"),
    "sffake_scale_off": ("sffake_scale", "package: madagascar\nmode: gather\n"
                         "trace_behavior: '1:1'\nhelp: scale (RSF) along offset\n"
                         "params: [{name: factor, type: float}]\n"
                         "axis2: {attribute: offset, tolerance: 0.5}\n"),
    "sufake_missing": (None, "package: su\nmode: stream\ntrace_behavior: '1:1'\n"
                       "help: not installed\n"),
    "sffake_missing": (None, "package: madagascar\nmode: gather\ntrace_behavior: '1:1'\n"
                       "help: not installed\n"),
}


def install(bin_dir: Path, program: str, script: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    if not (bin_dir / "fakesu.py").exists():
        shutil.copy(FAKES / "fakesu.py", bin_dir / "fakesu.py")
    exe = bin_dir / program
    exe.write_text(f"#!{sys.executable}\n" + (FAKES / f"{script}.py").read_text())
    exe.chmod(0o755)


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """Fake programs on PATH, their descriptors on WIZ_ADAPTER_PATH, loaded."""
    bin_dir, desc = tmp_path / "bin", tmp_path / "desc"
    desc.mkdir()
    for program, (script, yaml) in PROGRAMS.items():
        (desc / f"{program}.yaml").write_text(f"program: {program}\n{yaml}")
        if script:
            install(bin_dir, program, script)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv(PATH_VAR, str(desc))
    monkeypatch.delenv("CWPROOT", raising=False)
    monkeypatch.delenv("RSFROOT", raising=False)
    monkeypatch.setenv("FAKE_ARGV", str(tmp_path / "argv.jsonl"))
    monkeypatch.setenv("FAKE_RSF", str(tmp_path / "rsf.jsonl"))
    load_adapters()
    yield tmp_path
    monkeypatch.delenv(PATH_VAR)
    load_adapters()


def make_data(path, ntr=12, per=3, nt=NT, vectors=("TRACE",), extra=True, ids=None,
              offsets=None):
    """ntr traces, gathers of `per` traces by cdp, sorted by cdp."""
    data = (np.arange(ntr * nt, dtype=np.float32).reshape(ntr, nt) + 1)
    hdr = {"cdp": np.repeat(np.arange(ntr // per + 1), per)[:ntr].astype(np.int32) + 100,
           "offset": (np.arange(ntr) % per * 25.0 if offsets is None else offsets),
           "tracf": np.arange(ntr, dtype=np.int32),
           "scalco": np.full(ntr, -100, dtype=np.int32),
           "sx": np.arange(ntr) * 1.25}
    if extra:
        hdr["wb"] = np.linspace(0, 1, ntr).astype(np.float32)
    if ids is not None:
        hdr["wiz_id"] = np.asarray(ids, dtype=np.int64)
    with wiz.DatasetWriter(path, nt=nt, dt=4.0, t0=0.0, sorted_by=["cdp"]) as w:
        for v in vectors:
            w.define_vector(v)
        w.define("wb", "f32") if extra else None
        w.append({v: data * (i + 1) for i, v in enumerate(vectors)}, hdr)
    return wiz.open(path), data


def run_flow(src, out, *mods, **kw):
    flow = Flow([In(file=str(src)), *mods, Out(file=str(out))])
    stats = flow.run(progress_interval=1e9, **kw)
    return wiz.open(out), stats, flow


def adapter(name, **values):
    return get_module(name)(**values)


def argv_log(tmp) -> list[list[str]]:
    p = tmp / "argv.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# ----------------------------------------------------------------------------
# registration, descriptors, units
# ----------------------------------------------------------------------------
def test_registered_like_native_modules(fakes):
    cls = get_module("sufake_scale")
    d = cls.describe()
    assert d["source"] == "su" and d["trace_behavior"] == "1:1"
    assert d["requires_gathers"] is False
    assert get_module("sufake_scale_g").describe()["requires_gathers"] is True
    assert get_module("sffake_scale").describe()["source"] == "madagascar"
    names = [p["name"] for p in d["params"]]
    assert names == ["factor", "tmax", "wins", "verbose", "key", "vector", "out", "drop"]
    json.dumps(d)


def test_descriptors_match_module_schema(fakes):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((SCHEMA.parent / "descriptor.schema.json").read_text())
    from wiz.cli import module_descriptors
    from wiz.runtime import list_modules
    jsonschema.validate(module_descriptors(list_modules()), schema)


def test_seconds_exposed_in_ms(fakes):
    p = {x["name"]: x for x in get_module("sufake_scale").describe()["params"]}
    assert p["tmax"]["units"] == "ms" and p["tmax"]["default"] == 2000.0
    assert p["tmax"]["help"] == "last time (ms)"
    assert p["wins"]["units"] == "ms" and p["factor"]["units"] is None
    assert "cdp" in p["key"]["choices"] and "wb" not in p["key"]["choices"]


def test_command_line_converts_units_and_passes_given_values_only(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    make_data(src)
    run_flow(src, tmp_path / "o.wiz", adapter("sufake_scale", tmax=1500, wins=[100, 250.5],
                                              verbose=True))
    assert argv_log(fakes) == [["tmax=1.5", "wins=0.1,0.2505", "verbose=1"]]
    m = adapter("sffake_scale")
    m.given = {"factor"}
    m.values["factor"] = 2.0
    assert m.command()[1:] == ["factor=2"]


def test_su_key_param_checked(fakes):
    with pytest.raises(WizError, match="not one of"):
        adapter("sufake_setkey", key="nokey", value=1)


def test_missing_executable_listed_with_reason(fakes, capsys):
    assert "sufake_missing" not in _REGISTRY
    u = UNAVAILABLE["sufake_missing"]
    assert u.package == "su" and "not found on PATH or in $CWPROOT/bin" in u.reason
    assert "RSFROOT" in UNAVAILABLE["sffake_missing"].reason
    with pytest.raises(WizError, match="adapter for an SU program that is not installed"):
        get_module("sufake_missing")
    main(["modules", "--all"])
    out = capsys.readouterr().out
    assert "unavailable adapters:" in out
    line = next(x for x in out.splitlines() if x.startswith("sufake_missing"))
    assert "su" in line and "not found" in line
    assert "sufake_scale" in out.split("unavailable adapters:")[0]
    main(["modules"])
    assert "sufake_missing" not in capsys.readouterr().out


def test_found_in_cwproot_and_rsfroot(fakes, tmp_path, monkeypatch):
    install(tmp_path / "cwp" / "bin", "sufake_missing", "sufake_scale")
    install(tmp_path / "rsf" / "bin", "sffake_missing", "sffake_scale")
    monkeypatch.setenv("CWPROOT", str(tmp_path / "cwp"))
    monkeypatch.setenv("RSFROOT", str(tmp_path / "rsf"))
    load_adapters()
    assert get_module("sufake_missing").executable == str(tmp_path / "cwp/bin/sufake_missing")
    assert get_module("sffake_missing").executable == str(tmp_path / "rsf/bin/sffake_missing")
    assert "sufake_missing" not in UNAVAILABLE


@pytest.mark.parametrize("change, msg", [
    ({"mode": "fast"}, "mode must be one of"),
    ({"bogus": 1}, "unknown key"),
    ({"params": [{"name": "out", "type": "int"}]}, "reserved"),
    ({"params": [{"name": "t", "type": "int", "units": "s"}]}, "units s needs type float"),
    ({"params": [{"name": "k", "type": "int", "kind": "su_key"}]}, "su_key needs type str"),
    ({"headers_written": ["$nope"]}, "unknown parameter"),
    ({"headers_written": ["wb"]}, "not an SU header field"),
    ({"headers_written": ["unass0"]}, "managed by wiz"),
    ({"package": "madagascar", "mode": "stream"}, "gather mode only"),
    ({"package": "madagascar", "mode": "gather", "trace_behavior": "reducing"},
     "keep the shape"),
    ({"axis2": "trace"}, "Madagascar programs only"),
    ({"package": "madagascar", "mode": "gather", "axis2": {"attribute": "offset",
                                                             "tolerance": -1}}, "tolerance"),
])
def test_descriptor_errors(change, msg):
    base = {"program": "sux", "package": "su", "help": "x", "mode": "stream",
            "trace_behavior": "1:1"}
    with pytest.raises(DescriptorError, match=msg):
        parse_descriptor({**base, **change})


def test_invalid_descriptor_skipped_with_reason(fakes, caplog):
    (fakes / "desc" / "broken.yaml").write_text("program: sufake_scale2\npackage: nope\n")
    with caplog.at_level(logging.WARNING, logger="wiz.adapters"):
        load_adapters()
    assert "broken" in UNAVAILABLE and UNAVAILABLE["broken"].package is None
    assert "adapter descriptor skipped" in caplog.text
    assert "sufake_scale" in _REGISTRY         # the others still load


def test_fixture_descriptors_validate_against_schema(fakes):
    jsonschema = pytest.importorskip("jsonschema")
    import yaml
    schema = json.loads(SCHEMA.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    for path in sorted((fakes / "desc").glob("*.yaml")):
        jsonschema.validate(yaml.safe_load(path.read_text()), schema)
    bad = {"program": "x", "package": "su", "help": "", "mode": "stream",
           "trace_behavior": "2:1"}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)


# ----------------------------------------------------------------------------
# SU execution
# ----------------------------------------------------------------------------
def test_wiz_id_pairing():
    ids = np.array([0, 1, 32767, 32768, 65535, 65536, 2**31 - 1])
    lo, hi = encode_ids(ids)
    h = np.zeros(len(ids), header_dtype())
    h["unass0"], h["unass1"] = lo, hi
    np.testing.assert_array_equal(decode_ids(h), ids)
    with pytest.raises(WizError, match="2147483648 of trace 1"):
        encode_ids(np.array([5, 2**31]))


@pytest.mark.parametrize("program", ["sufake_scale", "sufake_scale_g", "sufake_slurp",
                                     "sufake_slurp_g"])
def test_one_to_one_stream_and_gather(fakes, tmp_path, program):
    src = tmp_path / "in.wiz"
    ds_in, data = make_data(src, vectors=("TRACE", "AUX"))
    ds, stats, _ = run_flow(src, tmp_path / "o.wiz", adapter(program, factor=3.0))
    np.testing.assert_allclose(ds.vector("TRACE"), data * 3)
    np.testing.assert_array_equal(ds.vector("AUX"), data * 2)      # passed through
    for n in ("cdp", "offset", "tracf", "sx", "wb", "wiz_id"):
        np.testing.assert_array_equal(ds.header(n), ds_in.header(n))
    st = stats[1]
    assert (st.gathers_in, st.gathers_out, st.traces_in, st.traces_out) == (4, 4, 12, 12)
    assert st.processes == (1 if program.endswith(("scale", "slurp")) else 4)
    assert st.external_seconds > 0
    assert ds.sorted_by == ["cdp"]


def test_out_keeps_the_input_vector(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    _, data = make_data(src)
    ds, _, _ = run_flow(src, tmp_path / "o.wiz", adapter("sufake_scale", factor=2.0, out="NEW"))
    np.testing.assert_array_equal(ds.vector("TRACE"), data)
    np.testing.assert_allclose(ds.vector("NEW"), data * 2)


def test_out_and_vector_checked(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    make_data(src, vectors=("TRACE", "AUX"))
    for kw, msg in (({"out": "AUX"}, "already exists"), ({"out": "lower"}, "not a vector name"),
                    ({"vector": "NOPE"}, "no vector NOPE")):
        with pytest.raises(WizError, match=msg):
            Flow([In(file=str(src)), adapter("sufake_scale", **kw)]).validate()


def test_vector_param_selects_the_vector(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    _, data = make_data(src, vectors=("TRACE", "AUX"))
    ds, _, _ = run_flow(src, tmp_path / "o.wiz", adapter("sufake_scale_g", factor=5.0,
                                                         vector="AUX"))
    np.testing.assert_array_equal(ds.vector("TRACE"), data)
    np.testing.assert_allclose(ds.vector("AUX"), data * 10)


def _run_bounded(fn, timeout=120):
    """fn() in a thread; fail (not hang) if it deadlocks."""
    box = {}

    def target():
        try:
            box["result"] = fn()
        except BaseException as e:      # noqa: BLE001
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), f"no result after {timeout} s: deadlock?"
    if "error" in box:
        raise box["error"]
    return box["result"]


@pytest.mark.parametrize("program, per", [("sufake_scale", 50), ("sufake_slurp", 50),
                                          ("sufake_scale_g", 50_000),
                                          ("sufake_slurp_g", 50_000)])
def test_50000_traces_through_a_pipe(fakes, tmp_path, program, per):
    src = tmp_path / "big.wiz"
    _, data = make_data(src, ntr=50_000, per=per, nt=16, extra=False)
    ds, stats, _ = _run_bounded(lambda: run_flow(src, tmp_path / "o.wiz",
                                                 adapter(program, factor=2.0)))
    assert ds.ntr == 50_000
    np.testing.assert_allclose(ds.vector("TRACE"), data * 2)
    np.testing.assert_array_equal(ds.header("wiz_id"), np.arange(50_000))
    assert stats[1].processes == 1


@pytest.mark.parametrize("program, msg", [
    ("sufake_drop", "returned traces that do not match those sent .* first mismatch at "
                    "trace 1: sent wiz_id 1, got 2"),
    ("sufake_drop n=11", "returned 11 traces for 12 sent .* first mismatch at trace 11: "
                         "sent wiz_id 11, got no trace"),
    ("sufake_drop_g", "returned 2 traces for 3 sent .* first mismatch at trace 1: "
                      "sent wiz_id 1, got 2"),
    ("sufake_swap", "do not match those sent.* first mismatch at trace 0: sent wiz_id 0, "
                    "got 1"),
    ("sufake_swap_g", "different order.* first mismatch at trace 0: sent wiz_id 0, got 1"),
])
def test_wiz_id_mismatch_detected(fakes, tmp_path, program, msg):
    src = tmp_path / "in.wiz"
    make_data(src)
    program, _, n = program.partition(" n=")
    with pytest.raises(WizError, match=program) as e:
        run_flow(src, tmp_path / "o.wiz", adapter(program, **({"n": int(n)} if n else {})))
    assert e.match(msg)
    assert not (tmp_path / "o.wiz").exists()


def test_wiz_id_too_large(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    make_data(src, ids=np.arange(12) + 2**31 - 3)
    with pytest.raises(WizError, match=r"wiz_id 2147483648 .* outside 0..2147483647"):
        run_flow(src, tmp_path / "o.wiz", adapter("sufake_scale_g"))


def test_unass_attributes_rejected(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    with wiz.DatasetWriter(src, nt=4, dt=4.0, t0=0.0) as w:
        w.append(np.zeros((2, 4), np.float32), {"unass1": np.array([1, 2], np.int32)})
    with pytest.raises(WizError, match="unass1, which SU programs run by wiz use"):
        Flow([In(file=str(src)), adapter("sufake_scale")]).validate()


def test_unass_check_on_su_input_needs_header_values(fakes, tmp_path):
    """Static validation of an SU input lists every SU field (unass0/unass1
    included) without reading header values, so it must not report a clash;
    full validation sees the real attributes."""
    from wiz.su import wiz2su
    for name, unass in (("clean", np.zeros(2, np.int32)), ("used", np.array([1, 2], np.int32))):
        src = tmp_path / f"{name}.wiz"
        with wiz.DatasetWriter(src, nt=4, dt=4.0, t0=0.0) as w:
            w.append(np.zeros((2, 4), np.float32), {"cdp": np.array([1, 1], np.int32),
                                                    "unass1": unass})
        wiz2su(src, tmp_path / f"{name}.su")
        flow = Flow([In(file=str(tmp_path / f"{name}.su")), adapter("sufake_scale")])
        assert "unass1" in flow.validate(static=True)[0].attributes
        if name == "clean":
            flow.validate()                     # all-zero unass1 is not an attribute
        else:
            with pytest.raises(WizError, match="unass1, which SU programs run by wiz use"):
                flow.validate()


def test_header_write_back_limited_to_declared_fields(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    ds_in, _ = make_data(src)
    ds, _, flow = run_flow(src, tmp_path / "o.wiz", adapter("sufake_setkey", key="offset",
                                                            value=7))
    np.testing.assert_array_equal(ds.header("offset"), np.full(12, 7.0))
    for n in ("tracf", "cdp", "sx", "wb", "wiz_id"):     # tracf was changed by the program
        np.testing.assert_array_equal(ds.header(n), ds_in.header(n))
    # a coordinate comes back with the scalar applied (scalco=-100)
    ds, _, _ = run_flow(src, tmp_path / "o2.wiz", adapter("sufake_setkey", key="sx",
                                                          value=1234))
    np.testing.assert_allclose(ds.header("sx"), np.full(12, 12.34))
    assert ds.attributes()["sx"]["type"] == "f64"


def test_written_key_new_attribute_and_order(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    make_data(src)
    flow = Flow([In(file=str(src)), adapter("sufake_setkey", key="gx", value=3)])
    info = flow.validate()[-1]
    assert info.attributes["gx"] == {"type": "f64"} and info.grouped
    flow = Flow([In(file=str(src)), adapter("sufake_setkey", key="cdp", value=3)])
    info = flow.validate()[-1]
    assert info.sort_keys is None and not info.grouped


def test_failure_reports_command_and_stderr_tail(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    make_data(src)
    for program in ("sufake_fail", "sufake_fail_g"):
        with pytest.raises(WizError) as e:
            run_flow(src, tmp_path / "o.wiz", adapter(program))
        msg = str(e.value)
        assert f"{program} failed with exit status 3" in msg
        assert f"command: {fakes / 'bin' / program}" in msg
        assert "stderr (last 20 lines):" in msg
        assert "fake error line 29" in msg and "fake error line 10" in msg
        assert "fake error line 9\n" not in msg


def test_log_file_has_command_line_at_debug(fakes, tmp_path, capsys):
    src = tmp_path / "in.wiz"
    make_data(src)
    job = tmp_path / "demo.job"
    job.write_text(f"in file={src}\nsufake_scale factor=2 tmax=500\nout file={tmp_path}/o.wiz\n")
    flow = load_job(job)
    flow.run(log_path=tmp_path / "demo.log", progress_interval=1e9)
    log = (tmp_path / "demo.log").read_text()
    exe = fakes / "bin" / "sufake_scale"
    assert f"sufake_scale: {exe} factor=2 tmax=0.5" in log
    assert "1 external process" in log
    # summary: module rows, a rule, then the external-program rows
    lines = log.splitlines()
    rule = next(i for i, x in enumerate(lines) if x.startswith("3 out "))
    assert set(lines[rule + 1]) == {"-"} and len(lines[rule + 1]) == len(lines[rule - 3])
    assert lines[rule + 2].startswith("2 sufake_scale") and "1 external process" in lines[rule + 2]
    assert lines[rule + 3].startswith("flow done in ")
    err = capsys.readouterr().err
    assert f"{exe} factor=2" not in err         # debug stays out of the terminal
    assert "1 external process" in err


def test_reducing_stack(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    ds_in, data = make_data(src, vectors=("TRACE", "AUX"))
    flow = Flow([In(file=str(src)), adapter("sufake_stack")])
    flow.validate()
    assert any("dropped: wb" in w.msg for w in flow.warnings)
    for program in ("sufake_stack", "sufake_stack_g"):
        ds, stats, _ = run_flow(src, tmp_path / f"{program}.wiz", adapter(program))
        assert ds.ntr == 4 and "wb" not in ds.attributes()
        stack = data.reshape(4, 3, NT).sum(axis=1)
        np.testing.assert_allclose(ds.vector("TRACE"), stack)
        np.testing.assert_allclose(ds.vector("AUX"), stack * 2)     # every vector reduced
        np.testing.assert_array_equal(ds.header("cdp"), [100, 101, 102, 103])
        np.testing.assert_array_equal(ds.header("wiz_id"), [0, 3, 6, 9])
        np.testing.assert_allclose(ds.header("sx"), ds_in.header("sx")[::3])
        assert stats[1].gathers_out == 4 and stats[1].traces_out == 4
        assert stats[1].processes == (2 if program == "sufake_stack" else 8)
    with pytest.raises(WizError, match="cannot be kept beside"):
        Flow([In(file=str(src)), adapter("sufake_stack", out="NEW")]).validate()


# ----------------------------------------------------------------------------
# Madagascar
# ----------------------------------------------------------------------------
def test_rsf_gather(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    ds_in, data = make_data(src, vectors=("TRACE", "AUX"))
    ds, stats, _ = run_flow(src, tmp_path / "o.wiz", adapter("sffake_scale_off", factor=2.0))
    np.testing.assert_allclose(ds.vector("TRACE"), data * 2)
    np.testing.assert_array_equal(ds.vector("AUX"), data * 2)
    np.testing.assert_array_equal(ds.header("wiz_id"), ds_in.header("wiz_id"))
    assert stats[1].processes == 4
    hdr = json.loads((fakes / "rsf.jsonl").read_text().splitlines()[0])
    assert (hdr["n1"], hdr["n2"], hdr["d1"], hdr["o1"]) == ("8", "3", "0.004", "0")
    assert (hdr["o2"], hdr["d2"], hdr["label2"]) == ("0", "25", "offset")


def test_rsf_irregular_axis(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    offsets = np.tile([0.0, 25.0, 50.0], 4)
    offsets[7] = 30.0                               # second trace of gather 3
    make_data(src, offsets=offsets)
    with pytest.raises(WizError, match=r"not regular within tolerance 0.5.*irregular trace "
                                       r"positions: 1 \(offset=30, expected 25\)"):
        run_flow(src, tmp_path / "o.wiz", adapter("sffake_scale_off"))
    ds, _, _ = run_flow(src, tmp_path / "o2.wiz", adapter("sffake_scale", factor=1.0))
    hdr = json.loads((fakes / "rsf.jsonl").read_text().splitlines()[-1])
    assert (hdr["o2"], hdr["d2"], hdr["label2"]) == ("0", "1", "trace")


@pytest.mark.skipif(not Path("/opt/rsf/bin/sfscale").exists(), reason="no Madagascar")
def test_real_madagascar_pipe(tmp_path, monkeypatch):
    """The pipe convention against a real Madagascar program, when installed."""
    from wiz.adapters import rsf
    from wiz.adapters.pipe import Counters, run
    payload = rsf.encode(np.arange(12, dtype=np.float32).reshape(3, 4), 4.0, 0.0, 0, 1, "trace")
    monkeypatch.setenv("DATAPATH", str(tmp_path) + "/")
    c = rsf.Collector()
    run(["/opt/rsf/bin/sfscale", "dscale=2"], "sfscale", payload, c,
        logging.getLogger("t"), Counters())
    np.testing.assert_array_equal(rsf.decode(c.data(), (3, 4), "sfscale"),
                                  np.arange(12).reshape(3, 4) * 2)


def test_validation_starts_no_program(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    make_data(src)
    for static in (True, False):
        Flow([In(file=str(src)), adapter("sufake_scale", factor=2.0),
              adapter("sffake_scale")]).validate(static=static)
    assert argv_log(fakes) == []


def test_stream_program_killed_when_a_later_module_fails(fakes, tmp_path):
    from wiz.runtime import Module

    class Boom(Module):
        name = "boom"

        def process(self, g):
            raise WizError("boom")

    src = tmp_path / "in.wiz"
    make_data(src)
    m = adapter("sufake_scale")
    with pytest.raises(WizError, match="boom"):
        Flow([In(file=str(src)), m, Boom()]).run(progress_interval=1e9)
    procs = [p.proc for p in m.stream_pipes.values()]
    assert procs and all(p.poll() is not None for p in procs)
    assert m.pipes == []


# ----------------------------------------------------------------------------
# workers= (gather mode): programs run in parallel, results as with one worker
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("program, values", [
    ("sufake_scale_g", {"factor": 2.0}),
    ("sufake_stack_g", {}),
    ("sffake_scale", {"factor": 3.0}),
])
def test_workers_give_the_same_result(fakes, tmp_path, program, values):
    src = tmp_path / "in.wiz"
    make_data(src, ntr=24, per=3)
    one, _, _ = run_flow(src, tmp_path / "one.wiz", adapter(program, **values))
    many, stats, _ = run_flow(src, tmp_path / "many.wiz", adapter(program, workers=3, **values))
    assert many.ntr == one.ntr
    np.testing.assert_array_equal(many.vector("TRACE"), one.vector("TRACE"))
    for name in one.attributes(hidden=True):
        np.testing.assert_array_equal(many.header(name), one.header(name), err_msg=name)
    st = next(s for s in stats if s.name == program)
    assert st.processes == 8                        # one per gather, as with one worker


def test_workers_keep_the_order_when_later_gathers_finish_first(fakes, tmp_path, monkeypatch):
    src = tmp_path / "in.wiz"
    make_data(src, ntr=12, per=3)                   # cdp 100..103: the first sleeps longest
    monkeypatch.setenv("FAKE_SLEEP_BY_CDP", "0.1")
    log = tmp_path / "w.log"
    out, _, _ = run_flow(src, tmp_path / "o.wiz", adapter("sufake_sleep_g", workers=4),
                         log_path=log)
    np.testing.assert_array_equal(out.header("cdp"), np.repeat([100, 101, 102, 103], 3))
    np.testing.assert_array_equal(out.vector("TRACE"), wiz.open(src).vector("TRACE"))


def test_workers_failure_reports_the_program(fakes, tmp_path):
    src = tmp_path / "in.wiz"
    make_data(src)
    with pytest.raises(WizError, match="sufake_fail_g failed with exit status 3"):
        run_flow(src, tmp_path / "o.wiz", adapter("sufake_fail_g", workers=3))


def test_workers_programs_killed_when_the_flow_fails(fakes, tmp_path, monkeypatch):
    import time
    from wiz.runtime import Module

    class BoomOnThird(Module):
        name = "boom3"

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.seen = 0

        def process(self, g):
            self.seen += 1
            if self.seen == 3:
                raise WizError("boom")
            yield g

    src = tmp_path / "in.wiz"
    make_data(src, ntr=12, per=3)
    monkeypatch.setenv("FAKE_SLEEP", "30")          # gathers 1 and 2 are still running
    m = adapter("sufake_sleep_g", workers=4)
    start = time.perf_counter()
    with pytest.raises(WizError, match="boom"):
        run_flow(src, tmp_path / "o.wiz", BoomOnThird(), m)
    assert time.perf_counter() - start < 10         # killed, not waited for
    assert m.pool is None and not m.running._pipes


def test_workers_parameter(fakes, tmp_path):
    assert "workers" in {p["name"] for p in get_module("sufake_scale_g").describe()["params"]}
    assert "workers" not in {p["name"] for p in get_module("sufake_scale").describe()["params"]}
    src = tmp_path / "in.wiz"
    make_data(src)
    with pytest.raises(WizError, match="parameter 'workers': must be >= 1"):
        Flow([In(file=str(src)), adapter("sufake_scale_g", workers=0)]).validate()
    with pytest.raises(WizError, match="the name is reserved"):
        from wiz.adapters.descriptor import parse_descriptor
        parse_descriptor({"program": "x", "package": "su", "help": "x", "mode": "gather",
                          "trace_behavior": "1:1",
                          "params": [{"name": "workers", "type": "int"}]})
