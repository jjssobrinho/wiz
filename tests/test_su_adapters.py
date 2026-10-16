"""The curated SU adapters (src/wiz/adapters/su) against the real SU programs.

Each module's output must equal the program run directly on the same SU file:
identical samples, identical declared header fields. Small synthetic data. The
SU tests are skipped when SU is not installed (PATH or $CWPROOT/bin); the
descriptor checks at the top run everywhere.
"""
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import wiz
from wiz.adapters import BUILTIN_DIRS, PATH_VAR, UNAVAILABLE, find_executable, load_adapters
from wiz.adapters.descriptor import load_descriptor, parse_descriptor
from wiz.cli import main
from wiz.job import load_job
from wiz.modules.io import In, Out
from wiz.runtime import Flow, get_module
from wiz.sorting import runs
from wiz.su import decode_headers, trace_dtype, wiz2su

SU_DIR = BUILTIN_DIRS[0]
SCHEMA = Path(__file__).resolve().parents[1] / "docs" / "adapter.schema.json"
CURATED = ["sudipfilt", "sufilter", "sufxdecon", "sugain", "sumute", "sunmo", "suradon",
           "sushw", "sustack", "sustolt"]
NTR, PER, NT = 12, 4, 64


# ----------------------------------------------------------------------------
# descriptors (no SU needed)
# ----------------------------------------------------------------------------
def test_curated_descriptors_load_and_match_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text())
    assert sorted(p.stem for p in SU_DIR.glob("*.yaml")) == CURATED
    for path in sorted(SU_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        jsonschema.validate(data, schema)
        d = load_descriptor(path)
        assert d.program == path.stem and d.package == "su" and not d.review
        assert d.help and all(p.help for p in d.params), path.name


def _desc(**extra):
    return {"program": "sux", "package": "su", "help": "x", "mode": "stream",
            "trace_behavior": "1:1", **extra}


def test_table_params_and_list_keys():
    d = parse_descriptor(_desc(
        params=[{"name": "keys", "type": "strs", "kind": "su_key", "default": ["cdp"]},
                {"name": "t", "type": "floats", "units": "s", "table": "fn"},
                {"name": "v", "type": "floats", "table": "fn"}],
        headers_written=["$keys"]))
    from wiz.adapters.module import make_module_class
    cls = make_module_class(d, "/bin/sux")
    m = cls(keys="fldr,ep", t=[[0, 100], [0, 250]], v=[[1500, 2000], [1600, 2100]])
    assert m.command() == ["/bin/sux", "keys=fldr,ep", "t=0,0.1", "v=1500,2000",
                           "t=0,0.25", "v=1600,2100"]
    assert m._fields(d.headers_written) == ["fldr", "ep"]
    with pytest.raises(wiz.WizError, match="'nokey' is not one of"):
        cls(keys="cdp,nokey")
    with pytest.raises(wiz.WizError, match="a table column"):
        parse_descriptor(_desc(params=[{"name": "k", "type": "str", "kind": "su_key",
                                        "table": "x"}], headers_read=["$k"]))


def test_review_flag_keeps_a_draft_unregistered(tmp_path, monkeypatch):
    (tmp_path / "sux.yaml").write_text(yaml.safe_dump(_desc(review=True)))
    (tmp_path / "sumute.yaml").write_text(yaml.safe_dump(
        {**_desc(review=True), "program": "sumute"}))
    monkeypatch.setenv(PATH_VAR, str(tmp_path))
    try:
        load_adapters()
        assert "draft descriptor (review: true)" in UNAVAILABLE["sux"].reason
        if find_executable(load_descriptor(SU_DIR / "sumute.yaml"))[0]:
            assert "sumute" not in UNAVAILABLE      # a draft never shadows a descriptor
            assert get_module("sumute").descriptor.path == str(SU_DIR / "sumute.yaml")
    finally:
        monkeypatch.delenv(PATH_VAR)
        load_adapters()


SELFDOC = '''#!/bin/sh
if [ -t 0 ]; then cat <<'EOF'

 SUFAKE - a fake program for draft tests

 sufake <stdin >stdout [optional parameters]

 Required parameters:
 tmute=		array of times (sec)

 Optional parameters:
 key=cdp		header key word to use
 verbose=0	flag; 1 = echo
 f=10,20		frequencies (Hz)
 tmpdir=		directory for temporary files

 Notes:
 x=1 is not a parameter line
EOF
exit 1
fi
echo "waiting for traces" >&2
exit 2
'''


def test_draft_from_selfdoc_on_a_terminal(tmp_path, monkeypatch, capsys):
    """No sudoc: the self-doc comes from the program with a terminal as stdin."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sufake").write_text(SELFDOC)
    (bin_dir / "sufake").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.delenv("CWPROOT", raising=False)
    out = tmp_path / "desc" / "sufake.yaml"
    out.parent.mkdir()
    assert main(["adapter", "draft-su", "sufake", "-o", str(out)]) == 0
    data = yaml.safe_load(out.read_text())
    assert data["review"] is True and data["help"] == "A fake program for draft tests"
    p = {x["name"]: x for x in data["params"]}
    assert list(p) == ["tmute", "key", "verbose", "f", "tmpdir"]      # not x (in Notes)
    assert p["tmute"]["type"] == "floats" and p["tmute"]["units"] == "s"
    assert p["key"] == {"name": "key", "type": "str", "kind": "su_key", "default": "cdp",
                        "help": "header key word to use"}
    assert p["verbose"]["type"] == "bool" and p["verbose"]["default"] is False
    assert p["f"]["type"] == "ints" and p["f"]["units"] == "Hz"
    assert "names a file or directory" in out.read_text()            # tmpdir flagged
    assert main(["adapter", "draft-su", "sufake", "-o", str(out)]) == 1   # no --force
    assert "already exists (use --force" in capsys.readouterr().err
    assert main(["adapter", "draft-su", "sufake", "-o", str(out), "--force"]) == 0
    monkeypatch.setenv(PATH_VAR, str(out.parent))
    try:
        load_adapters()
        assert "draft descriptor" in UNAVAILABLE["sufake"].reason
    finally:
        monkeypatch.delenv(PATH_VAR)
        load_adapters()


# ----------------------------------------------------------------------------
# the real programs
# ----------------------------------------------------------------------------
HAVE_SU = find_executable(load_descriptor(SU_DIR / "sugain.yaml"))[0] is not None
su_only = pytest.mark.skipif(not HAVE_SU, reason="SU is not installed (PATH or $CWPROOT/bin)")


@pytest.fixture
def su(monkeypatch):
    """The built-in SU adapters, registered from the real environment."""
    monkeypatch.delenv(PATH_VAR, raising=False)
    load_adapters()
    for name in CURATED:
        get_module(name)
    return {name: get_module(name).executable for name in CURATED}


@pytest.fixture
def data(tmp_path):
    """3 cdps x 4 traces of band-limited noise with events, as wiz and SU."""
    rng = np.random.default_rng(7)
    noise = rng.normal(size=(NTR, NT + 8))
    kernel = np.hanning(9)
    smooth = np.array([np.convolve(r, kernel, mode="valid") for r in noise])[:, :NT]
    for i in range(NTR):
        smooth[i, 10 + (i % PER) * 6] += 5.0                       # a dipping event
    samples = smooth.astype(np.float32)
    hdr = {"cdp": np.repeat(np.arange(100, 100 + NTR // PER), PER).astype(np.int32),
           "offset": np.tile(np.arange(100.0, 100.0 + 200 * PER, 200), NTR // PER),
           "fldr": np.ones(NTR, np.int32), "tracf": np.arange(1, NTR + 1, dtype=np.int32),
           "scalco": np.full(NTR, -10, np.int32),
           "sx": 1000.5 + 25.0 * np.arange(NTR), "gx": 1100.0 + 25.0 * np.arange(NTR),
           "wb": np.linspace(0, 1, NTR).astype(np.float32)}
    path = tmp_path / "in.wiz"
    with wiz.DatasetWriter(path, nt=NT, dt=4.0, t0=0.0, sorted_by=["cdp"]) as w:
        w.define("wb", "f32", units="ms")
        w.append(samples, hdr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # wb is not an SU field
        wiz2su(path, tmp_path / "in.su")
    return path, tmp_path / "in.su"


def run_direct(exe, args, su_path, per_gather=False) -> np.ndarray:
    """SU records from running a program on an SU file (or on each cdp gather)."""
    raw = Path(su_path).read_bytes()
    dt = trace_dtype(NT)
    rec = np.frombuffer(raw, dtype=dt)
    parts = [rec[r] for r in runs(rec["hdr"]["cdp"])] if per_gather else [rec]
    out = []
    for part in parts:
        r = subprocess.run([exe, *args], input=part.tobytes(), capture_output=True, check=True)
        out.append(np.frombuffer(r.stdout, dtype=dt))
    return np.concatenate(out)


def run_wiz(src, out, *mods):
    flow = Flow([In(file=str(src)), *mods, Out(file=str(out))])
    stats = flow.run(progress_interval=1e9)
    return wiz.open(out), stats, flow


CASES = {   # program: (wiz parameters, the same on SU's command line, headers to compare)
    "sugain": ({"agc": True, "wagc": 100.0}, ["agc=1", "wagc=0.1"], []),
    "sufilter": ({"f": [5, 10, 40, 60]}, ["f=5,10,40,60"], []),
    "sumute": ({"xmute": [100, 700], "tmute": [40, 120], "ntaper": 3},
               ["xmute=100,700", "tmute=0.04,0.12", "ntaper=3"], ["muts", "mute"]),
    "sunmo": ({"tnmo": [[0, 100]], "vnmo": [[1500, 2500]]},
              ["tnmo=0,0.1", "vnmo=1500,2500"], []),
    "sufxdecon": ({"ntrw": 4, "ntrf": 2, "fmax": 60.0}, ["ntrw=4", "ntrf=2", "fmax=60"], []),
    "sudipfilt": ({"dx": 200.0, "slopes": [-0.5, 0, 0.5], "amps": [0, 1, 0]},
                  ["dx=200", "slopes=-0.0005,0,0.0005", "amps=0,1,0"], []),
    "suradon": ({"choose": 2, "pmin": -100.0, "pmax": 400.0, "dp": 20.0, "offref": 700.0},
                ["choose=2", "pmin=-100", "pmax=400", "dp=20", "offref=700"],
                ["tracl", "tracr"]),
    "sushw": ({"key": ["fldr", "ep"], "a": [7, 3], "b": [0, 1]},
              ["key=fldr,ep", "a=7,3", "b=0,1"], ["fldr", "ep"]),
    "sustack": ({}, [], ["cdp", "nhs", "tracl", "offset"]),
    "sustolt": ({"cdpmin": 100, "cdpmax": 102, "dxcdp": 25.0, "tmig": [0, 100],
                 "vmig": [1500, 2500]},
                ["cdpmin=100", "cdpmax=102", "dxcdp=25", "tmig=0,0.1", "vmig=1500,2500"], []),
}


@su_only
@pytest.mark.parametrize("program", CURATED)
def test_equals_direct_run(su, data, tmp_path, program):
    src, su_file = data
    values, args, headers = CASES[program]
    m = get_module(program)(**values)
    per_gather = m.descriptor.mode == "gather"
    ref = run_direct(su[program], args, su_file, per_gather)
    ds, _, _ = run_wiz(src, tmp_path / "o.wiz", m)
    assert ds.ntr == len(ref)
    np.testing.assert_array_equal(ds.vector("TRACE"), ref["data"])
    if program != "sustack":
        assert ds.ntr == NTR
    assert headers == [] or set(headers) <= set(ds.attributes())
    want = decode_headers(ref["hdr"], headers)
    for h in headers:
        np.testing.assert_array_equal(np.asarray(ds.header(h)), want[h].astype(
            np.asarray(ds.header(h)).dtype), err_msg=h)
    if values and program != "sushw":       # the module changed the samples
        assert not np.array_equal(ds.vector("TRACE"), wiz.open(src).vector("TRACE"))


def _job(tmp_path, body: str) -> Path:
    job = tmp_path / "t.job"
    job.write_text(f"in file={tmp_path}/in.wiz\n{body}\nout file={tmp_path}/o.wiz\n")
    return job


@su_only
def test_ms_given_seconds_on_command_line(su, data, tmp_path):
    src, su_file = data
    job = _job(tmp_path, "sumute xmute=100,700 tmute=40,120\n"
                         "sunmo cdp=100,102 tnmo=0,100 vnmo=1500,2500\n"
                         "    tnmo=0,150 vnmo=1800,3000")
    load_job(job).run(log_path=tmp_path / "t.log", progress_interval=1e9)
    log = (tmp_path / "t.log").read_text()
    assert f"{su['sumute']} xmute=100,700 tmute=0.04,0.12" in log
    assert (f"{su['sunmo']} cdp=100,102 tnmo=0,0.1 vnmo=1500,2500 tnmo=0,0.15 "
            f"vnmo=1800,3000") in log
    ref = run_direct(su["sumute"], ["xmute=100,700", "tmute=0.04,0.12"], su_file)
    mid = tmp_path / "mid.su"
    mid.write_bytes(ref.tobytes())
    ref = run_direct(su["sunmo"], ["cdp=100,102", "tnmo=0,0.1", "vnmo=1500,2500",
                                   "tnmo=0,0.15", "vnmo=1800,3000"], mid)
    ds = wiz.open(tmp_path / "o.wiz")
    np.testing.assert_array_equal(ds.vector("TRACE"), ref["data"])
    np.testing.assert_array_equal(ds.header("muts"), ref["hdr"]["muts"])
    assert ds.attributes()["muts"]["units"] == "ms"


@su_only
def test_sushw_attribute_seen_by_later_modules(su, data, tmp_path):
    job = _job(tmp_path, 'sushw key=fldr,ep a=7,3 b=0,1\n'
                         'attributes add name=x type=i32 expr="fldr*10+ep"')
    flow = load_job(job)
    info = flow.validate()
    assert {"fldr", "ep", "x"} <= set(info[-1].attributes)
    flow.run(progress_interval=1e9)
    ds = wiz.open(tmp_path / "o.wiz")
    np.testing.assert_array_equal(ds.header("ep"), 3 + np.arange(NTR))
    np.testing.assert_array_equal(ds.header("x"), 73 + np.arange(NTR))


@su_only
def test_sustack_count_and_dropped_attributes(su, data, tmp_path):
    src, _ = data
    flow = Flow([In(file=str(src)), get_module("sustack")(), Out(file=str(tmp_path / "o.wiz"))])
    flow.validate()
    assert [w.msg for w in flow.warnings if "dropped" in w.msg] == [
        "sustack reduces traces, so attributes are taken from its SU output headers; "
        "attributes that are not SU fields are dropped: wb"]
    stats = flow.run(progress_interval=1e9)
    ds = wiz.open(tmp_path / "o.wiz")
    assert ds.ntr == 3 and stats[1].traces_in == NTR and stats[1].traces_out == 3
    assert "wb" not in ds.attributes()
    np.testing.assert_array_equal(ds.header("wiz_id"), [0, 4, 8])
    np.testing.assert_array_equal(ds.header("nhs"), [PER] * 3)
    np.testing.assert_array_equal(ds.header("offset"), [0, 0, 0])


@su_only
def test_mixed_flow_with_vector_and_out(su, data, tmp_path):
    src, su_file = data
    job = _job(tmp_path, "traces copy from=TRACE to=RAW\n"
                         "sugain agc=true wagc=100\n"
                         "sufilter f=5,10,40,60 vector=RAW out=FILT\n"
                         "qcamp from=0 to=200 out=rms vector=FILT\n"
                         "sufxdecon vector=FILT ntrw=4 ntrf=2")
    stats = load_job(job).run(progress_interval=1e9)
    ds = wiz.open(tmp_path / "o.wiz")
    assert sorted(ds.vectors()) == ["FILT", "RAW", "TRACE"]
    np.testing.assert_array_equal(ds.vector("RAW"), wiz.open(src).vector("TRACE"))
    np.testing.assert_array_equal(
        ds.vector("TRACE"), run_direct(su["sugain"], ["agc=1", "wagc=0.1"], su_file)["data"])
    filt = run_direct(su["sufilter"], ["f=5,10,40,60"], su_file)
    mid = tmp_path / "filt.su"
    mid.write_bytes(filt.tobytes())
    fx = run_direct(su["sufxdecon"], ["ntrw=4", "ntrf=2"], mid, per_gather=True)
    np.testing.assert_array_equal(ds.vector("FILT"), fx["data"])
    expected_rms = np.sqrt(np.mean(filt["data"][:, :51].astype(np.float64) ** 2, axis=1))
    np.testing.assert_allclose(ds.header("rms"), expected_rms, rtol=1e-5)
    by_name = {s.name: s for s in stats}
    assert by_name["sugain"].processes == 1 and by_name["sufxdecon"].processes == 3


@su_only
def test_draft_su_with_sudoc(su, tmp_path):
    out = tmp_path / "sugain.yaml"
    main(["adapter", "draft-su", "sugain", "-o", str(out)])
    text = out.read_text()
    assert "from `sudoc sugain`" in text
    data = yaml.safe_load(text)
    assert data["review"] is True
    names = [p["name"] for p in data["params"]]
    for n in ("panel", "tpow", "epow", "agc", "wagc", "clip", "scale", "vred", "mark",
              "tmpdir"):
        assert n in names
    wagc = next(p for p in data["params"] if p["name"] == "wagc")
    assert wagc["units"] == "s" and wagc["default"] == 0.5
    assert data["headers_read"] == ["delrt", "mark", "offset"]


# ----------------------------------------------------------------------------
# suradon: refused choose= values, ensembles following the gathers
# ----------------------------------------------------------------------------
def _suradon_class():
    from wiz.adapters.module import make_module_class
    return make_module_class(load_descriptor(SU_DIR / "suradon.yaml"), "/bin/suradon")


@pytest.mark.parametrize("choose, msg", [
    ("0", "choose=0 returns Radon-domain traces (np per gather), not one trace per input "
          "trace; use radon_demult"),
    ("4", "choose=4 turns Radon-domain traces back into offsets"),
])
def test_suradon_refuses_choose_values_that_change_the_traces(choose, msg):
    with pytest.raises(wiz.WizError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        _suradon_class()(choose=choose)
    with pytest.raises(wiz.WizError, match="5 is not one of"):
        _suradon_class()(choose="5")
    assert _suradon_class()(choose="3").values["choose"] == 3


def test_suradon_ensemble_follows_the_gathers(data):
    src, _ = data                                    # 3 cdps x 4 traces, sorted by cdp
    m = _suradon_class()()
    Flow([In(file=str(src)), m]).validate(static=True)
    assert m.values["cdpkey"] == "cdp" and "cdp" in m.read
    from wiz.runtime import Gather
    g = Gather((100,), {"cdp": np.full(4, 100, np.int32)}, np.zeros((4, NT), np.float32))
    cmd = m.command(g)
    assert "cdpkey=cdp" in cmd and "nxmax=4" in cmd
    m = _suradon_class()(nxmax="3")
    Flow([In(file=str(src)), m]).validate(static=True)
    with pytest.raises(wiz.WizError, match="gather \\(100,\\) has 4 traces, more than "
                                           "nxmax=3; raise nxmax="):
        m.command(g)


def test_suradon_ensemble_key_mismatch(data, tmp_path):
    src, _ = data
    with pytest.raises(wiz.WizError, match="suradon groups traces by cdpkey=fldr, but the "
                                           "stream's gathers are by cdp"):
        Flow([In(file=str(src)), _suradon_class()(cdpkey="fldr")]).validate(static=True)
    from wiz.modules.sort import Sort
    with pytest.raises(wiz.WizError, match="gathers are by 'wb', which is not one"):
        Flow([In(file=str(src)), Sort(keys="wb"), _suradon_class()()]).validate(static=True)


@pytest.mark.parametrize("extra, msg", [
    ({"ensemble": {"key": "k"}, "mode": "stream"}, "ensemble is for SU programs in gather mode"),
    ({"ensemble": {"key": "n"}}, "key 'n' must name a str parameter with kind: su_key"),
    ({"ensemble": {"size": "k"}}, "size 'k' must name an int parameter"),
    ({"ensemble": {"what": "k"}}, "ensemble must be a mapping"),
])
def test_ensemble_descriptor_checks(extra, msg):
    params = [{"name": "k", "type": "str", "kind": "su_key"}, {"name": "n", "type": "int"}]
    with pytest.raises(wiz.WizError, match=msg):
        parse_descriptor({**_desc(mode="gather", params=params), **extra})


def test_refused_descriptor_checks():
    with pytest.raises(wiz.WizError, match="a refused value is also one of the choices"):
        parse_descriptor(_desc(params=[{"name": "c", "type": "int", "choices": [0, 1],
                                        "refused": {0: "no"}}]))
    with pytest.raises(wiz.WizError, match="refused must map values to messages"):
        parse_descriptor(_desc(params=[{"name": "c", "type": "int", "refused": [0]}]))
