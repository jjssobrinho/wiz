"""The curated Madagascar adapters (src/wiz/adapters/rsf) and `wiz adapter draft-rsf`.

Each module's output must equal the program run directly on the same gather
written as an .rsf file (header + binary, DATAPATH). Small synthetic data. The
tests that need Madagascar are skipped when it is not installed; the descriptor
checks and the draft test with a fake `rsf` package run everywhere.
"""
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import wiz
from wiz.adapters import BUILTIN_DIRS, PATH_VAR, UNAVAILABLE, find_executable, load_adapters
from wiz.adapters.descriptor import load_descriptor, parse_descriptor
from wiz.adapters.module import make_module_class
from wiz.adapters.rsf import parse_header
from wiz.cli import main
from wiz.job import load_job
from wiz.modules.io import In, Out
from wiz.runtime import Flow, get_module
from wiz.sorting import runs
from wiz.su import trace_dtype, wiz2su

RSF_DIR = BUILTIN_DIRS[1]
SCHEMA = Path(__file__).resolve().parents[1] / "docs" / "adapter.schema.json"
CURATED = ["sfagc", "sfbandpass", "sffxdecon", "sfmutter", "sfradon"]
ONE_TO_ONE = [p for p in CURATED if p != "sfradon"]     # sfradon: test_transform.py
NG, PER, NT, DT = 3, 6, 128, 4.0
OFFSETS = 100.0 + 200.0 * np.arange(PER)


# ----------------------------------------------------------------------------
# descriptors (no Madagascar needed)
# ----------------------------------------------------------------------------
def test_curated_descriptors_load_and_match_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text())
    assert sorted(p.stem for p in RSF_DIR.glob("*.yaml")) == CURATED
    for path in sorted(RSF_DIR.glob("*.yaml")):
        jsonschema.validate(yaml.safe_load(path.read_text()), schema)
        d = load_descriptor(path)
        assert d.program == path.stem and d.package == "madagascar" and not d.review
        assert d.mode == "gather"
        assert d.trace_behavior == ("transform" if d.transform else "1:1"), path.name
        assert d.help and all(p.help for p in d.params), path.name
    assert load_descriptor(RSF_DIR / "sfmutter.yaml").axis2.attribute == "offset"
    assert load_descriptor(RSF_DIR / "sfbandpass.yaml").axis2.attribute is None


def test_fixed_args_on_the_command_line():
    d = load_descriptor(RSF_DIR / "sfmutter.yaml")
    m = make_module_class(d, "/x/sfmutter")(v0=2000, tp=40)
    assert m.command() == ["/x/sfmutter", "half=n", "tp=0.04", "v0=2000"]
    base = {"program": "sfx", "package": "madagascar", "help": "x", "mode": "gather",
            "trace_behavior": "1:1"}
    for fixed, msg in ((["half"], "not a key=value"), (["v=1"], "also a parameter")):
        with pytest.raises(wiz.WizError, match=msg):
            parse_descriptor({**base, "fixed_args": fixed,
                              "params": [{"name": "v", "type": "float"}]})


FAKE_DOC = '''
progs = {}

class rsfpar(object):
    def __init__(self, type, default='', range='', desc=''):
        self.type = type + ' ' * (len('strings') - len(type))
        if type == 'bool':
            default = {'true': 'y', 'false': 'n'}.get(default, default)
            range = '[y/n]'
        self.default = "=" + str(default)
        self.range = " " + range
        self.desc = "\\t" + desc + "\\n"

class rsfprog(object):
    def __init__(self, name, file, desc=None):
        self.name, self.file, self.desc = name, file, desc
        self.snps = self.cmts = None
        self.pars = {}
    def synopsis(self, snps, cmts):
        self.snps, self.cmts = snps, cmts
    def par(self, name, par):
        self.pars[name] = par
'''

FAKE_PROG = '''
import rsf.doc as doc
p = doc.rsfprog('sffake', 'user/fake/Mfake.c', 'A fake program. ')
p.synopsis('sffake < in.rsf > out.rsf aux=aux.rsf v0=1.5 ...', '')
p.par('aux', doc.rsfpar('string', '', '', 'auxiliary input file name'))
p.par('v0', doc.rsfpar('float', '1.5', '', 'velocity'))
p.par('fhi', doc.rsfpar('float', '', '', 'High frequency in band'))
p.par('wlen', doc.rsfpar('float', '0.2', '', 'time window length'))
p.par('fmax', doc.rsfpar('float', '1./(2*dt)', '', 'maximum frequency in Hz'))
p.par('rect#', doc.rsfpar('int', '(10,3,1,...)', '', 'smoothing radius on #-th axis'))
p.par('kind', doc.rsfpar('int', '0', '[0,1,2]', 'kind of thing'))
p.par('inner', doc.rsfpar('bool', 'n', '', 'if y, do inner'))
p.par('wts', doc.rsfpar('floats', '', '', 'weights'))
p.par('out2', doc.rsfpar('file', '', '', 'second output'))
doc.progs['sffake'] = p
'''


def test_draft_rsf_from_a_fake_rsf_package(tmp_path, monkeypatch, capsys):
    """draft-rsf reads rsf.doc in a separate Python, from $RSFROOT/lib/python3.X."""
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    pkg = tmp_path / "rsfroot" / "lib" / version / "site-packages" / "rsf"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "doc.py").write_text(FAKE_DOC)
    (pkg / "prog.py").write_text(FAKE_PROG)
    monkeypatch.setenv("RSFROOT", str(tmp_path / "rsfroot"))
    out = tmp_path / "desc" / "sffake.yaml"
    out.parent.mkdir()
    assert main(["adapter", "draft-rsf", "sffake", "-o", str(out)]) == 0
    text = out.read_text()
    data = yaml.safe_load(text)
    assert data["review"] is True and data["package"] == "madagascar"
    assert data["mode"] == "gather" and data["axis2"] == "trace"
    assert data["help"] == "A fake program"
    p = {x["name"]: x for x in data["params"]}
    assert list(p) == ["v0", "fhi", "wlen", "fmax", "rect1", "rect2", "kind", "inner", "wts"]
    assert "aux" not in p and "out2" not in p
    assert text.count("auxiliary file: wiz cannot pass files") == 2
    assert p["v0"]["units"] == "m/s" and "default" not in p["v0"]     # 1.5 is km/s
    assert p["fhi"]["units"] == "Hz" and p["fmax"]["units"] == "Hz"
    assert "default" not in p["fmax"] and "'1./(2*dt)' is an expression" in text
    assert p["wlen"] == {"name": "wlen", "type": "float", "units": "s", "default": 0.2,
                         "help": "time window length"}
    assert (p["rect1"]["default"], p["rect2"]["default"]) == (10, 3)
    assert p["rect2"]["help"] == "smoothing radius on axis 2 (traces)"
    assert p["kind"]["choices"] == [0, 1, 2]
    assert p["inner"] == {"name": "inner", "type": "bool", "default": False,
                          "help": "if y, do inner"}
    assert p["wts"]["type"] == "floats"
    assert "confirm units" in text
    assert main(["adapter", "draft-rsf", "sffake", "-o", str(out)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["adapter", "draft-rsf", "nosuch", "-o", str(tmp_path / "n.yaml")]) == 1
    assert "has no program 'nosuch'" in capsys.readouterr().err
    monkeypatch.setenv(PATH_VAR, str(out.parent))
    try:
        load_adapters()
        assert "draft descriptor" in UNAVAILABLE["sffake"].reason
    finally:
        monkeypatch.delenv(PATH_VAR)
        load_adapters()


# ----------------------------------------------------------------------------
# the real programs
# ----------------------------------------------------------------------------
HAVE_RSF = find_executable(load_descriptor(RSF_DIR / "sfbandpass.yaml"))[0] is not None
rsf_only = pytest.mark.skipif(not HAVE_RSF, reason="Madagascar is not installed")


@pytest.fixture
def mada(monkeypatch, tmp_path):
    monkeypatch.delenv(PATH_VAR, raising=False)
    monkeypatch.setenv("DATAPATH", f"{tmp_path}/")
    load_adapters()
    return {name: get_module(name).executable for name in CURATED}


def make_data(path, offsets=None):
    """NG cdp gathers x PER traces: band-limited noise plus a hyperbolic event."""
    rng = np.random.default_rng(11)
    ntr = NG * PER
    noise = np.array([np.convolve(r, np.hanning(7), mode="valid")[:NT]
                      for r in rng.normal(size=(ntr, NT + 6))]) * 0.2
    off = np.tile(OFFSETS, NG) if offsets is None else offsets
    t = np.arange(NT) * DT / 1000.0
    for i in range(ntr):
        t_ev = np.sqrt(0.12 ** 2 + (off[i] / 2000.0) ** 2)
        noise[i] += np.exp(-((t - t_ev) / 0.012) ** 2)
    hdr = {"cdp": np.repeat(np.arange(1, NG + 1), PER).astype(np.int32), "offset": off,
           "wb": np.linspace(0, 1, ntr).astype(np.float32)}
    with wiz.DatasetWriter(path, nt=NT, dt=DT, t0=0.0, sorted_by=["cdp"]) as w:
        w.define("wb", "f32")
        w.append(noise.astype(np.float32), hdr)
    return wiz.open(path)


def write_rsf(path: Path, data: np.ndarray, o2: float, d2: float) -> None:
    """A gather as an .rsf file: text header, binary data in path@ (written here,
    independently of wiz.adapters.rsf)."""
    binary = Path(f"{path}@")
    data.astype("<f4").tofile(binary)
    path.write_text(f"n1={data.shape[1]} d1={DT / 1000} o1=0 n2={data.shape[0]} d2={d2} "
                    f'o2={o2} esize=4 data_format="native_float" in="{binary}"\n')


def read_rsf(path: Path) -> np.ndarray:
    hdr = parse_header(path.read_text(errors="replace"))
    data = np.fromfile(hdr["in"], dtype="<f4")
    return data.reshape(int(hdr["n2"]), int(hdr["n1"]))


def run_direct(exe, args, gathers, axis2_offset, tmp_path) -> np.ndarray:
    """The program run on each gather as an .rsf file; outputs stacked."""
    out = []
    for i, g in enumerate(gathers):
        src, dst = tmp_path / f"g{i}.rsf", tmp_path / f"o{i}.rsf"
        o2, d2 = (OFFSETS[0], OFFSETS[1] - OFFSETS[0]) if axis2_offset else (0, 1)
        write_rsf(src, g, o2, d2)
        with src.open("rb") as fin, dst.open("wb") as fout:
            subprocess.run([exe, *args], stdin=fin, stdout=fout, check=True,
                           env={**os.environ, "DATAPATH": f"{tmp_path}/"})
        out.append(read_rsf(dst))
    return np.concatenate(out)


CASES = {   # program: (wiz parameters, the same on the command line)
    "sfbandpass": ({"flo": 5.0, "fhi": 40.0}, ["flo=5", "fhi=40"]),
    "sffxdecon": ({"n2w": 4, "lenf": 2, "fmax": 60.0}, ["n2w=4", "lenf=2", "fmax=60"]),
    "sfmutter": ({"v0": 2000.0, "tp": 40.0, "t0": 0.0},
                 ["half=n", "v0=2000", "tp=0.04", "t0=0"]),
    "sfagc": ({"rect1": 25, "rect2": 2}, ["rect1=25", "rect2=2"]),
}


@rsf_only
@pytest.mark.parametrize("program", ONE_TO_ONE)
def test_equals_direct_run(mada, tmp_path, program):
    ds = make_data(tmp_path / "in.wiz")
    values, args = CASES[program]
    gathers = [np.asarray(ds.vector("TRACE")[r]) for r in runs(ds.header("cdp"))]
    ref = run_direct(mada[program], args, gathers, program == "sfmutter", tmp_path)
    flow = Flow([In(file=str(tmp_path / "in.wiz")), get_module(program)(**values),
                 Out(file=str(tmp_path / "o.wiz"))])
    stats = flow.run(progress_interval=1e9)
    out = wiz.open(tmp_path / "o.wiz")
    np.testing.assert_allclose(out.vector("TRACE"), ref, rtol=1e-6, atol=1e-6)
    assert not np.allclose(out.vector("TRACE"), ds.vector("TRACE"))     # it did something
    for n in ("cdp", "offset", "wb", "wiz_id"):
        np.testing.assert_array_equal(out.header(n), ds.header(n))
    assert stats[1].processes == NG


@rsf_only
def test_mutter_rejects_irregular_offsets(mada, tmp_path):
    off = np.tile(OFFSETS, NG)
    off[PER + 3] += 40.0                        # 4th trace of the 2nd gather
    make_data(tmp_path / "in.wiz", offsets=off)
    flow = Flow([In(file=str(tmp_path / "in.wiz")), get_module("sfmutter")(v0=2000),
                 Out(file=str(tmp_path / "o.wiz"))])
    with pytest.raises(wiz.WizError) as e:
        flow.run(progress_interval=1e9)
    msg = str(e.value)
    assert "sfmutter: axis 2 is offset, which is not regular within tolerance 0.5" in msg
    assert "irregular trace positions: 3 (offset=740, expected 700)" in msg
    assert "on gather (2,)" in msg
    assert not (tmp_path / "o.wiz").exists()


def su_direct(exe, args, su_path, nt) -> np.ndarray:
    r = subprocess.run([exe, *args], stdin=open(su_path, "rb"), capture_output=True,
                       check=True)
    return np.frombuffer(r.stdout, dtype=trace_dtype(nt))["data"]


@rsf_only
def test_mixed_su_and_madagascar_on_different_vectors(mada, tmp_path):
    su_exe = {n: find_executable(load_descriptor(BUILTIN_DIRS[0] / f"{n}.yaml"))[0]
              for n in ("sugain", "sufilter")}
    if None in su_exe.values():
        pytest.skip("SU is not installed")
    ds = make_data(tmp_path / "in.wiz")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wiz2su(tmp_path / "in.wiz", tmp_path / "in.su")
    job = tmp_path / "mixed.job"
    job.write_text(f"in file={tmp_path}/in.wiz\n"
                   "traces copy from=TRACE to=RAW\n"
                   "sugain agc=true wagc=100\n"
                   "sfbandpass flo=5 fhi=40 vector=RAW out=BP\n"
                   "sfmutter v0=2000 tp=40 vector=BP\n"
                   "sufilter f=5,10,40,60 vector=RAW\n"
                   f"out file={tmp_path}/o.wiz\n")
    stats = load_job(job).run(log_path=tmp_path / "mixed.log", progress_interval=1e9)
    out = wiz.open(tmp_path / "o.wiz")
    assert sorted(out.vectors()) == ["BP", "RAW", "TRACE"]
    np.testing.assert_array_equal(out.vector("TRACE"),
                                  su_direct(su_exe["sugain"], ["agc=1", "wagc=0.1"],
                                            tmp_path / "in.su", NT))
    np.testing.assert_array_equal(out.vector("RAW"),
                                  su_direct(su_exe["sufilter"], ["f=5,10,40,60"],
                                            tmp_path / "in.su", NT))
    gathers = [np.asarray(ds.vector("TRACE")[r]) for r in runs(ds.header("cdp"))]
    bp = run_direct(mada["sfbandpass"], ["flo=5", "fhi=40"], gathers, False, tmp_path)
    bp_gathers = np.split(bp, NG)
    mut = run_direct(mada["sfmutter"], ["half=n", "v0=2000", "tp=0.04"], bp_gathers, True,
                     tmp_path)
    np.testing.assert_allclose(out.vector("BP"), mut, rtol=1e-6, atol=1e-6)
    procs = {s.name: s.processes for s in stats}
    assert procs == {"in": None, "traces": None, "sugain": 1, "sfbandpass": NG,
                     "sfmutter": NG, "sufilter": 1, "out": None}
    assert f"{mada['sfmutter']} half=n tp=0.04 v0=2000" in (tmp_path / "mixed.log").read_text()


@rsf_only
def test_draft_rsf_real(tmp_path):
    out = tmp_path / "sfmutter.yaml"
    assert main(["adapter", "draft-rsf", "sfmutter", "-o", str(out)]) == 0
    text = out.read_text()
    data = yaml.safe_load(text)
    assert data["review"] is True
    p = {x["name"]: x for x in data["params"]}
    assert p["tp"]["units"] == "s" and p["t0"]["units"] == "s"
    assert p["v0"]["units"] == "m/s" and p["x0"]["units"] == "m"
    assert "offset" not in p and "# string offset=" in text
    parse_descriptor(data)
