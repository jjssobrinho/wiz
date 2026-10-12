"""Static validation (no samples, no header comparisons) and stopping at a job line."""
import builtins
import io
import pathlib

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.job import build_flow, parse_job
from wiz.runtime import Flow, JobError, Module, StreamInfo, list_modules, load_modules
from wiz.su import SU_HEADER_BYTES, wiz2su

from test_io import make_wiz       # 6 shots x 20 traces, sorted fldr,offset


def modules(*extra):
    load_modules()
    return {**{c.name: c for c in list_modules()}, **{c.name: c for c in extra}}


def flow_of(text, base, *extra) -> Flow:
    return build_flow(parse_job(text, str(base / "t.job"), {}), str(base / "t.job"),
                      modules(*extra), base_dir=base)


class _HeadOnly:
    """A file that may be read up to its first SU trace header, no further."""

    def __init__(self, f, path):
        self.f, self.path, self.n = f, path, 0

    def read(self, size=-1):
        if size is None or size < 0 or self.n + size > SU_HEADER_BYTES:
            raise AssertionError(f"read past the first SU header of {self.path}")
        self.n += size
        return self.f.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def close(self):
        self.f.close()


@pytest.fixture
def no_samples(monkeypatch):
    """Fail on any memmap, on opening a vector file, and on reading an SU file
    past its first header. Returns the list of paths opened."""
    opened = []
    real_open = builtins.open

    def guarded_open(file, mode="r", *a, **kw):
        p = pathlib.Path(file) if isinstance(file, (str, pathlib.PurePath)) else None
        if p is not None:
            opened.append(p)
            if p.parent.name == "vectors" or p.name == "traces.f32":
                raise AssertionError(f"static validation opened vector file {p}")
            if p.suffix == ".su" and "r" in mode:
                return _HeadOnly(real_open(file, mode, *a, **kw), p)
        return real_open(file, mode, *a, **kw)

    def no_memmap(*a, **kw):
        raise AssertionError(f"static validation memory-mapped {a[0] if a else kw}")

    def path_open(self, mode="r", *a, **kw):
        return guarded_open(self, mode, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(pathlib.Path, "open", path_open)
    monkeypatch.setattr(np, "memmap", no_memmap)
    return opened


@pytest.fixture
def datasets(tmp_path):
    a = make_wiz(tmp_path / "a.wiz").path
    b = make_wiz(tmp_path / "b.wiz", seed=2).path
    with pytest.warns(UserWarning, match="not representable"):
        wiz2su(a, tmp_path / "a.su")
    # same traces as a.wiz but shot numbers shifted: merge match keys differ
    src = wiz.open(a)
    hdr = src.headers()
    hdr["fldr"] = hdr["fldr"] + 100
    with wiz.DatasetWriter(tmp_path / "c.wiz", nt=src.nt, dt=src.dt, t0=src.t0) as w:
        w.define("offset", "f32", units="m")
        w.define("wb_twt", "f32", units="ms")
        w.append(np.asarray(src.traces), hdr)
    return tmp_path


FLOW = """\
in         file=a.wiz select=range(tracf, 1, 20, 2)
           merge=vec(b.wiz, TRACE, B)
sort       keys=offset,fldr
attributes add name=x expr=offset*2 units=m
traces     compute name=Y expr=TRACE*B
qcamp      from=0 to=wb_twt out=rms vector=Y
list       keys=fldr,x every=10 file=list.txt
sort       keys=fldr scope=gather
out        file=out.wiz drop=B
"""


@pytest.mark.parametrize("text", ["in file=a.su", "in file=a.wiz merge=vec(b.wiz, TRACE, B)"])
def test_the_guard_catches_full_validation(datasets, request, text):
    """Without static=True these read headers or samples, which the guard forbids."""
    request.getfixturevalue("no_samples")
    with pytest.raises(AssertionError):
        flow_of(text, datasets).validate()


def test_static_validation_reads_no_samples(datasets, request):
    full = flow_of(FLOW, datasets).validate()
    opened = request.getfixturevalue("no_samples")
    static = flow_of(FLOW, datasets).validate(static=True)
    assert static == full
    assert any(p.name == "meta.json" for p in opened)
    assert not (datasets / "out.wiz").exists() and not (datasets / "list.txt").exists()


def test_static_su_input_reads_only_the_first_header(datasets, request):
    text = "in file=a.su select=list(fldr, 2)\nsort keys=fldr,offset\nlist keys=tstat"
    with pytest.raises(JobError, match="unknown attribute"):
        flow_of(text, datasets).validate()          # tstat is all zero: not kept
    full = flow_of(text.rsplit("\n", 1)[0], datasets).validate()[-1]
    opened = request.getfixturevalue("no_samples")
    static = flow_of(text, datasets).validate(static=True)[-1]   # superset: tstat known
    assert any(p.suffix == ".su" for p in opened)
    assert (static.nt, static.dt, static.t0, static.vectors, static.sort_keys) == (
        full.nt, full.dt, full.t0, full.vectors, full.sort_keys)
    assert set(full.attributes) < set(static.attributes)
    assert {k: static.attributes[k] for k in full.attributes} == full.attributes


def test_static_merge_skips_the_match_check(datasets, request):
    text = "in file=a.wiz merge=vec(c.wiz, TRACE, C)\nout file=o.wiz"
    with pytest.raises(JobError, match="match keys differ at trace 0"):
        flow_of(text, datasets).validate()
    request.getfixturevalue("no_samples")
    info = flow_of(text, datasets).validate(static=True)[-1]
    assert list(info.vectors) == ["TRACE", "C"]
    for bad, msg in [("vec(c.wiz, NOPE, C)", "has no vector NOPE"),
                     ("vec(a.su, TRACE, C)", None),
                     ("vec(missing.wiz, TRACE, C)", "does not exist")]:
        t = f"in file=a.wiz merge={bad}"
        if msg is None:
            flow_of(t, datasets).validate(static=True)       # an SU merge source is fine
        else:
            with pytest.raises(JobError, match=msg):
                flow_of(t, datasets).validate(static=True)


class Peek(Module):
    """Records the static flag it was validated with (test only)."""
    name = "peek"
    seen = []

    def validate(self, info):
        type(self).seen.append(self.static)
        return info.replace()


def test_modules_see_the_static_flag(datasets):
    Peek.seen.clear()
    text = "in file=a.wiz\npeek"
    flow_of(text, datasets, Peek).validate(static=True)
    flow_of(text, datasets, Peek).validate()
    assert Peek.seen == [True, False]


def test_fused_parts_see_the_static_flag(datasets):
    flow = flow_of("in file=a.wiz\nsort keys=offset", datasets)
    flow.validate(static=True)
    assert flow.steps[0].parts[0].static and flow.steps[0].parts[1].static


# ----------------------------------------------------------------------------
# stopping at a line
# ----------------------------------------------------------------------------
JOB = """\
# a job being edited
in         file=a.wiz

attributes add name=x
    expr=offset*2
# next
traces     compute name=Y expr=TRACE*2
sort       keys=nope
"""


def test_stream_at_each_kind_of_line(datasets, request):
    request.getfixturevalue("no_samples")
    flow = flow_of(JOB, datasets)
    with pytest.raises(JobError, match="unknown attribute"):
        flow.validate(static=True)
    assert flow.stream_at(1) is None                # comment above the source
    assert flow.stream_at(2) is None                # the source line
    for line in (3, 4, 5):                          # blank before, module line, continuation
        info = flow.stream_at(line)
        assert isinstance(info, StreamInfo)
        assert "offset" in info.attributes and "x" not in info.attributes
    for line in (6, 7):                             # comment before, module line
        info = flow.stream_at(line)
        assert "x" in info.attributes and list(info.vectors) == ["TRACE"]
    info = flow.stream_at(8)                        # the broken module is not validated
    assert list(info.vectors) == ["TRACE", "Y"]
    with pytest.raises(JobError, match="unknown attribute"):
        flow.stream_at(9)                           # past the end: everything is validated


def test_stream_at_past_the_end_and_validate_until_line(datasets):
    flow = flow_of(JOB.replace("keys=nope", "keys=x"), datasets)
    end = flow.stream_at(100)
    assert end.sort_keys == ["x"] and end.grouped
    infos = flow.validate(static=True, until_line=7)
    assert len(infos) == 2 and flow.stream is infos[-1]
    assert flow.validate(static=True)[-1] == end    # a full validation afterwards still works
    assert flow.stream == end


def test_stream_at_keeps_fusion_inside_the_prefix(datasets):
    flow = flow_of("in file=a.wiz\nsort keys=offset\nlist keys=fldr", datasets)
    assert flow.stream_at(2).sort_keys == ["fldr", "offset"]   # in alone: dataset order
    assert flow.stream_at(3).sort_keys == ["offset"]           # in + sort, fused
    assert flow.steps[0].name == "in+sort"


def test_stream_at_needs_job_positions(datasets):
    from wiz.modules.io import In
    flow = Flow([In(file=datasets / "a.wiz")])
    with pytest.raises(WizError, match="not read from a job file"):
        flow.stream_at(1)
