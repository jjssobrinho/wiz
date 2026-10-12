"""Static validation (no samples, no header comparisons) and stopping at a job line."""
import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.job import build_flow, parse_job
from wiz.runtime import Flow, JobError, Module, StreamInfo, list_modules, load_modules
from wiz.su import wiz2su

from test_io import make_wiz       # 6 shots x 20 traces, sorted fldr,offset


def modules(*extra):
    load_modules()
    return {**{c.name: c for c in list_modules()}, **{c.name: c for c in extra}}


def flow_of(text, base, *extra) -> Flow:
    return build_flow(parse_job(text, str(base / "t.job"), {}), str(base / "t.job"),
                      modules(*extra), base_dir=base)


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


# ----------------------------------------------------------------------------
# provenance, validation warnings, header checks
# ----------------------------------------------------------------------------
def test_origins_record_where_names_entered(datasets):
    text = ("in file=a.wiz merge=vec(b.wiz, TRACE, B)\n"
            "attributes add name=x value=1\n"
            "attributes rename from=offset to=off\n"
            "traces compute name=Y expr=TRACE*2\n"
            "traces rename from=Y to=Z drop=B\n"
            "qcamp from=0 to=10 out=rms vector=Z\n"
            "attributes add name=x value=2 overwrite=true\n")
    infos = flow_of(text, datasets).validate(static=True)
    path = str(datasets / "t.job")
    end = infos[-1].origins
    assert end["fldr"] == end["TRACE"] == {"file": str(datasets / "a.wiz")}
    assert "B" not in end and "Y" not in end and "offset" not in end
    assert end["off"] == {"module": "attributes rename", "path": path, "line": 3}
    assert end["Z"] == {"module": "traces rename", "path": path, "line": 5}
    assert end["rms"] == {"module": "qcamp", "path": path, "line": 6}
    assert end["x"] == {"module": "attributes add", "path": path, "line": 7}   # overwritten
    assert infos[0].origins["B"] == {"file": str(datasets / "b.wiz")}
    assert set(end) == set(infos[-1].attributes) | set(infos[-1].vectors)


def test_warnings_are_located(datasets):
    flow = flow_of("in file=a.wiz\ntraces compute name=Y expr=TRACE*2\nout file=o.su",
                   datasets)
    flow.validate(static=True)
    assert [(w.line, w.col, w.span.end_col) for w in flow.warnings] == [(3, 1, 4), (3, 1, 4)]
    assert "leaving out: Y" in flow.warnings[0].msg
    assert str(flow.warnings[1]).startswith(f"{datasets / 't.job'}:3:1: out: attributes not")
    flow.validate()
    assert len(flow.warnings) == 2                       # reset, not accumulated


def test_empty_selection_needs_header_checks(datasets, request):
    from wiz.modules import io as io_mod
    opened = request.getfixturevalue("no_samples")
    text = "in file=a.wiz select=list(fldr, 99)"
    flow = flow_of(text, datasets)
    flow.validate(static=True)
    assert flow.warnings == []                           # plain static: no header read
    flow.validate(static=True, header_checks=True)
    (w,) = flow.warnings
    assert "matches none of the 120 traces of a.wiz" in w.msg
    assert (w.line, w.col, w.span.end_col) == (1, 22, 36)
    io_mod._COLUMN_CACHE.clear()
    flow.validate(static=True, header_checks=True)
    assert len(io_mod._COLUMN_CACHE) == 1                # cached by path, mtime and size
    flow.validate(static=True, header_checks=True)
    assert len(io_mod._COLUMN_CACHE) == 1
    flow = flow_of("in file=a.su select=list(fldr, 99)", datasets)
    flow.validate(static=True, header_checks=True)
    assert flow.warnings == []                           # SU headers sit between samples
    assert not any(p.parent.name == "vectors" for p in opened)


def test_dry_run_prints_warnings(datasets, capsys):
    from wiz.cli import main
    (datasets / "w.job").write_text("in file=a.wiz\nout file=o.su\n")
    assert main(["run", "--dry-run", str(datasets / "w.job")]) == 0
    assert "warning: " in capsys.readouterr().out
