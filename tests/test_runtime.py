import io
import json
import logging
import os
import re
import shutil
import sys

import numpy as np
import pytest

from wiz import WizError
from wiz.runtime import (Flow, Gather, Module, Param, StreamInfo, get_module,
                         list_modules, register_module)


# ----------------------------------------------------------------------------
# test-only modules
# ----------------------------------------------------------------------------
@register_module
class Synth(Module):
    """Synthetic gathers: data[i, j] = gather number + 1, for testing."""
    name = "test_synth"
    is_source = True
    trace_behavior = "generating"
    params = (
        Param("ngathers", "int", default=4, help="number of gathers"),
        Param("ntr", "int", default=10, help="traces per gather"),
        Param("nt", "int", default=50, help="samples per trace"),
        Param("grouped", "bool", default=True, help="real gathers or arbitrary chunks"),
    )

    def __init__(self, **values):
        super().__init__(**values)
        self.generated = 0

    def validate(self, info):
        attrs = {"fldr": {"type": "i32"}, "offset": {"type": "f32", "units": "m"}}
        return StreamInfo(nt=self.values["nt"], dt=4.0, t0=0.0, attributes=attrs,
                          sort_keys=["fldr", "offset"], grouped=self.values["grouped"])

    def generate(self):
        v = self.values
        for k in range(v["ngathers"]):
            self.generated += 1
            n = v["ntr"]
            hdr = {"fldr": np.full(n, k + 1, np.int32),
                   "offset": np.arange(n, dtype=np.float32) * 25}
            yield Gather((k + 1,) if v["grouped"] else None, hdr,
                         np.full((n, v["nt"]), k + 1, np.float32))


@register_module
class Scale(Module):
    """Multiply samples by a factor, optionally also by header attributes."""
    name = "test_scale"
    params = (
        Param("factor", "float", required=True, help="multiplier"),
        Param("by", "keys", help="attributes to also multiply by"),
    )

    def validate(self, info):
        if self.values["by"]:
            self.require_attributes(info, self.values["by"])
        return info.replace()

    def process(self, gather):
        gather.vectors["TRACE"] *= np.float32(self.values["factor"])
        for k in self.values["by"] or ():
            gather.vectors["TRACE"] *= gather.headers[k][:, None].astype(np.float32)
        yield gather


class Pairs(Scale):
    """Buffers gathers and emits them two at a time; the last odd one in finish()."""
    trace_behavior = "barrier"

    def __init__(self, **values):
        super().__init__(**values)
        self.buf = []

    def process(self, gather):
        self.buf.append(gather)
        if len(self.buf) == 2:
            yield from self.buf
            self.buf = []

    def finish(self):
        yield from self.buf
        self.buf = []


class NeedsGathers(Scale):
    requires_gathers = True


class Collect(Scale):
    def __init__(self, **values):
        super().__init__(**values)
        self.got = []

    def process(self, gather):
        self.got.append(gather)
        yield gather


def run_quiet(flow, **kw):
    return flow.run(progress_interval=1e9, **kw)


# ----------------------------------------------------------------------------
# Gather / StreamInfo
# ----------------------------------------------------------------------------
def test_gather_validation_and_subset():
    g = Gather((1,), {"offset": np.arange(5.0)}, np.zeros((5, 3), np.float32))
    assert g.ntr == 5 and g.nt == 3
    s = g.subset([4, 0])
    assert s.ntr == 2 and list(s.headers["offset"]) == [4.0, 0.0] and s.key == (1,)
    assert g.subset(g.headers["offset"] > 2).ntr == 2
    assert g.subset(3).ntr == 1
    with pytest.raises(WizError, match="'offset'.*expected \\(4,\\)"):
        Gather(None, {"offset": np.arange(5.0)}, np.zeros((4, 3), np.float32))
    with pytest.raises(WizError, match="float32"):
        Gather(None, {}, np.zeros((4, 3)))


def test_streaminfo_replace_does_not_share():
    a = StreamInfo(nt=10, dt=2.0, t0=0.0, attributes={"x": {"type": "f32"}}, sort_keys=["x"])
    b = a.replace(grouped=True)
    b.attributes["y"] = {"type": "i32"}
    b.sort_keys.append("y")
    assert "y" not in a.attributes and a.sort_keys == ["x"] and not a.grouped
    assert a.missing(["x", "-y", "z"]) == ["-y", "z"]


# ----------------------------------------------------------------------------
# params / describe / registry
# ----------------------------------------------------------------------------
def test_configure_converts_and_defaults():
    m = Synth(ngathers="7", grouped="no")
    assert m.values == {"ngathers": 7, "ntr": 10, "nt": 50, "grouped": False, "drop": None}
    assert Scale(factor=2, by="fldr, -offset").values == {"factor": 2.0, "drop": None,
                                                          "by": ["fldr", "-offset"]}


@pytest.mark.parametrize("kwargs, msg", [
    ({}, "test_scale: missing required parameter 'factor'"),
    ({"factor": "abc"}, "test_scale: parameter 'factor': expected a number"),
    ({"factor": True}, "parameter 'factor': expected a number"),
    ({"factor": 1, "by": "fldr,1x"}, "'1x' is not a valid attribute name"),
    ({"factor": 1, "by": "fldr,fldr"}, "listed more than once: fldr"),
    ({"factr": 1}, "unknown parameter 'factr' \\(did you mean 'factor'\\?\\)"),
])
def test_configure_errors(kwargs, msg):
    with pytest.raises(WizError, match=msg):
        Scale(**kwargs)


def test_param_types():
    e = Param("e", "expr").convert("offset / 2 + 1")
    assert e.source == "offset / 2 + 1" and e.names == ("offset",)
    with pytest.raises(WizError, match="invalid syntax"):
        Param("e", "expr").convert("offset +", "m")
    with pytest.raises(WizError, match="not one of"):
        Param("mode", "str", choices=("a", "b")).convert("c", "m")
    with pytest.raises(WizError, match="expected an integer"):
        Param("n", "int").convert(2.5, "m")
    with pytest.raises(WizError, match="unknown type"):
        Param("x", "list")


def test_describe_is_json_serializable():
    d = Scale.describe()
    assert json.loads(json.dumps(d)) == d
    assert d["name"] == "test_scale" and d["trace_behavior"] == "1:1"
    assert d["requires_gathers"] is False and d["is_source"] is False
    assert d["help"].startswith("Multiply samples")
    assert d["actions"] == []
    assert d["params"][0] == {"name": "factor", "type": "float", "default": None,
                              "required": True, "choices": None, "units": None,
                              "help": "multiplier", "actions": None, "multiple": False,
                              "table": None, "allow_none": False, "suffix": False,
                              "common": False, "refers": None, "functions": None}
    assert d["action_params"] == {}
    assert d["params"][-1]["name"] == "drop" and d["params"][-1]["common"] is True
    assert d["params"][-1]["type"] == "vectors"


def test_registry():
    assert get_module("test_scale") is Scale
    assert Synth in list_modules()
    with pytest.raises(WizError, match="did you mean 'test_scale'"):
        get_module("test_scal")
    with pytest.raises(WizError, match="already registered"):
        register_module(type("Other", (Module,), {"name": "test_scale"}))
    with pytest.raises(WizError, match="trace_behavior"):
        register_module(type("Bad", (Module,), {"name": "bad", "trace_behavior": "2:1"}))


# ----------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------
def test_validate_returns_stream_infos():
    infos = Flow([Synth(nt=20), Scale(factor=2)]).validate()
    assert len(infos) == 2
    assert infos[1].nt == 20 and infos[1].grouped and infos[1].sort_keys == ["fldr", "offset"]


def test_validation_fails_before_any_data_moves():
    src = Synth()
    flow = Flow([src, Scale(factor=2), Scale(factor=1, by="wb_twt")])
    with pytest.raises(WizError, match=r"step 3 \(test_scale\): unknown attribute\(s\) "
                                       r"wb_twt; the input stream has: fldr, offset"):
        run_quiet(flow)
    assert src.generated == 0


def test_flow_structure_errors():
    with pytest.raises(WizError, match="flow is empty"):
        Flow().validate()
    with pytest.raises(WizError, match="must start with a source"):
        Flow([Scale(factor=1)]).validate()
    with pytest.raises(WizError, match=r"step 2 \(test_synth\): a source module can only"):
        Flow([Synth(), Synth()]).validate()


def test_requires_gathers():
    src = Synth(grouped=False)
    with pytest.raises(WizError, match=r"step 2 \(test_scale\): requires gathers.*add a sort"):
        run_quiet(Flow([src, NeedsGathers(factor=1)]))
    assert src.generated == 0
    run_quiet(Flow([Synth(grouped=True), NeedsGathers(factor=1)]))


# ----------------------------------------------------------------------------
# running
# ----------------------------------------------------------------------------
def test_counters_and_data():
    sink = Collect(factor=1)
    stats = run_quiet(Flow([Synth(ngathers=5, ntr=8), Scale(factor=3), sink]))
    assert [(s.gathers_in, s.gathers_out, s.traces_in, s.traces_out) for s in stats] == [
        (0, 5, 0, 40), (5, 5, 40, 40), (5, 5, 40, 40)]
    assert all(s.seconds >= 0 for s in stats)
    assert [g.key for g in sink.got] == [(1,), (2,), (3,), (4,), (5,)]
    assert np.all(sink.got[2].vectors["TRACE"] == 9)


def test_finish_flushes_buffered_gathers():
    pairs, sink = Pairs(factor=1), Collect(factor=1)
    stats = run_quiet(Flow([Synth(ngathers=5, ntr=3), pairs, sink]))
    assert [g.key for g in sink.got] == [(1,), (2,), (3,), (4,), (5,)]
    assert (stats[1].gathers_out, stats[2].gathers_in, stats[2].traces_out) == (5, 5, 15)
    assert pairs.buf == []


def test_bad_output_names_module():
    class Shrink(Scale):
        def process(self, gather):
            yield Gather(gather.key, {}, gather.vectors["TRACE"][:, :5].copy())

    with pytest.raises(WizError, match=r"step 2 \(test_scale\): .*nt=5.*declared nt=50"):
        run_quiet(Flow([Synth(), Shrink(factor=1)]))

    class Boom(Scale):
        def process(self, gather):
            raise ValueError("kaput")
            yield

    with pytest.raises(WizError, match=r"step 2 \(test_scale\): failed on gather \(1,\): "
                                       r"ValueError: kaput"):
        run_quiet(Flow([Synth(), Boom(factor=1)]))


def test_summary_on_stderr_and_log_file(tmp_path, capsys):
    log_path = tmp_path / "flow.log"
    Flow([Synth(ngathers=3, ntr=4), Scale(factor=2)]).run(log_path=log_path)
    err = capsys.readouterr().err
    assert "gathers in" in err and "traces out" in err and "flow done" in err
    assert "2 test_scale" in err
    text = log_path.read_text()
    assert "flow done" in text and "test_synth -> test_scale" in text
    assert not logging.getLogger("wiz.flow").handlers
    # other messages are timestamped; the summary table is not, so its header
    # lines up with its rows
    lines = text.splitlines()
    assert re.match(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d flow: ", lines[0])
    head = next(i for i, x in enumerate(lines) if "gathers in" in x)
    assert lines[head].startswith("module ")
    assert set(lines[head + 1]) == {"-"} and len(lines[head + 1]) == len(lines[head])
    assert lines[head + 2].startswith("1 test_synth ")
    assert lines[head].index("seconds") + len("seconds") == len(lines[head + 2])
    assert lines[-1].startswith("flow done in ")
    assert sum(set(x) == {"-"} for x in lines) == 1     # no external-program rows


def test_progress_is_rate_limited(capsys):
    Flow([Synth(ngathers=20), Scale(factor=1)]).run(progress_interval=0)
    assert capsys.readouterr().err.count("traces/s") == 40  # checked after every module output
    Flow([Synth(ngathers=20), Scale(factor=1)]).run(progress_interval=60)
    assert capsys.readouterr().err.count("traces/s") == 0


def test_summary_written_on_failure(capsys):
    class Boom(Scale):
        def process(self, gather):
            raise RuntimeError("x")

    with pytest.raises(WizError):
        Flow([Synth(), Boom(factor=1)]).run()
    assert "flow FAILED" in capsys.readouterr().err


# ----------------------------------------------------------------------------
# behavior()
# ----------------------------------------------------------------------------
class Moody(Scale):
    """Behavior chosen by a parameter."""
    params = Scale.params + (Param("mode", "str", default="1:1"),)

    def behavior(self):
        return self.values["mode"]


def test_behavior_defaults_to_class_attribute():
    assert Scale(factor=1).behavior() == "1:1"
    assert Synth().behavior() == "generating"
    assert not Scale.behavior_is_param_dependent()
    assert Moody.behavior_is_param_dependent()
    assert Scale.describe()["behavior_param_dependent"] is False
    assert Moody.describe()["behavior_param_dependent"] is True
    assert Moody.describe()["trace_behavior"] == "1:1"          # the class default


def test_param_dependent_behavior_in_summary(capsys):
    stats = Flow([Synth(ngathers=2), Moody(factor=1, mode="reducing")]).run(progress_interval=1e9)
    assert [s.behavior for s in stats] == ["generating", "reducing"]
    assert "2 test_scale  reducing" in capsys.readouterr().err


def test_unknown_behavior_fails_validation():
    with pytest.raises(WizError, match=r"step 2 \(test_scale\): behavior\(\) returned 'odd'"):
        Flow([Synth(), Moody(factor=1, mode="odd")]).validate()


# ----------------------------------------------------------------------------
# live progress table (stderr on a terminal)
# ----------------------------------------------------------------------------
class _Tty(io.StringIO):
    def isatty(self):
        return True


def _screen(text):
    """The terminal's final lines: applies the live table's 'n lines up, clear
    to the end' sequences to the text written."""
    lines = []
    for part in re.split(r"(\x1b\[\d+F\x1b\[J)", text):
        m = re.fullmatch(r"\x1b\[(\d+)F\x1b\[J", part)
        if m:
            assert int(m.group(1)) <= len(lines)
            del lines[len(lines) - int(m.group(1)):]
        else:
            assert "\x1b" not in part
            lines.extend(part.splitlines())
    return lines


class _Talk(Scale):
    """Logs a line per gather, between redraws of the table."""
    name = "test_talk"

    def process(self, gather):
        self.log.info("talk: gather %s", gather.key)
        yield from super().process(gather)


def test_live_table_on_terminal(monkeypatch, tmp_path):
    tty = _Tty()
    monkeypatch.setattr(sys, "stderr", tty)
    monkeypatch.setattr(shutil, "get_terminal_size", lambda *a: os.terminal_size((200, 50)))
    flow = Flow([Synth(ngathers=3), _Talk(factor=2), Pairs(factor=1)])
    flow.run(progress_interval=0.0, log_path=tmp_path / "f.log")
    out = tty.getvalue()
    # the table was drawn and redrawn while the flow ran, with the gathers so far
    assert out.count("\x1b[") > 3
    assert re.search(r"2 test_talk +1:1 +1 +1 +1 ", out)
    assert "running " in out and "traces/s" in out
    # the table under a message has the counts at that moment, not an old snapshot
    after = out.split("talk: gather (2,)\n")[1].split("\x1b")[0]
    assert re.search(r"2 test_talk +1:1 +1 +2 ", after)
    # at the end only the log messages and the summary remain, no table left over
    screen = _screen(out)
    assert screen[0].startswith("flow: ")
    assert [ln for ln in screen if ln.startswith("talk:")] == [
        "talk: gather (1,)", "talk: gather (2,)", "talk: gather (3,)"]
    assert screen[-1].startswith("flow done in")
    assert sum(ln.startswith("module ") for ln in screen) == 1
    assert not any(ln.startswith("running ") for ln in screen)
    assert not any("read" in ln and "traces/s" in ln for ln in screen)
    # the log file keeps the plain progress lines and no terminal codes
    text = (tmp_path / "f.log").read_text()
    assert "\x1b" not in text and re.search(r"read \d+ gathers / \d+ traces", text)


def test_no_live_table_off_terminal(capsys):
    Flow([Synth(ngathers=3), Scale(factor=2)]).run(progress_interval=0.0)
    err = capsys.readouterr().err
    assert "\x1b" not in err and "running " not in err
    assert re.search(r"read \d+ gathers / \d+ traces", err)


@pytest.mark.parametrize("rows", [8, 4])
def test_live_table_fits_a_short_terminal(monkeypatch, rows):
    # 7 steps: the full table (11 lines) does not fit; each drawing keeps a line
    # free and ends with the status line, and the end leaves no table behind
    tty = _Tty()
    monkeypatch.setattr(sys, "stderr", tty)
    monkeypatch.setattr(shutil, "get_terminal_size", lambda *a: os.terminal_size((200, rows)))
    flow = Flow([Synth(ngathers=3)] + [Scale(factor=2) for _ in range(6)])
    flow.run(progress_interval=0.0)
    out = tty.getvalue()
    drawn = [int(n) for n in re.findall(r"\x1b\[(\d+)F", out)]
    assert drawn and max(drawn) <= rows - 1
    frames = re.split(r"\x1b\[\d+F\x1b\[J", out)[1:]
    assert all(f.rstrip("\n").splitlines()[-1].startswith("running ") for f in frames[:-1])
    if rows == 8:
        assert "... 4 more steps (a taller terminal shows them)" in out
        assert re.search(r"3 test_scale +1:1 +1 +\d", out)    # the first steps are shown
        live = out[:out.rindex("module ")]                      # before the summary
        assert not re.search(r"7 test_scale +1:1", live)
    screen = _screen(out)
    assert screen[-1].startswith("flow done") and not any("running " in ln for ln in screen)


def test_live_table_redraws_between_progress_lines(monkeypatch, tmp_path):
    # no progress line during the run, but the live table is redrawn at
    # live_interval (here: after every gather)
    tty = _Tty()
    monkeypatch.setattr(sys, "stderr", tty)
    monkeypatch.setattr(shutil, "get_terminal_size", lambda *a: os.terminal_size((200, 50)))
    Flow([Synth(ngathers=3), Scale(factor=2)]).run(
        progress_interval=1e6, live_interval=0.0, log_path=tmp_path / "f.log")
    out = tty.getvalue()
    for k in (1, 2, 3):
        assert re.search(rf"2 test_scale +1:1 +1 +{k} +{k} ", out)
    assert not re.search(r"read \d+ gathers", (tmp_path / "f.log").read_text())
