import json
from pathlib import Path

import numpy as np
import pytest

from wiz import WizError
from wiz.cli import main
from wiz.expr import Expr
from wiz.job import build_flow, load_job, parse_job
from wiz.runtime import (Gather, JobError, Module, Param, StreamInfo,
                         register_module)

DEMO = """\
# demo.job
in         file=marm.wiz select=range(tracf, 1, 120, 10)
sort       keys=fldr,offset
attributes add name=wb_twt units=ms expr="1000*sqrt((2*450)**2 + offset**2)/1500"
qcamp      from=wb_twt to=wb_twt+400 out=rms_wb
list       keys=fldr,offset,wb_twt,rms_wb every=24
out        file=marm_qc.wiz
"""


# ----------------------------------------------------------------------------
# test-only modules, named like the real ones but kept out of the global registry
# ----------------------------------------------------------------------------
class In(Module):
    """Synthetic input: 3 shots x 8 traces, in disk order."""
    name = "in"
    is_source = True
    trace_behavior = "generating"
    params = (Param("file", "path", required=True), Param("select", "selector"))

    def validate(self, info):
        return StreamInfo(nt=400, dt=4.0, t0=0.0, sort_keys=None, grouped=False,
                          attributes={"fldr": {"type": "i32"}, "tracf": {"type": "i32"},
                                      "offset": {"type": "f32", "units": "m"}})

    def generate(self):
        for k in range(3):
            n = 8
            hdr = {"fldr": np.full(n, k + 1, np.int32),
                   "tracf": np.arange(1, n + 1, dtype=np.int32),
                   "offset": (np.arange(n, dtype=np.float32)[::-1] * 100)}
            yield Gather(None, hdr, np.ones((n, 400), np.float32))


class Sort(Module):
    name = "sort"
    trace_behavior = "barrier"
    params = (Param("keys", "keys", required=True),)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.buf = []

    def validate(self, info):
        self.require_attributes(info, self.values["keys"], param="keys")
        return info.replace(sort_keys=self.values["keys"], grouped=True)

    def process(self, gather):
        self.buf.append(gather)
        return ()

    def finish(self):
        keys = self.values["keys"]
        hdr = {k: np.concatenate([g.headers[k] for g in self.buf]) for k in self.buf[0].headers}
        data = np.concatenate([g.vectors["TRACE"] for g in self.buf])
        order = np.lexsort([hdr[k] for k in reversed(keys)])
        hdr = {k: v[order] for k, v in hdr.items()}
        data = data[order]
        first = hdr[keys[0]]
        bounds = np.flatnonzero(np.diff(first)) + 1
        for idx in np.split(np.arange(len(first)), bounds):
            yield Gather((first[idx[0]].item(),), {k: v[idx] for k, v in hdr.items()}, data[idx])


class Attributes(Module):
    name = "attributes"
    actions = ("add", "delete")
    params = (
        Param("name", "str", required=True, actions=("add",)),
        Param("units", "str", actions=("add",)),
        Param("expr", "expr", required=True, actions=("add",)),
        Param("names", "keys", required=True, actions=("delete",)),
    )

    def validate(self, info):
        out = info.replace()
        if self.action == "add":
            spec = {"type": "f32"}
            if self.values["units"]:
                spec["units"] = self.values["units"]
            out.attributes[self.values["name"]] = spec
        else:
            self.require_attributes(info, self.values["names"], param="names")
            for n in self.values["names"]:
                del out.attributes[n]
        return out

    def process(self, g):
        if self.action == "add":
            g.headers[self.values["name"]] = self.values["expr"].evaluate(
                g.headers, g.ntr).astype(np.float32)
        else:
            for n in self.values["names"]:
                del g.headers[n]
        yield g


class Qcamp(Module):
    name = "qcamp"
    params = (Param("from", "expr", required=True), Param("to", "expr", required=True),
              Param("out", "str", required=True))

    def validate(self, info):
        self.dt = info.dt
        out = info.replace()
        out.attributes[self.values["out"]] = {"type": "f32"}
        return out

    def process(self, g):
        t0 = self.values["from"].evaluate(g.headers, g.ntr)
        t1 = self.values["to"].evaluate(g.headers, g.ntr)
        t = np.arange(g.nt) * self.dt
        win = (t >= t0[:, None]) & (t <= t1[:, None])
        rms = np.sqrt((g.vectors["TRACE"] ** 2 * win).sum(1) / np.maximum(win.sum(1), 1))
        g.headers[self.values["out"]] = rms.astype(np.float32)
        yield g


class List(Module):
    name = "list"
    params = (Param("keys", "keys", required=True), Param("every", "int", default=1))

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rows = []

    def validate(self, info):
        self.require_attributes(info, self.values["keys"], param="keys")
        return info.replace()

    def process(self, g):
        for i in range(0, g.ntr, self.values["every"]):
            self.rows.append(tuple(g.headers[k][i].item() for k in self.values["keys"]))
        yield g


class Out(Module):
    name = "out"
    params = (Param("file", "path", required=True),)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ntr = 0

    def process(self, g):
        self.ntr += g.ntr
        yield g


MODULES = {c.name: c for c in (In, Sort, Attributes, Qcamp, List, Out)}


def build(text, path="demo.job", **kw):
    return build_flow(parse_job(text, path), path, MODULES, **kw)


def error(text, path="demo.job"):
    with pytest.raises(JobError) as ei:
        build(text, path).validate()
    return str(ei.value)


def col(line: str, sub: str) -> int:
    return line.index(sub) + 1


# ----------------------------------------------------------------------------
# the demo job
# ----------------------------------------------------------------------------
def test_demo_parses_and_validates():
    flow = build(DEMO)
    assert [m.label for m in flow.modules] == [
        "in", "sort", "attributes add", "qcamp", "list", "out"]
    src, srt, attr, qc, lst, out = flow.modules
    assert src.values["file"] == Path("marm.wiz")
    assert [str(x) for x in src.values["select"]] == ["range(tracf, 1, 120, 10)"]
    assert srt.values == {"keys": ["fldr", "offset"], "drop": None}
    assert attr.values["expr"] == Expr("1000*sqrt((2*450)**2 + offset**2)/1500")
    assert attr.values["names"] is None
    assert qc.values["to"].names == ("wb_twt",)
    assert lst.values == {"keys": ["fldr", "offset", "wb_twt", "rms_wb"], "every": 24,
                          "drop": None}

    infos = flow.validate()
    assert not infos[0].grouped and infos[1].grouped
    assert infos[1].sort_keys == ["fldr", "offset"]
    assert infos[2].attributes["wb_twt"] == {"type": "f32", "units": "ms"}
    assert list(infos[-1].attributes) == ["fldr", "tracf", "offset", "wb_twt", "rms_wb"]
    assert src.origin.line == 2 and qc.origin.line == 5


def test_demo_runs():
    flow = build(DEMO.replace("every=24", "every=4"))
    stats = flow.run(progress_interval=1e9)
    lst, out = flow.modules[4], flow.modules[5]
    assert out.ntr == 24 and stats[1].gathers_out == 3
    assert lst.rows[0][:2] == (1, 0.0)            # sorted by fldr, offset
    wb = 1000 * np.sqrt(900.0 ** 2) / 1500
    assert lst.rows[0][2] == pytest.approx(wb)
    assert lst.rows[0][3] == pytest.approx(1.0)   # rms of a window of ones


# ----------------------------------------------------------------------------
# syntax
# ----------------------------------------------------------------------------
def test_comments_blanks_and_continuation():
    text = ('\n'
            '   # only a comment\n'
            'in file=a.wiz   # trailing comment\n'
            'list keys=fldr,offset\\\n'     # backslash glued to a bare value
            '  every=2 \\   # comment after continuation\n'
            '     tag=x\n')
    steps = parse_job(text, "t.job")
    assert [s.module for s in steps] == ["in", "list"]
    assert steps[0].params["file"][0].text == "a.wiz"
    lst = steps[1]
    assert lst.params["keys"][0].text == "fldr,offset"
    assert (lst.line, lst.col) == (4, 1)
    # tokens after a continuation keep their own physical positions
    ev, tag = lst.params["every"][0], lst.params["tag"][0]
    assert (ev.key_line, ev.key_col, ev.line, ev.col) == (5, 3, 5, 9)
    assert (tag.key_line, tag.key_col, tag.line, tag.col) == (6, 6, 6, 10)


def test_quotes_and_parentheses():
    text = r'm a="x # not a comment" b="say \"hi\" \\ ok" c=f(a, g(b, c)) d="" e=(1)'
    p = parse_job(text)[0].params
    assert p["a"][0].text == "x # not a comment" and p["a"][0].quoted
    assert p["b"][0].text == r'say "hi" \ ok'
    assert p["c"][0].text == "f(a, g(b, c))" and not p["c"][0].quoted
    assert p["d"][0].text == "" and p["d"][0].quoted
    assert p["e"][0].text == "(1)"
    assert p["c"][0].col == col(text, "f(a")


def test_backslash_inside_quotes_is_literal_unless_escaping():
    p = parse_job(r'm path="C:\data\x.su"')[0].params
    assert p["path"][0].text == r"C:\data\x.su"


@pytest.mark.parametrize("line, sub, msg", [
    ("in file= x.wiz", "file", "missing value for 'file'; write file=value with no spaces"),
    ("in file=", "file", "missing value for 'file'"),
    ("in file =x.wiz", "=", "space before '=': write file=value with no spaces"),
    ("in a=1 =x", "=x", "missing parameter name before '='"),
    ("in 1x=2", "1x", "invalid parameter name '1x'"),
    ('in file=a"b"', '"', "quote inside an unquoted value; quote the whole value"),
    ('in file="a"b', 'b', "unexpected text after closing quote"),
    ('in file="abc', '"', "unterminated string"),
    ("in select=range(a, (b, 1)", "(a", "unclosed '('"),
    ("in select=a)", ")", "unbalanced ')'"),
    ("in add more x=1", "more", "unexpected word 'more'; parameters are written key=value"),
    ("in x=1 add", "add", "unexpected word 'add'"),
    ('in "quoted"', '"', "unexpected quoted string"),
    ("in x=1 \\ y=2", "\\", "unexpected '\\'"),
    ("in fi-le=x", "fi-le", "invalid parameter name 'fi-le'"),
    ("in f(x) y=1", "f(x)", "expected a name or key=value"),
    ("x=1", "x", "a statement must start with a module name"),
])
def test_syntax_errors(line, sub, msg):
    with pytest.raises(JobError) as ei:
        parse_job("# header\n" + line, "t.job")
    e = ei.value
    assert (e.line, e.col) == (2, col(line, sub)), str(e)
    assert msg in str(e)
    assert str(e).startswith(f"t.job:2:{col(line, sub)}: ")


def test_syntax_error_names_module():
    with pytest.raises(JobError, match=r"^t.job:1:4: in: missing value"):
        parse_job("in file=", "t.job")


def test_empty_job():
    assert parse_job("# nothing\n\n") == []
    with pytest.raises(WizError, match="flow is empty"):
        build("# nothing\n").validate()


# ----------------------------------------------------------------------------
# building: modules, actions, parameters
# ----------------------------------------------------------------------------
def test_unknown_parameter_with_suggestion():
    text = DEMO.replace("from=wb_twt", "form=wb_twt")
    line = text.splitlines()[4]
    msg = error(text)
    assert msg.startswith(f"demo.job:5:{col(line, 'form')}: qcamp: unknown parameter "
                          f"'form' (did you mean 'from'?)")


def test_repeated_parameter_only_if_multiple():
    line = "list keys=fldr every=2 keys=tracf"
    assert error("in file=a\n" + line) == (
        f"demo.job:2:{col(line, 'keys=tracf')}: list: parameter 'keys' given twice "
        f"(first at line 2, col 6)")
    p = parse_job("m a=1 b=2 a=3")[0].params
    assert [v.text for v in p["a"]] == ["1", "3"]


def test_unknown_module_with_suggestion():
    msg = error(DEMO.replace("sort       keys", "srot       keys"))
    assert msg == "demo.job:3:1: unknown module 'srot' (did you mean 'sort'?)"


def test_missing_required_parameter_points_at_module():
    msg = error("in file=a\n\nqcamp from=1\n    to=2")
    assert msg == "demo.job:3:1: qcamp: missing required parameter 'out'"


def test_bad_value_points_at_value():
    text = "in file=a\nlist keys=fldr every=lots"
    assert error(text).startswith(
        f"demo.job:2:{col(text.splitlines()[1], 'lots')}: list: parameter 'every': "
        f"expected an integer, got 'lots'")


def test_actions():
    base = "in file=a\n"
    assert error(base + "attributes name=x expr=1") == \
        "demo.job:2:1: attributes: missing action, expected one of add, delete"
    msg = error(base + "attributes ad name=x expr=1")
    assert msg.startswith("demo.job:2:12: attributes: unknown action 'ad' (did you mean 'add'?)")
    assert error(base + "sort byfldr keys=fldr") == \
        "demo.job:2:6: sort: unexpected word 'byfldr'; parameters are written key=value"
    line = "attributes delete names=tracf units=ms"
    assert error(base + line) == (f"demo.job:2:{col(line, 'units')}: attributes: "
                                  f"parameter 'units' is not used by 'attributes delete'")
    assert error(base + "attributes delete") == \
        "demo.job:2:1: attributes: missing required parameter 'names' for 'attributes delete'"
    flow = build(base + "attributes delete names=tracf")
    assert "tracf" not in flow.validate()[-1].attributes


def test_unsafe_expression_column_inside_value():
    for line, quoted in [('attributes add name=x expr="offset + __import__(\'os\')"', True),
                         ("attributes add name=x expr=offset+open(1)", False)]:
        text = "in file=a\n" + line
        bad = "__import__" if quoted else "open"
        msg = error(text)
        assert msg.startswith(f"demo.job:2:{col(line, bad)}: attributes: parameter 'expr': ")
        assert "unknown function" in msg or "not allowed" in msg


def test_validation_errors_point_at_job_positions():
    # qcamp before wb_twt exists: the expression check points at from='s value
    text = "in file=a\nsort keys=fldr\nqcamp from=wb_twt to=wb_twt+400 out=rms"
    line = text.splitlines()[2]
    assert error(text) == (f"demo.job:3:{col(line, 'wb_twt')}: qcamp: parameter 'from': "
                           f"unknown attribute(s) wb_twt; the input stream has: fldr, "
                           f"offset, tracf")
    # module-level require_attributes(param=...) points at the value too
    text = "in file=a\nlist keys=fldr,cdp"
    assert error(text).startswith(f"demo.job:2:{col(text.splitlines()[1], 'fldr,cdp')}: "
                                  f"list: parameter 'keys': unknown attribute(s) cdp")


def test_runtime_errors_point_at_module():
    class Boom(Out):
        def process(self, g):
            raise ValueError("kaput")

    flow = build_flow(parse_job("in file=a\n\nout\n  file=b"), "x.job", {**MODULES, "out": Boom})
    with pytest.raises(JobError, match=r"^x.job:3:1: out: failed: ValueError: kaput|"
                                       r"^x.job:3:1: out: failed on gather None"):
        flow.run(progress_interval=1e9)


def test_path_relative_to_job_directory(tmp_path):
    jobdir = tmp_path / "jobs"
    jobdir.mkdir()
    (jobdir / "x.job").write_text("in file=../data/marm.wiz\nout file=/abs/out.wiz\n")
    flow = load_job(jobdir / "x.job", MODULES)
    assert flow.modules[0].values["file"] == jobdir.resolve() / "../data/marm.wiz"
    assert flow.modules[1].values["file"] == Path("/abs/out.wiz")


def test_missing_job_file(tmp_path):
    with pytest.raises(WizError, match="cannot read job file"):
        load_job(tmp_path / "nope.job", MODULES)


# ----------------------------------------------------------------------------
# CLI (modules registered globally under tjob_* names)
# ----------------------------------------------------------------------------
for _cls in (In, Sort, Attributes, Qcamp, List, Out):
    register_module(type(f"Tjob{_cls.__name__}", (_cls,), {"name": f"tjob_{_cls.name}"}))

CLI_JOB = """\
tjob_in    file=marm.wiz
tjob_sort  keys=fldr,offset
tjob_attributes add name=wb_twt units=ms expr="1000*sqrt(900**2 + offset**2)/1500"
tjob_qcamp from=wb_twt to=wb_twt+400 out=rms_wb
tjob_out   file=out.wiz
"""


def test_cli_run_writes_log(tmp_path, capsys):
    job = tmp_path / "demo.job"
    job.write_text(CLI_JOB)
    assert main(["run", str(job)]) == 0
    err = capsys.readouterr().err
    assert "flow done" in err and "tjob_qcamp" in err
    log = (tmp_path / "demo.log").read_text()
    assert str(job.resolve()) in log and "| tjob_sort  keys=fldr,offset" in log
    assert "flow done" in log


def test_cli_dry_run(tmp_path, capsys):
    job = tmp_path / "demo.job"
    job.write_text(CLI_JOB)
    assert main(["run", str(job), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"{job}: 5 steps, valid" in out
    assert "[1] tjob_in file=" in out and "(line 1)" in out
    assert "[2] tjob_sort keys=fldr,offset  — barrier  (line 2)" in out
    # blanks inside parentheses need no quotes, so the value is written back bare
    assert ('[3] tjob_attributes add name=wb_twt units=ms '
            'expr=1000*sqrt(900**2 + offset**2)/1500  — 1:1') in out
    assert "    vectors: TRACE" in out
    assert "sort unknown  grouped no" in out
    assert "sort fldr,offset  grouped yes" in out
    assert "+wb_twt(f32)" in out and "+rms_wb(f32)" in out
    assert "nt 400  dt 4 ms  t0 0 ms" in out
    assert not (tmp_path / "demo.log").exists()


def test_cli_job_error_shows_caret(tmp_path, capsys):
    job = tmp_path / "bad.job"
    job.write_text("tjob_in file=a\ntjob_qcamp form=1 to=2 out=x\n")
    assert main(["run", str(job)]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[0].startswith(f"{job}:2:12: tjob_qcamp: unknown parameter 'form' "
                             f"(did you mean 'from'?)")
    assert err[1] == "    tjob_qcamp form=1 to=2 out=x"
    assert err[2] == "    " + " " * 11 + "^"


def test_cli_modules(capsys):
    assert main(["modules"]) == 0
    out = capsys.readouterr().out
    assert any(l.startswith("tjob_attributes") and "add|delete" in l for l in out.splitlines())
    assert main(["modules", "tjob_attributes"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["name"] == "tjob_attributes" and d["actions"] == ["add", "delete"]
    assert {p["name"]: p["actions"] for p in d["params"]}["names"] == ["delete"]
    assert main(["modules", "tjob_attribute"]) == 1
    assert "did you mean 'tjob_attributes'" in capsys.readouterr().err


# ----------------------------------------------------------------------------
# environment variables
# ----------------------------------------------------------------------------
def test_env_expansion():
    env = {"DATA": "/data/marm.wiz", "N": "3", "SP": "a b"}
    steps = parse_job('in file=$DATA select=list(fldr, ${N}, 4)  # $UNDEFINED in a comment\n'
                      'out file="$SP/x$$.wiz" tag=${N}0\n', "t.job", env)
    assert steps[0].params["file"][0].text == "/data/marm.wiz"
    assert steps[0].params["select"][0].text == "list(fldr, 3, 4)"
    assert steps[1].params["file"][0].text == "a b/x$.wiz"
    assert steps[1].params["tag"][0].text == "30"


def test_env_expansion_keeps_file_columns():
    env = {"LONG": "/a/very/long/path/to/data.wiz"}
    line = "in file=$LONG every=x y=1"
    with pytest.raises(JobError) as ei:
        parse_job("in file=$LONG bad = 1", "t.job", env)
    assert ei.value.col == len("in file=$LONG bad ") + 1        # the '=' in the file
    steps = parse_job(line, "t.job", env)
    assert steps[0].params["every"][0].key_col == line.index("every") + 1
    assert steps[0].params["file"][0].col == line.index("$LONG") + 1


@pytest.mark.parametrize("line, col, msg", [
    ("in file=$NOPE", 9, "environment variable 'NOPE' is not defined"),
    ("in file=${NOPE}/x", 9, "environment variable 'NOPE' is not defined"),
    ("in file=${DATA", 9, "unterminated '${'"),
    ("in file=$1", 9, "invalid variable reference '$1'"),
    ("in file=${1x}", 9, "invalid variable reference '${1x}'"),
])
def test_env_expansion_errors(line, col, msg):
    with pytest.raises(JobError) as ei:
        parse_job(line, "t.job", {"DATA": "d"})
    assert (ei.value.line, ei.value.col) == (1, col)
    assert msg in str(ei.value)


def test_env_expansion_from_os_environ(tmp_path, monkeypatch):
    monkeypatch.setenv("WIZ_JOB_DIR", str(tmp_path / "sub"))
    job = tmp_path / "x.job"
    job.write_text("in file=$WIZ_JOB_DIR/a.wiz\nout file=${WIZ_JOB_DIR}/b.wiz\n")
    flow = load_job(job, MODULES)
    assert flow.modules[0].values["file"] == tmp_path / "sub" / "a.wiz"
    monkeypatch.delenv("WIZ_JOB_DIR")
    with pytest.raises(JobError, match="x.job:1:9: environment variable 'WIZ_JOB_DIR'"):
        load_job(job, MODULES)


def test_readme_module_reference_is_current():
    """README's module reference must match `wiz modules --markdown`."""
    from pathlib import Path

    import wiz.modules  # noqa: F401
    from wiz.cli import module_reference
    from wiz.runtime import list_modules

    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    section = readme.split("<!-- modules:begin -->\n")[1].split("<!-- modules:end -->")[0]
    builtin = [c for c in list_modules() if c.__module__.startswith("wiz.modules.")]
    assert section == module_reference(builtin), \
        "README module reference is stale: regenerate with `wiz modules --markdown`"


# ----------------------------------------------------------------------------
# multi-line modules and table parameters
# ----------------------------------------------------------------------------
class Gain(Module):
    """Time-varying scale, linearly interpolated between rows (test only)."""
    name = "gain"
    params = (
        Param("time", "float", required=True, table="gain", help="ms"),
        Param("scale", "float", required=True, table="gain"),
        Param("taper", "float", default=0.0, table="gain"),
        Param("mode", "str", default="linear", choices=("linear", "step")),
    )

    def validate(self, info):
        self.times = info.t0 + info.dt * np.arange(info.nt)
        return info.replace()

    def process(self, g):
        g.vectors["TRACE"] = g.vectors["TRACE"] * np.interp(
            self.times, self.values["time"], self.values["scale"]).astype(np.float32)
        yield g


class Grab(Module):
    name = "grab"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gathers = []

    def process(self, g):
        self.gathers.append(g)
        yield g


BLOCK_MODULES = {**MODULES, "gain": Gain, "grab": Grab}


def build_blocks(text, path="demo.job"):
    return build_flow(parse_job(text, path), path, BLOCK_MODULES)


def block_error(text):
    with pytest.raises(JobError) as ei:
        build_blocks(text).validate()
    return str(ei.value)


def test_indented_lines_continue_the_module():
    text = ("in file=a.wiz\n"
            "attributes add\n"
            "    name=wb_twt   # a comment inside the block\n"
            "\n"
            "    # a comment line inside the block\n"
            "\tunits=ms\n"
            '    expr="1000*sqrt(900**2 + offset**2)/1500"\n'
            "list keys=fldr\n"
            "  every=2\n")
    steps = parse_job(text, "t.job")
    assert [(s.module, s.line, s.action) for s in steps] == [
        ("in", 1, None), ("attributes", 2, "add"), ("list", 8, None)]
    attr = steps[1].params
    assert (attr["name"][0].line, attr["name"][0].row) == (3, 1)
    assert (attr["units"][0].key_line, attr["units"][0].key_col, attr["units"][0].row) \
        == (6, 2, 2)
    assert attr["expr"][0].row == 3
    # the same module written on one line configures identically
    one_line = build_blocks('in file=a.wiz\nattributes add name=wb_twt units=ms '
                            'expr="1000*sqrt(900**2 + offset**2)/1500"\n'
                            'list keys=fldr every=2')
    block = build_blocks(text, "t.job")
    assert [m.values for m in block.modules] == [m.values for m in one_line.modules]


def test_action_on_its_own_line_and_continuation_inside_a_block():
    text = "attributes\n    add\n    name=x \\\n  units=ms\n    expr=1"
    st = parse_job(text)[0]
    assert st.action == "add" and st.action_pos == (2, 5)
    assert st.params["name"][0].row == st.params["units"][0].row == 2   # '\' keeps the row
    assert st.params["expr"][0].row == 3


def test_indentation_errors():
    with pytest.raises(JobError, match=r"^t.job:2:3: indented line with no module above "
                                       r"it; a module starts at column 1$"):
        parse_job("# header\n  in file=a\n", "t.job")
    # a module accidentally indented is reported with a hint
    msg = block_error("in file=a\n    sort keys=fldr")
    assert msg == ("demo.job:2:5: in: unexpected word 'sort'; parameters are written "
                   "key=value (indented lines continue 'in' from line 1; start a new "
                   "module at column 1)")


def test_table_one_row_per_line():
    text = ("in file=a\n"
            "gain mode=linear\n"
            "    time=0     scale=1\n"
            "    time=1000  scale=3 taper=50   # rows may set optional columns\n"
            "    time=1596  scale=5\n"
            "grab\n")
    flow = build_blocks(text)
    gain = flow.modules[1]
    assert gain.values["time"] == [0.0, 1000.0, 1596.0]
    assert gain.values["scale"] == [1.0, 3.0, 5.0]
    assert gain.values["taper"] == [0.0, 50.0, 0.0]          # default in rows without it
    assert gain.values["mode"] == "linear"
    flow.run(progress_interval=1e9)
    trace = flow.modules[2].gathers[0].vectors["TRACE"][0]
    np.testing.assert_allclose(trace[[0, 125, 250, 399]], [1, 2, 3, 5], rtol=1e-6)
    # the first row may share the module's line
    flow = build_blocks("in file=a\ngain time=0 scale=1\n     time=100 scale=2")
    assert flow.modules[1].values["time"] == [0.0, 100.0]


def test_table_row_errors():
    head = "in file=a\ngain\n    time=0 scale=1\n"
    line = "    time=500 taper=10"
    assert block_error(head + line) == (
        f"demo.job:4:{col(line, 'time')}: gain: missing 'scale' in this row of table "
        f"'gain' (time, scale, taper; one row per line)")
    line = "    time=500 scale=2 time=600 scale=3"
    assert block_error(head + line) == (
        f"demo.job:4:{col(line, 'time=600')}: gain: parameter 'time' given twice in one "
        f"row of table 'gain' (first at col 5); write one row per line")
    # a bad value is located in its own row
    line = "    time=500 scale=lots"
    assert block_error(head + line + "\n    time=900 scale=1") == (
        f"demo.job:4:{col(line, 'lots')}: gain: parameter 'scale': expected a number, "
        f"got 'lots'")
    # no rows at all: a required column is missing
    assert block_error("in file=a\ngain mode=step") == (
        "demo.job:2:1: gain: missing required parameter 'time'")


def test_table_from_python():
    g = Gain(time=[0, 500], scale=[1, 2])
    assert g.values["taper"] == [0.0, 0.0]
    assert Gain(time=0, scale=4).values["scale"] == [4.0]
    assert Gain(time=[0, 500], scale=[1, 2], taper=[None, 9]).values["taper"] == [0.0, 9.0]
    with pytest.raises(WizError, match=r"gain: parameter 'scale': 3 values for 2 rows of "
                                       r"table 'gain' \(time, scale, taper\)"):
        Gain(time=[0, 500], scale=[1, 2, 3])
    with pytest.raises(WizError, match="cannot also be multiple"):
        Param("x", "float", table="t", multiple=True)
    d = Gain.describe()
    assert {p["name"]: p["table"] for p in d["params"]} == {
        "time": "gain", "scale": "gain", "taper": "gain", "mode": None, "drop": None}


def test_job_line_round_trips_tables_and_repeats():
    flow = build_blocks("in file=a\ngain mode=step\n    time=0 scale=1\n"
                        "    time=500 scale=2 taper=5")
    gain = flow.modules[1]
    assert gain.job_line() == ("gain mode=step\n"
                               "    time=0.0 scale=1.0 taper=0.0\n"
                               "    time=500.0 scale=2.0 taper=5.0")
    again = build_blocks("in file=a\n" + gain.job_line()).modules[1]
    assert again.values == gain.values

    class Multi(Module):
        name = "multi"
        params = (Param("merge", "str", multiple=True),)

    m = Multi(merge=["vec(a.wiz, TRACE, A)", "vec(b.wiz, TRACE, B)"])
    assert m.job_line() == "multi merge=vec(a.wiz, TRACE, A) merge=vec(b.wiz, TRACE, B)"
    st = parse_job(m.job_line())[0]
    assert [v.text for v in st.params["merge"]] == m.values["merge"]


register_module(type("TjobGain", (Gain,), {"name": "tjob_gain"}))


def test_cli_dry_run_shows_table_rows(tmp_path, capsys):
    job = tmp_path / "gain.job"
    job.write_text("tjob_in file=a\ntjob_gain\n    time=0 scale=1\n    time=800 scale=2\n")
    assert main(["run", str(job), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert ("[2] tjob_gain mode=linear  — 1:1  (line 2)\n"
            "        time=0.0 scale=1.0 taper=0.0\n"
            "        time=800.0 scale=2.0 taper=0.0\n") in out
    from wiz.cli import module_reference
    assert "(table `gain`: one row per line)" in module_reference([Gain])


def test_module_table_wraps_help_under_the_third_column():
    from wiz.cli import module_table

    class Short(Module):
        """Short help."""
        name = "short"
        _source = "builtin"

    class Wordy(Module):
        """A rather long help text that has to be wrapped over several lines of the listing."""
        name = "a_long_module_name"
        _source = "builtin"
        actions = ("add", "delete")

        def behavior(self):
            return "1:1"

    lines = module_table([Short, Wordy], width=80).splitlines()
    indent = len("a_long_module_name  builtin  ")
    assert lines[0] == "short               builtin  1:1"
    assert lines[1] == " " * indent + "Short help."
    assert lines[2] == "a_long_module_name  builtin  1:1*  add|delete"
    help_lines = lines[3:-2]
    assert len(help_lines) > 1 and all(len(l) <= 80 for l in help_lines)
    assert all(l.startswith(" " * indent) and l[indent] != " " for l in help_lines)
    assert " ".join(l.strip() for l in help_lines) == Wordy.__doc__
    assert lines[-2:] == ["", "* behavior depends on parameters (see: wiz modules NAME)"]
    # not a terminal: one line per module, help last (greppable), no footnote
    flat = module_table([Short, Wordy]).splitlines()
    assert len(flat) == 2
    assert flat[0].split()[:3] == ["short", "builtin", "1:1"] and flat[0].endswith("Short help.")
    assert flat[1].startswith("a_long_module_name  builtin  1:1 (param-dependent)  add|delete  ")
    assert flat[1].endswith(Wordy.__doc__)
    assert flat[0].index("Short help.") == flat[1].index(Wordy.__doc__)   # help column aligned
    # a very narrow terminal still gives the help 40 columns
    assert all(len(l) <= indent + 40 for l in module_table([Wordy], width=20).splitlines())
