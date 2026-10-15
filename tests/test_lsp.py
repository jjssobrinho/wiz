"""Language-server logic (wiz.lsp.analysis): completion, diagnostics, hover. No pygls needed."""
import time

import pytest

from wiz.lsp import analysis
from wiz.runtime import module as module_mod
from wiz.su import wiz2su

from test_io import make_wiz       # 6 shots x 20 traces (fldr, tracf, offset, wb_twt), TRACE
from test_job import Gain           # table parameters time, scale, taper; mode=


@pytest.fixture
def ws(tmp_path):
    """A job directory: a.wiz, b.su, a sub directory, a text file."""
    make_wiz(tmp_path / "a.wiz")
    with pytest.warns(UserWarning):
        wiz2su(tmp_path / "a.wiz", tmp_path / "b.su")
    (tmp_path / "other").mkdir()
    make_wiz(tmp_path / "other" / "c.wiz")
    (tmp_path / "other" / "d").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    return tmp_path


@pytest.fixture
def gain(monkeypatch):
    """Register the test-only `gain` module (table parameters) for this test."""
    analysis._modules()
    monkeypatch.setattr(module_mod, "_REGISTRY", {**module_mod._REGISTRY, "gain": Gain})


def at(ws, text, env=None):
    """Completion items where '|' marks the cursor."""
    line_no = text[:text.index("|")].count("\n") + 1
    line = text.split("\n")[line_no - 1]
    col = line.index("|")
    return analysis.complete(text.replace("|", ""), str(ws / "t.job"), line_no, col,
                             {} if env is None else env)


def labels(items):
    return [i.label for i in items]


def by_label(items):
    return {i.label: i for i in items}


# ----------------------------------------------------------------------------
# completion: modules, actions, keys
# ----------------------------------------------------------------------------
def test_modules_at_line_start(ws):
    items = by_label(at(ws, "in file=a.wiz\n|"))
    # required parameters as tab stops, holding the values of the first example
    assert items["in"].insert == "in file=${1:shots.wiz}" and items["in"].snippet
    assert items["traces compute"].insert == "traces compute name=${1:PRIM} expr=${2:TRACE-MODEL}"
    # the parameters of the first example (a usable line), not only the required name=
    assert items["attributes add"].insert == ("attributes add name=${1:t_direct} "
                                              "expr=${2:abs(offset)/1.5} units=${3:ms}")
    # x0/qmin/qmax/nq are required only for type=parabolic, so the example fills them in
    assert items["radon_demult"].insert == (
        "radon_demult type=${1:parabolic} x0=${2:3000} qmin=${3:-100} qmax=${4:500} "
        "nq=${5:121} cut=${6:60} taper=${7:20} out=${8:MULT}")
    assert items["sort"].insert == "sort keys=${1:fldr,offset}"
    # nothing required: the parameters of the first example
    assert items["mute"].insert == ("mute side=${1:above} time=${2:wb_twt-100} taper=${3:50} "
                                    "vectors=${4:TRACE}")
    assert "traces compute name=PRIM expr=TRACE-MODEL" in items["traces compute"].doc
    assert {"attributes delete", "attributes rename", "traces copy"} <= set(items)
    assert "attributes" not in items                  # one item per action instead
    assert items["sort"].detail.endswith("· builtin")
    assert "Sort traces by keys" in items["sort"].detail
    partial = at(ws, "in file=a.wiz\nso|rt")
    assert (partial[0].start, partial[0].end) == (0, 4)


def test_actions_after_the_module(ws):
    items = at(ws, "in file=a.wiz\nattributes |")
    assert labels(items) == ["add", "delete", "rename"]


def test_params_not_yet_used(ws):
    items = by_label(at(ws, "in file=a.wiz\nsort keys=fldr |"))
    assert set(items) == {"scope", "tmpdir", "drop"}
    assert items["scope"].insert == "scope="
    assert "default `all`" in items["scope"].doc and "`gather`" in items["scope"].doc
    items = by_label(at(ws, "in file=a.wiz select=list(fldr,1)\n    |"))
    assert "select" in items and "file" not in items            # select is repeatable
    items = by_label(at(ws, "in file=a.wiz\nqcamp out=r |"))
    assert "units ms" in items["from"].doc and items["from"].detail.startswith("expr [ms]")
    items = by_label(at(ws, "in file=a.wiz\nattributes delete |"))
    assert set(items) == {"names", "drop"}                      # params of that action only


def test_table_params_once_per_line(ws, gain):
    items = labels(at(ws, "in file=a.wiz\ngain mode=step\n    time=0 scale=1\n    |"))
    assert {"time", "scale", "taper"} <= set(items) and "mode" not in items
    items = labels(at(ws, "in file=a.wiz\ngain\n    time=0 |"))
    assert "time" not in items and {"scale", "taper", "mode"} <= set(items)


# ----------------------------------------------------------------------------
# completion: values
# ----------------------------------------------------------------------------
def test_choices_and_bools(ws):
    assert labels(at(ws, "in file=a.wiz\nsort keys=fldr scope=|")) == ["all", "gather"]
    assert labels(at(ws, "in file=a.wiz\nout file=o.wiz overwrite=|")) == ["true", "false"]


def test_vectors_follow_the_stream(ws):
    job = "in file=a.wiz\ntraces compute name=Y expr=TRACE*2\n"
    items = by_label(at(ws, job + "qcamp from=0 to=10 out=r vector=|"))
    assert set(items) == {"TRACE", "Y"}
    assert items["Y"].doc == "created on line 2 by `traces compute`"
    assert items["TRACE"].doc == "from input `a.wiz`"
    job = "in file=a.wiz\ntraces compute name=Y expr=TRACE*2 drop=TRACE\n"
    assert labels(at(ws, job + "out file=o.wiz vectors=|")) == ["Y"]
    items = at(ws, "in file=a.wiz\ntraces compute name=Y expr=TRACE*2 drop=|")
    assert set(labels(items)) == {"TRACE", "Y"}       # drop= sees the module's output
    items = at(ws, job.replace(" drop=TRACE", "") + "out file=o.wiz vectors=TRACE,|")
    assert items[0].start == len("out file=o.wiz vectors=TRACE,")


def test_attribute_names(ws):
    items = at(ws, "in file=a.wiz\nsort keys=fldr,-|")
    assert labels(items) == ["fldr", "tracf", "offset", "wb_twt"]      # wiz_id is hidden
    assert items[0].start == len("sort keys=fldr,-")
    assert by_label(items)["offset"].detail == "f32 [m]"
    items = at(ws, "in file=a.wiz\nsort keys=fl|dr,offset")     # the whole name is replaced
    assert (items[0].start, items[0].end) == (len("sort keys="), len("sort keys=fldr"))
    job = "in file=a.wiz\nattributes add name=x value=1\n"
    assert "x" in labels(at(ws, job + "attributes rename from=|"))
    assert "x" in labels(at(ws, job + "attributes add name=z file=t.txt key=|"))
    assert labels(at(ws, job + "attributes add name=|")) == []        # a new name


def test_selector(ws):
    items = by_label(at(ws, "in file=a.wiz select=|"))
    assert items["list"].insert == "list(${1:key}, ${2:values})" and items["list"].snippet
    assert items["range"].insert == "range(${1:key}, ${2:min}, ${3:max})"
    names = labels(at(ws, "in file=a.wiz select=range(|"))          # the input's attributes
    assert names == ["fldr", "tracf", "offset", "wb_twt"]
    assert labels(at(ws, "in file=a.wiz select=range(fl|")) == names
    assert labels(at(ws, "in file=a.wiz select=range(fldr, |")) == []
    assert set(labels(at(ws, 'in file=a.wiz select="list(fldr, 1); |"'))) == {"list", "range"}
    assert "tstat" in labels(at(ws, "in file=b.su select=list(|"))   # SU: every field


def test_expr(ws):
    job = "in file=a.wiz\ntraces compute name=Y expr=TRACE*2\n"
    items = by_label(at(ws, job + 'attributes add name=z expr="sqrt(off|"'))
    assert {"offset", "fldr", "TRACE", "Y", "sqrt", "where", "arctan2"} <= set(items)
    assert items["sqrt"].insert == "sqrt(${1})" and items["sqrt"].snippet
    assert items["arctan2"].detail == "function, 2 arguments"
    assert items["offset"].start == len('attributes add name=z expr="sqrt(')
    assert "offset" in labels(at(ws, job + "traces compute name=Z expr=TRACE*|"))


def test_paths_favour_datasets(ws):
    items = sorted(at(ws, "in file=|"), key=lambda i: i.sort)
    assert labels(items) == ["a.wiz", "b.su", "other/", "notes.txt"]
    assert [i.kind for i in items] == ["folder", "file", "folder", "file"]
    assert by_label(items)["a.wiz"].detail == "wiz dataset"
    items = sorted(at(ws, "in file=other/|"), key=lambda i: i.sort)
    assert labels(items) == ["c.wiz", "d/"] and items[0].insert == "other/c.wiz"
    assert labels(at(ws, "in file=a|")) == ["a.wiz"]
    items = at(ws, 'out file="$D/c|"', env={"D": str(ws / "other")})
    assert labels(items) == ["c.wiz"] and items[0].insert == "$D/c.wiz"


def test_merge_vec(ws, monkeypatch):
    items = at(ws, "in file=a.wiz merge=|")
    assert labels(items) == ["vec"] and items[0].snippet
    assert items[0].insert == "vec(${1:path}, ${2:SOURCE}, ${3:NEW})"
    # the path argument, also on an indented line with an unclosed vec(
    job = "in file=a.wiz\n    merge=vec(other/|"
    items = sorted(at(ws, job), key=lambda i: i.sort)
    assert labels(items) == ["c.wiz", "d/"]
    assert items[0].insert == "other/c.wiz" and items[0].start == len("    merge=vec(")
    assert labels(at(ws, 'in file=a.wiz merge="vec( a|"')) == ["a.wiz"]
    assert at(ws, 'in file=a.wiz merge="vec( a|"')[0].start == len('in file=a.wiz merge="vec( ')
    monkeypatch.setenv("HOME", str(ws / "other"))
    items = at(ws, "in file=a.wiz merge=vec(~/|")
    assert labels(items) == ["c.wiz", "d/"] and by_label(items)["c.wiz"].insert == "~/c.wiz"
    items = at(ws, "in file=a.wiz merge=vec($D/|", env={"D": str(ws / "other")})
    assert "c.wiz" in labels(items) and by_label(items)["c.wiz"].insert == "$D/c.wiz"
    # the source vector: the vectors of that dataset
    items = at(ws, "in file=b.su merge=vec(other/c.wiz, T|")
    assert labels(items) == ["TRACE"] and items[0].start == len("in file=b.su merge=vec(other/c.wiz, ")
    assert at(ws, "in file=a.wiz merge=vec(nope.wiz, |") == []
    assert at(ws, "in file=a.wiz merge=vec(b.su, TRACE, |") == []


def test_variables_from_env_file_and_environment(ws, monkeypatch):
    (ws / "wiz.env").write_text("DATA=/data/marm\n")
    monkeypatch.setenv("WIZ_LSP_TEST_VAR", "1")
    items = analysis.complete("in file=$", str(ws / "t.job"), 1, len("in file=$"))
    names = by_label(items)
    assert names["$DATA"].insert == "$DATA" and names["$DATA"].detail == "/data/marm"
    assert "$WIZ_LSP_TEST_VAR" in names
    assert names["$DATA"].start == len("in file=")
    items = analysis.complete("in file=${DA", str(ws / "t.job"), 1, len("in file=${DA"))
    assert by_label(items)["$DATA"].insert == "${DATA}"


def test_completion_with_errors(ws):
    broken = "in file=a.wiz\nsort keys=nope\n"          # does not validate
    assert labels(at(ws, broken + "list keys=|")) == []            # no stream: no names
    assert "every" in labels(at(ws, broken + "list keys=fldr |"))  # keys still work
    assert "in" in labels(at(ws, broken + "|"))
    assert labels(at(ws, broken + "sort scope=|")) == ["all", "gather"]
    syntax = 'in file=a.wiz\nsort "bad\n'                # does not parse
    assert "every" in labels(at(ws, syntax + "list |"))
    assert "in" in labels(at(ws, syntax + "|"))
    later = "\nsort keyz=\"oops\nnot a module ==\n"      # errors below the cursor do not matter
    assert "offset" in labels(at(ws, "in file=a.wiz\nlist keys=|" + later))
    here = by_label(at(ws, "in file=a.wiz\nattributes add name=x expr=(offset |"))
    assert "offset" in here                             # the line itself is broken
    assert at(ws, "in file=a.wiz  # a comment |") == []


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------
def diags(ws, text, env=None):
    return [(d.line, d.col, d.end_col, d.severity, d.message)
            for d in analysis.diagnostics(text, str(ws / "t.job"), {} if env is None else env)]


def test_every_error_with_its_span(ws, no_samples):
    text = ("in file=a.wiz\n"
            "sort keyz=fldr\n"
            "traces compute name=Y\n"
            "list keys=fldr every=0 foo\n")
    got = diags(ws, text)
    assert [d[:4] for d in got] == [(2, 6, 10, "error"), (3, 1, 7, "error"),
                                    (4, 24, 27, "error")]
    assert "unknown parameter 'keyz'" in got[0][4]
    assert "missing required parameter 'expr'" in got[1][4]
    assert "unexpected word 'foo'" in got[2][4]


def test_validation_error_and_warnings(ws, no_samples):
    got = diags(ws, "in file=a.wiz\nlist keys=fldr,nope\nsort keys=x")
    assert got == [(2, 11, 20, "error", "list: parameter 'keys': unknown attribute(s) nope; "
                                       "the input stream has: fldr, offset, tracf, wb_twt, "
                                       "wiz_id")]
    text = ("in file=a.wiz select=list(fldr, 99)\n"
            "traces compute name=Y expr=TRACE*2\n"
            "out file=o.su\n")
    got = diags(ws, text)
    assert [d[:4] for d in got] == [(1, 22, 36, "warning"), (3, 1, 4, "warning"),
                                    (3, 1, 4, "warning")]
    assert "selection matches none of the 120 traces" in got[0][4]
    assert "leaving out: Y" in got[1][4] and "not representable in SU" in got[2][4]
    assert diags(ws, "in file=a.wiz select=list(fldr, 2)\nout file=o.wiz") == []
    assert diags(ws, "in file=b.su select=list(fldr, 99)") == []    # SU: not checked


def test_env_file_error(ws):
    (ws / "wiz.env").write_text("A=1\nnot a pair\n")
    d = analysis.diagnostics("in file=a.wiz", str(ws / "t.job"))
    assert d[0].message.startswith("wiz.env: expected KEY=VALUE")
    assert d[0].related == [(str((ws / "wiz.env").resolve()), 2, 1, 11,
                             "expected KEY=VALUE, got 'not a pair'")]


def test_diagnostics_are_fast_and_read_no_samples(ws, no_samples):
    lines = ["in file=a.wiz select=range(fldr, 1, 3)"]
    for i in range(16):
        lines += [f"attributes add name=a{i} expr=offset*{i + 1} units=m",
                  f"traces compute name=V{i} expr=TRACE*a{i} drop=V{i - 1}" if i else
                  "traces compute name=V0 expr=TRACE*a0",
                  f"list keys=fldr,a{i} every=10 file=l{i}.txt"]
    lines.append("out file=o.wiz overwrite=true")
    text = "\n".join(lines[:49] + [lines[-1]])
    assert len(text.splitlines()) == 50
    assert diags(ws, text) == []
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        analysis.diagnostics(text, str(ws / "t.job"), {})
        best = min(best, time.perf_counter() - t)
    assert best < 0.2, f"diagnostics took {best * 1000:.0f} ms"
    assert not any(p.parent.name == "vectors" for p in no_samples)


# ----------------------------------------------------------------------------
# hover
# ----------------------------------------------------------------------------
def hover_at(ws, text):
    line_no = text[:text.index("|")].count("\n") + 1
    col = text.split("\n")[line_no - 1].index("|")
    return analysis.hover(text.replace("|", ""), str(ws / "t.job"), line_no, col, {})


def test_hover_module_and_param(ws):
    md = hover_at(ws, "in file=a.wiz\natt|ributes add name=x value=1")
    assert md.startswith("**attributes add** — Add an attribute: a constant")
    assert "- `name=` **required** — new attribute name" in md
    assert "- `type=f32` — column type" in md
    assert "`names=`" not in md and "|" not in md                   # that action's params
    assert md.endswith("```\nattributes add name=t_direct expr=abs(offset)/1.5 units=ms\n"
                       "attributes add name=line value=1001 type=i32\n"
                       "attributes add name=wb file=wb.txt key=cdp units=ms\n```")
    md = hover_at(ws, "in file=a.wiz\ntra|ces compute name=x expr=1")
    assert md.startswith("**traces compute** — Compute a new vector")
    md = hover_at(ws, "in file=a.wiz\nqc|amp from=0 to=1 out=r")
    assert "- `from=` **required** · ms — window start" in md
    md = hover_at(ws, "in file=a.wiz\nsort keys=fldr sc|ope=all")
    assert "`scope` — str" in md and "default `all`" in md and "one of `all`, `gather`" in md
    md = hover_at(ws, "in file=a.wiz\nqcamp fr|om=0 to=1 out=r")
    assert "units ms" in md


def test_hover_names_show_where_they_come_from(ws):
    job = "in file=a.wiz\ntraces compute name=Y expr=TRACE*2\n"
    md = hover_at(ws, job + "list keys=fldr,off|set")
    assert md == "**offset** — attribute · f32 · m\n\nfrom input `a.wiz`"
    md = hover_at(ws, job + "qcamp from=0 to=1 out=r vector=|Y")
    assert md == "**Y** — vector · f32\n\ncreated on line 2 by `traces compute`"
    md = hover_at(ws, "in file=a.wiz\ntraces compute name=Y| expr=TRACE*2")
    assert "created on line 2" in md                    # the module's own output
    md = hover_at(ws, "in file=a.wiz select=range(fl|dr, 1, 2)")
    assert md.startswith("**fldr** — attribute · i32")
    assert hover_at(ws, "in file=a.wiz select=ra|nge(fldr, 1, 2)").startswith(
        "`range(key, min, max[, step])`")
    assert hover_at(ws, "in file=a.wiz\nlist keys=no|pe") is None
