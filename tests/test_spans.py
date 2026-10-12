"""Every error from parsing or validating a job carries the span of the token at fault."""
import pytest

from wiz import WizError
from wiz.job import build_flow, parse_job, read_env_file
from wiz.runtime import JobError, Module, Span, list_modules, load_modules

from test_io import make_wiz       # 6 shots x 20 traces, sorted fldr,offset
from test_job import Gain           # table parameters time, scale, taper


class Broken(Module):
    """Raises a plain WizError while configuring (test only)."""
    name = "broken"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        raise WizError("broken: cannot be configured")


def modules():
    load_modules()
    return {**{c.name: c for c in list_modules()}, "gain": Gain, "broken": Broken}


def token(text: str, e: JobError) -> str:
    """The text a JobError's span covers in the job text."""
    s = e.span
    assert s.col < s.end_col, s
    assert s.line == e.line and s.col <= e.col <= s.end_col, (e, s)
    return text.splitlines()[s.line - 1][s.col - 1:s.end_col - 1]


def error(text: str, env=None, validate=True) -> JobError:
    with pytest.raises(JobError) as ei:
        flow = build_flow(parse_job(text, "t.job", env or {}), "t.job", modules())
        if validate:
            flow.validate()
    return ei.value


# ----------------------------------------------------------------------------
# syntax (parse_job) and variables (expand_vars)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("text, line, tok, msg", [
    ("in file=a \\ x", 1, "\\", "unexpected '\\'"),
    ('in "x"', 1, '"', "unexpected quoted string"),
    ("=x", 1, "=", "missing parameter name"),
    ("in 9a=x", 1, "9a", "invalid parameter name"),
    ('in file"x"', 1, '"', "unexpected '\"' after 'file'"),
    ("in file =x", 1, "=", "space before '='"),
    ("in 9a", 1, "9a", "unexpected '9a'"),
    ("in file=", 1, "file", "missing value for 'file'"),
    ("in file= x", 1, "file", "missing value for 'file'"),
    ('in file="abc d', 1, '"abc d', "unterminated string"),
    ('in file="a"b', 1, "b", "unexpected text after closing quote"),
    ('in file=a"b', 1, '"', "quote inside an unquoted value"),
    ("in select=a)", 1, ")", "unbalanced ')'"),
    ("in select=(a", 1, "(", "unclosed '('"),
    ("  in file=a", 1, "in", "indented line with no module"),
    ("file=a", 1, "file", "must start with a module name"),
    ("in file=a\n    extra", 2, "extra", "unexpected word 'extra'"),
    ("in file=a sort", 1, "sort", "unexpected word 'sort'"),
    ("in file=${X/a", 1, "${X/a", "unterminated '${'"),
    ("in file=$1/a", 1, "$1", "invalid variable reference"),
    ("in file=$/a", 1, "$", "invalid variable reference"),
    ("in file=$UNDEF/a", 1, "$UNDEF", "environment variable 'UNDEF' is not defined"),
    ("in file=${UNDEF}/a", 1, "${UNDEF}", "environment variable 'UNDEF' is not defined"),
])
def test_syntax_error_spans(text, line, tok, msg):
    with pytest.raises(JobError) as ei:
        parse_job(text, "t.job", {})
    e = ei.value
    assert msg in e.msg
    assert e.span.line == line and token(text, e) == tok


def test_raw_value_and_key_spans():
    text = 'in file="my data.wiz" select=range(tracf, 1, 9)\n    chunk=$N'
    st = parse_job(text, "t.job", {"N": "1000"})[0]
    assert st.name_span == Span(1, 1, 3)
    f, sel, chunk = st.params["file"][0], st.params["select"][0], st.params["chunk"][0]
    assert f.span == Span(1, 9, 22) and f.key_span == Span(1, 4, 8)   # quotes included
    assert sel.span == Span(1, 30, 48) and sel.key_span == Span(1, 23, 29)
    assert chunk.span == Span(2, 11, 13) and chunk.key_span == Span(2, 5, 10)  # "$N" in the file
    assert st.end_line == 2


def test_spans_after_a_variable_map_to_the_file():
    text = "in file=$DIR/a.wiz bad=1"
    e = error(text, {"DIR": "/a/very/long/directory/name"}, validate=False)
    assert token(text, e) == "bad" and "unknown parameter 'bad'" in e.msg
    text = "list keys=fldr every=${N}x"
    with pytest.raises(JobError) as ei:
        build_flow(parse_job(text, "t.job", {"N": "1"}), "t.job", modules())
    assert token(text, ei.value) == "${N}x"


# ----------------------------------------------------------------------------
# building flows: modules, actions, keys, values, tables
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("text, line, tok, msg", [
    ("inn file=a", 1, "inn", "unknown module 'inn'"),
    ("attributes name=x", 1, "attributes", "missing action"),
    ("attributes ad name=x", 1, "ad", "unknown action 'ad'"),
    ("sort foo keys=a", 1, "foo", "unexpected word 'foo'"),
    ("sort keys=a\n    keys=b", 2, "keys", "parameter 'keys' given twice"),
    ("sort keyz=a", 1, "keyz", "unknown parameter 'keyz'"),
    ("sort keys=a scope=bogus", 1, "bogus", "'bogus' is not one of"),
    ("sort scope=all", 1, "sort", "missing required parameter 'keys'"),
    ("attributes delete names=a expr=1", 1, "expr", "not used by 'attributes delete'"),
    ('attributes add name=x expr="1 +"', 1, '"1 +"', "parameter 'expr'"),
    ("in file=a select=list(a,1) select=list(a)", 1, "list(a)", "give at least one value"),
    ("gain\n    time=0 scale=1\n    time=5 time=6 scale=2", 3, "time", "given twice in one row"),
    ("gain\n    time=0 scale=1\n    time=5 taper=1", 3, "time", "missing 'scale' in this row"),
    ("gain\n    time=0 scale=1\n    time=5 scale=x", 3, "x", "expected a number"),
    ("broken", 1, "broken", "cannot be configured"),
])
def test_build_error_spans(text, line, tok, msg):
    e = error(text, validate=False)
    assert msg in e.msg
    assert e.span.line == line and token(text, e) == tok


# ----------------------------------------------------------------------------
# validation (Flow.validate, full and static)
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("spans")
    return {"sorted": make_wiz(d / "a.wiz").path,
            "unsorted": make_wiz(d / "u.wiz", sorted_by=None).path}


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("body, line, tok, msg", [
    ("list keys=fldr,nope", 2, "fldr,nope", "unknown attribute(s) nope"),
    ("attributes add name=x expr=1 value=2", 2, "value", "give exactly one of"),
    ("sort keys=fldr\nin file={sorted}", 3, "in", "a source module can only be the first"),
    ("sort keys=nope", 2, "nope", "unknown attribute(s) nope"),            # fused with in
    ("sort keys=fldr drop=NOPE", 2, "NOPE", "parameter 'drop'"),
    ("traces rename from=TRACE to=X\nout file=x.su", 3, "out", "format=su exports one vector"),
    ("traces copy from=NOPE to=X", 2, "NOPE", "no vector NOPE"),
    ("qcamp from=0 to=nope out=rms", 2, "nope", "unknown attribute(s) nope"),
])
def test_validation_error_spans(data, static, body, line, tok, msg):
    text = f"in file={data['sorted']}\n" + body.format(**data)
    with pytest.raises(JobError) as ei:
        build_flow(parse_job(text, "t.job", {}), "t.job", modules(),
                   base_dir=data["sorted"].parent).validate(static=static)
    e = ei.value
    assert msg in e.msg
    assert e.span.line == line and token(text, e) == tok


def test_validation_module_level_spans(data):
    text = "sort keys=fldr"
    e = error(text)
    assert "must start with a source module" in e.msg and token(text, e) == "sort"
    text = f"in file={data['unsorted']}\nlist keys=fldr gathers=true"
    e = error(text)
    assert "requires gathers" in e.msg and token(text, e) == "list"
    text = "in file=/nonexistent/x.wiz"
    e = error(text)
    assert "does not exist" in e.msg and token(text, e) == "/nonexistent/x.wiz"


# ----------------------------------------------------------------------------
# wiz.env
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("content, tok, msg", [
    ("# vars\n  JUSTTEXT\n", "JUSTTEXT", "expected KEY=VALUE"),
    ("A=1\n9X=2\n", "9X", "invalid variable name '9X'"),
    ("A=1\n =2\n", "=", "invalid variable name ''"),
])
def test_env_file_error_spans(tmp_path, content, tok, msg):
    f = tmp_path / "wiz.env"
    f.write_text(content)
    with pytest.raises(JobError) as ei:
        read_env_file(f)
    e = ei.value
    assert msg in e.msg and e.path == str(f)
    assert token(content, e) == tok
