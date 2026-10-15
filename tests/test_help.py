"""Help for job writers: module examples, per-action help, and errors that say
what was meant (with an editor quick fix)."""
import warnings

import pytest

from wiz import WizError
from wiz.adapters import find_program
from wiz.job import load_job
from wiz.lsp import analysis
from wiz.runtime import JobError, list_modules, load_modules
from wiz.su import wiz2su

from test_io import make_wiz       # 6 shots x 20 traces (fldr, tracf, offset, wb_twt), TRACE

load_modules()
BUILTIN = [c for c in list_modules() if c.__module__.startswith("wiz.modules.")]


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    """The files and names the examples use: shots.wiz/.su, model.wiz, wb.txt."""
    d = tmp_path_factory.mktemp("examples")
    make_wiz(d / "shots.wiz")
    make_wiz(d / "model.wiz", seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # wb_twt is not an SU field
        wiz2su(d / "shots.wiz", d / "shots.su")
    (d / "wb.txt").write_text("1 500\n6 900\n")
    return d


# a stream with every name the examples refer to
PRELUDE = ("in file=shots.wiz\n"
           "traces copy from=TRACE to=MODEL\n"
           "attributes add name=cdp expr=fldr type=i32\n")


@pytest.mark.parametrize("example", [(c.name, e) for c in BUILTIN for e in c.examples],
                         ids=lambda x: x[1].splitlines()[0])
def test_every_example_validates(ws, example):
    name, text = example
    if name == "radon_demult" and find_program("sfradon", "madagascar")[0] is None:
        pytest.skip("Madagascar's sfradon not found")
    job = ws / "example.job"
    job.write_text(("" if text.startswith("in ") else PRELUDE) + text + "\n")
    flow = load_job(job)
    flow.validate(static=True)
    assert flow.modules[-1].name == name


def test_every_builtin_module_has_examples_for_every_action():
    for cls in BUILTIN:
        assert cls.examples, cls.name
        for action in cls.actions:
            assert cls.examples_for(action), f"{cls.name} {action}"
            assert cls.action_help.get(action), f"{cls.name} {action}"


def test_descriptor_carries_examples_and_action_help():
    d = next(c for c in BUILTIN if c.name == "traces").describe()
    assert d["examples"][0] == "traces compute name=PRIM expr=TRACE-MODEL"
    assert d["action_help"]["delete"] == "Delete vectors from the stream."
    d = next(c for c in BUILTIN if c.name == "sort").describe()
    assert d["action_help"] == {}


# ----------------------------------------------------------------------------
# errors that say what was meant
# ----------------------------------------------------------------------------
def job_error(tmp_path, body: str) -> JobError:
    if not (tmp_path / "a.wiz").exists():
        make_wiz(tmp_path / "a.wiz")
    job = tmp_path / "t.job"
    job.write_text(f"in file=a.wiz\n{body}\n")
    with pytest.raises(JobError) as e:
        load_job(job)
    return e.value


def test_missing_parameter_quotes_an_example(tmp_path):
    e = job_error(tmp_path, "traces compute name=PRIM")
    assert e.msg == ("missing required parameter 'expr' for 'traces compute'; "
                     "e.g. traces compute name=PRIM expr=TRACE-MODEL")
    assert e.fix is None
    e = job_error(tmp_path, "qcamp from=0 to=100")
    assert e.msg.endswith("; e.g. qcamp from=wb_twt to=wb_twt+200 out=rms_wb")


@pytest.mark.parametrize("body, msg, fix", [
    ("traces compute PRIM=TRACE-CURV_MATCH", "unknown parameter 'PRIM'; did you mean "
     "name=PRIM expr=TRACE-CURV_MATCH?", "name=PRIM expr=TRACE-CURV_MATCH"),
    ('traces compute PRIM="TRACE - MODEL"', "unknown parameter 'PRIM'; did you mean "
     'name=PRIM expr="TRACE - MODEL"?', 'name=PRIM expr="TRACE - MODEL"'),
    ("attributes add t2=offset/1.5", "unknown parameter 't2'; did you mean "
     "name=t2 expr=offset/1.5?", "name=t2 expr=offset/1.5"),
    ("traces delete MODEL", "unexpected word 'MODEL'; parameters are written key=value "
     "(did you mean names=MODEL?)", "names=MODEL"),
    ("attributes delete wb_twt", "unexpected word 'wb_twt'; parameters are written "
     "key=value (did you mean names=wb_twt?)", "names=wb_twt"),
    ("sort fldr", "unexpected word 'fldr'; parameters are written key=value "
     "(did you mean keys=fldr?)", "keys=fldr"),
])
def test_did_you_mean_with_a_fix(tmp_path, body, msg, fix):
    e = job_error(tmp_path, body)
    assert e.msg == msg
    span, text = e.fix
    assert text == fix
    line = body.split("\n")[0]
    # the fix replaces the whole token at fault (1-based, end exclusive)
    old = line[span.col - 1:span.end_col - 1]
    assert span.line == 2 and old in (line.split(" ", 2)[-1], line.split(" ")[-1])
    fixed = line[:span.col - 1] + text + line[span.end_col - 1:]
    job = tmp_path / "fixed.job"
    job.write_text("in file=a.wiz\ntraces copy from=TRACE to=MODEL\n"
                   f"traces copy from=TRACE to=CURV_MATCH\n{fixed}\n")
    load_job(job).validate(static=True)                   # the fix gives a valid job


@pytest.mark.parametrize("body", [
    "traces compute nme=X expr=1",                # a typo of a real parameter
    "traces compute name=X expr=1 junk",          # two required parameters: no guess
    "sort byfldr keys=fldr",                      # keys= is given already
    "traces delete MODEL names=TRACE",
    "traces copy MODEL=TRACE",                    # only compute has the name=/expr= form
])
def test_no_guess(tmp_path, body):
    assert job_error(tmp_path, body).fix is None


def test_fix_reaches_the_editor(tmp_path):
    make_wiz(tmp_path / "a.wiz")
    (d,) = analysis.diagnostics("in file=a.wiz\ntraces compute PRIM=TRACE*2\n",
                                str(tmp_path / "t.job"), {})
    assert d.fix == ("Replace with: name=PRIM expr=TRACE*2", 2, 16, 28, "name=PRIM expr=TRACE*2")


def test_python_api_error_has_the_hint():
    from wiz.modules.traces import Traces
    with pytest.raises(WizError, match="did you mean name=PRIM expr=TRACE-MODEL"):
        Traces("compute", PRIM="TRACE-MODEL")
