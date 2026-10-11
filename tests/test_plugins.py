"""Plugins (entry points in the "wiz.modules" group) and the parameter types they use."""
import sys
import textwrap
from importlib import metadata
from types import SimpleNamespace

import numpy as np
import pytest

import wiz.modules  # noqa: F401  (built-ins registered before the registry is copied)
from wiz import WizError
from wiz.cli import main
from wiz.job import build_flow, parse_job
from wiz.runtime import (ENTRY_POINT_GROUP, JobError, Module, Param, StreamInfo, VectorRef,
                         get_module, module_source)
from wiz.runtime import module as module_mod
from wiz.runtime import plugins

from test_io import make_wiz     # 6 shots x 20 traces, sorted fldr,offset

DUMMY = '''
import numpy as np
from wiz.runtime import Module, Param, register_module


@register_module
class DummyGain(Module):
    """Scale vectors, clipping the gain (dummy plugin)."""
    name = "dummy_gain"
    params = (
        Param("gain_clip", "floats", default=[0.5, 2.0], help="min,max gain"),
        Param("vectors", "vectors", required=True, suffix=True, help="NAME[:how]"),
        Param("taps", "ints", default=[1]),
        Param("labels", "strs"),
        Param("clip", "float", default=10.0, allow_none=True, help="none: no clip"),
    )
    seen = []

    def process(self, g):
        lo, hi = self.values["gain_clip"]
        for ref in self.values["vectors"]:
            x = g.vectors[ref.name]
            if ref.suffix == "abs":
                x = np.abs(x)
            g.vectors[ref.name] = (x * min(max(2.0, lo), hi)).astype(np.float32)
        type(self).seen.append(g.ntr)
        yield g
'''

CALLABLE = '''
from wiz.runtime import Module, register_module


def register():
    @register_module
    class DummyEcho(Module):
        """Pass gathers through (dummy plugin, registered by a callable)."""
        name = "dummy_echo"

        def process(self, g):
            yield g
'''

HALF_BROKEN = '''
from wiz.runtime import Module, register_module


@register_module
class DummyHalf(Module):
    name = "dummy_half"

raise RuntimeError("missing optional dependency")
'''

DUPLICATE = '''
from wiz.runtime import Module, register_module


@register_module
class Sort(Module):
    name = "sort"
'''


@pytest.fixture
def plugin_env(tmp_path, monkeypatch):
    """Write plugin packages under tmp_path; install them as test-only entry points.

    Returns install(name -> (package, source code, entry point value)).
    The registry is a copy, restored after the test, and plugins load afresh.
    """
    monkeypatch.setattr(module_mod, "_REGISTRY", dict(module_mod._REGISTRY))
    monkeypatch.setattr(plugins, "_loaded", False)
    monkeypatch.syspath_prepend(str(tmp_path))
    packages = []

    def install(**eps):
        entry_points = []
        for name, (package, code, value) in eps.items():
            pkg = tmp_path / package
            pkg.mkdir(exist_ok=True)
            (pkg / "__init__.py").write_text(textwrap.dedent(code))
            packages.append(package)
            entry_points.append(metadata.EntryPoint(name, value, ENTRY_POINT_GROUP))

        def fake_entry_points(*, group):
            assert group == ENTRY_POINT_GROUP
            return entry_points
        monkeypatch.setattr(plugins.metadata, "entry_points", fake_entry_points)

    yield install
    for p in packages:
        sys.modules.pop(p, None)


def test_plugin_module_runs_in_a_job(tmp_path, plugin_env):
    plugin_env(dummy=("wiz_dummy_plugin", DUMMY, "wiz_dummy_plugin"))
    ds = make_wiz(tmp_path / "a.wiz")
    text = (f"in file={ds.path}\n"
            "dummy_gain vectors=TRACE:abs gain_clip=0.5,3\n"
            "    taps=1,2,3 labels=a,b clip=none\n")
    flow = build_flow(parse_job(text, "p.job"), "p.job")      # global registry + plugins
    gain = flow.modules[1]
    assert gain.values["gain_clip"] == [0.5, 3.0]
    assert gain.values["vectors"] == ["TRACE:abs"]
    ref = gain.values["vectors"][0]
    assert isinstance(ref, VectorRef) and (ref.name, ref.suffix) == ("TRACE", "abs")
    assert gain.values["taps"] == [1, 2, 3] and gain.values["labels"] == ["a", "b"]
    assert gain.values["clip"] is None                        # none overrides the default 10
    type(gain).seen.clear()
    flow.run(progress_interval=1e9)
    assert type(gain).seen == [20] * 6
    assert module_source(type(gain)) == "wiz_dummy_plugin"
    assert get_module("dummy_gain").describe()["source"] == "wiz_dummy_plugin"
    assert get_module("sort").describe()["source"] == "builtin"


def test_wiz_modules_shows_source_column(plugin_env, capsys):
    plugin_env(dummy=("wiz_dummy_plugin", DUMMY, "wiz_dummy_plugin"),
               echo=("wiz_echo_plugin", CALLABLE, "wiz_echo_plugin:register"))
    assert main(["modules"]) == 0
    rows = {line.split()[0]: line.split()[1] for line in capsys.readouterr().out.splitlines()}
    assert rows["dummy_gain"] == "wiz_dummy_plugin"
    assert rows["dummy_echo"] == "wiz_echo_plugin"      # a callable entry point
    assert rows["sort"] == rows["in"] == "builtin"
    assert main(["modules", "dummy_gain"]) == 0
    assert '"source": "wiz_dummy_plugin"' in capsys.readouterr().out


def test_class_entry_point(plugin_env):
    code = CALLABLE.replace("def register():\n    @register_module\n", "if True:\n")
    plugin_env(cls=("wiz_class_plugin", code, "wiz_class_plugin:DummyEcho"))
    plugins.load_modules()
    assert module_source(get_module("dummy_echo")) == "wiz_class_plugin"


def test_failing_plugins_warn_and_are_skipped(plugin_env, capsys):
    plugin_env(missing=("wiz_missing_plugin", "import wiz_no_such_package\n",
                        "wiz_missing_plugin"),
               half=("wiz_half_plugin", HALF_BROKEN, "wiz_half_plugin"),
               dup=("wiz_dup_plugin", DUPLICATE, "wiz_dup_plugin"),
               dummy=("wiz_dummy_plugin", DUMMY, "wiz_dummy_plugin"))
    assert main(["modules"]) == 0
    out, err = capsys.readouterr()
    names = [line.split()[0] for line in out.splitlines()]
    assert "dummy_gain" in names and "sort" in names           # the good plugin still loads
    assert "dummy_half" not in names                           # partial registration undone
    warnings = err.splitlines()
    assert len(warnings) == 3
    assert warnings[0] == ("wiz: warning: plugin 'missing' (wiz_missing_plugin, from "
                           "wiz_missing_plugin) failed to load, skipped: "
                           "ModuleNotFoundError: No module named 'wiz_no_such_package'")
    assert warnings[1].endswith("RuntimeError: missing optional dependency")
    assert "plugin 'dup'" in warnings[2] and "module name 'sort' already registered" \
        in warnings[2]
    assert module_source(get_module("sort")) == "builtin"
    # loaded once per process: no repeated warnings
    assert main(["modules"]) == 0
    assert capsys.readouterr().err == ""


def test_plugin_source_prefers_the_distribution_name():
    ep = SimpleNamespace(value="mypkg.sub:register", dist=SimpleNamespace(name="wiz-mypkg"))
    assert plugins.plugin_source(ep) == "wiz-mypkg"
    assert plugins.plugin_source(SimpleNamespace(value="mypkg.sub:register", dist=None)) \
        == "mypkg"


# ----------------------------------------------------------------------------
# parameter types
# ----------------------------------------------------------------------------
class Typed(Module):
    name = "typed"
    params = (
        Param("gain_clip", "floats"),
        Param("taps", "ints"),
        Param("labels", "strs"),
        Param("clip", "float", default=10.0, allow_none=True),
        Param("inputs", "vectors", suffix=True),
        Param("plain", "vectors"),
    )

    def validate(self, info):
        return info.replace()


class Src(Module):
    name = "src"
    is_source = True
    trace_behavior = "generating"

    def validate(self, info):
        return StreamInfo(nt=4, dt=1.0, t0=0.0, sort_keys=None, grouped=False,
                          attributes={"fldr": {"type": "i32"}},
                          vectors={"TRACE": {"type": "f32"}, "MODEL": {"type": "f32"}})


def job_error(line):
    with pytest.raises(JobError) as ei:
        build_flow(parse_job("src\n" + line, "t.job"), "t.job",
                   {"src": Src, "typed": Typed}).validate()
    return str(ei.value)


def test_list_types():
    t = Typed(gain_clip="0.5, 2", taps="1,2,3", labels="a, b c")
    assert t.values["gain_clip"] == [0.5, 2.0] and t.values["taps"] == [1, 2, 3]
    assert t.values["labels"] == ["a", "b c"]
    assert Typed(gain_clip=[1, 2.5], taps=(4,)).values["gain_clip"] == [1.0, 2.5]
    assert Typed(gain_clip=3).values["gain_clip"] == [3.0]
    line = "typed gain_clip=0.5,lots"
    assert job_error(line) == (f"t.job:2:{line.index('lots') + 1}: typed: parameter "
                               f"'gain_clip': expected each item to be a number, got 'lots'")
    assert job_error("typed taps=1,,2").startswith(
        "t.job:2:14: typed: parameter 'taps': empty item in '1,,2'")      # the 2nd comma
    assert job_error("typed taps=1.5").endswith("expected each item to be an integer, "
                                                "got '1.5'")


def test_allow_none():
    assert Typed().values["clip"] == 10.0
    assert Typed(clip=None).values["clip"] is None          # explicit None from Python
    assert Typed(clip="None").values["clip"] is None
    t = build_flow(parse_job("src\ntyped clip=none"), "t.job",
                   {"src": Src, "typed": Typed}).modules[1]
    assert t.values["clip"] is None
    assert t.job_line() == "typed clip=none"                # written back explicitly
    assert "clip=10.0" in Typed().job_line()
    with pytest.raises(WizError, match="parameter 'gain_clip': expected each item to be "
                                       "a number, got 'none'"):
        Typed(gain_clip="none")                             # only allow_none params take it


def test_vector_suffixes():
    t = Typed(inputs="TRACE, MODEL:hilbert")
    assert t.values["inputs"] == ["TRACE", "MODEL:hilbert"]
    assert [(r.name, r.suffix) for r in t.values["inputs"]] == [("TRACE", None),
                                                               ("MODEL", "hilbert")]
    assert Typed(inputs="MODEL:a,MODEL:b").values["inputs"] == ["MODEL:a", "MODEL:b"]
    # the name before ':' is checked against the stream, the suffix kept
    flow = build_flow(parse_job("src\ntyped inputs=MODEL:hilbert"), "t.job",
                      {"src": Src, "typed": Typed})
    flow.validate()
    assert "inputs=MODEL:hilbert" in flow.modules[1].job_line()
    line = "typed inputs=TRACE,NOISE:hilbert"
    assert job_error(line).startswith(f"t.job:2:{line.index('TRACE') + 1}: typed: parameter "
                                      f"'inputs': no vector NOISE in the stream; vectors: TRACE, MODEL")
    assert job_error("typed inputs=model:x").endswith("'model' is not a vector name "
                                                      "(upper case: [A-Z][A-Z0-9_]*)")
    assert job_error("typed inputs=MODEL:").endswith("'MODEL:': empty or invalid suffix "
                                                     "after ':'")
    # parameters not declared suffix=True (drop=, out vectors=, ...) refuse suffixes
    assert job_error("typed plain=MODEL:hilbert").endswith(
        "'MODEL:hilbert': this parameter takes plain vector names (no ':suffix')")
    assert job_error("typed drop=MODEL:x").endswith("(no ':suffix')")
    with pytest.raises(WizError, match="suffix=True needs type 'vectors'"):
        Param("x", "vector", suffix=True)
