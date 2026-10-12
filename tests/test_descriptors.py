"""Module descriptors: complete, JSON-serializable and valid against docs/descriptor.schema.json."""
import json
from pathlib import Path

import pytest

from wiz.cli import main
from wiz.runtime import PARAM_TYPES, get_module, list_modules, load_modules
from wiz.select import KINDS

from test_plugins import DUMMY, plugin_env  # noqa: F401  (fixture)

jsonschema = pytest.importorskip("jsonschema")

SCHEMA = json.loads((Path(__file__).parent.parent / "docs" / "descriptor.schema.json")
                    .read_text())


def module_validator():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    return jsonschema.Draft202012Validator({"$schema": SCHEMA["$schema"],
                                            "$defs": SCHEMA["$defs"], "$ref": "#/$defs/module"})


def test_schema_param_types_match_the_code():
    assert SCHEMA["$defs"]["param"]["properties"]["type"]["enum"] == list(PARAM_TYPES)


def test_every_registered_module_validates(plugin_env):  # noqa: F811
    plugin_env(dummy=("wiz_dummy_plugin", DUMMY, "wiz_dummy_plugin"))
    load_modules()
    classes = list_modules()
    assert "dummy_gain" in [c.name for c in classes]   # plugins are covered too
    validator = module_validator()
    for cls in classes:
        d = cls.describe()
        assert json.loads(json.dumps(d)) == d, cls.name
        errors = [f"{list(e.absolute_path)}: {e.message}" for e in validator.iter_errors(d)]
        assert not errors, f"{cls.name}: {errors}"


def test_builtin_descriptors_are_documented():
    load_modules()
    for cls in list_modules():
        d = cls.describe()
        if d["source"] != "builtin":
            continue
        assert d["help"], cls.name
        for p in d["params"]:
            assert p["help"], f"{cls.name}.{p['name']} has no help"


@pytest.mark.parametrize("name", ["attributes", "traces"])
def test_action_params(name):
    load_modules()
    cls = get_module(name)
    d = cls.describe()
    assert list(d["action_params"]) == list(cls.actions)
    for action, params in d["action_params"].items():
        expected = [p.name for p in cls.all_params() if p.applies_to(action)]
        assert [p["name"] for p in params] == expected
        assert "drop" in expected                       # common parameters apply everywhere
    add = {p["name"]: p for p in get_module("attributes").describe()["action_params"]["add"]}
    assert add["name"]["required"] and "names" not in add


def test_modules_without_actions_have_no_action_params():
    load_modules()
    assert get_module("sort").describe()["action_params"] == {}


def test_selector_functions_and_units():
    load_modules()
    params = {p["name"]: p for p in get_module("in").describe()["params"]}
    funcs = params["select"]["functions"]
    assert [f["name"] for f in funcs] == list(KINDS)
    rng = {f["name"]: f for f in funcs}["range"]
    assert [(a["name"], a["type"], a["optional"]) for a in rng["args"]] == [
        ("key", "attribute", False), ("min", "number", False), ("max", "number", False),
        ("step", "number", True)]
    lst = {f["name"]: f for f in funcs}["list"]
    assert lst["args"][-1]["variadic"] is True
    assert params["file"]["functions"] is None
    assert params["chunk"]["units"] == "traces"
    qc = {p["name"]: p for p in get_module("qcamp").describe()["params"]}
    assert qc["from"]["units"] == qc["to"]["units"] == "ms"


def test_cli_modules_json_validates(capsys):
    assert main(["modules", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    jsonschema.validate(doc, SCHEMA, cls=jsonschema.Draft202012Validator)
    names = [m["name"] for m in doc["modules"]]
    assert names == sorted(names) and {"in", "out", "sort", "attributes"} <= set(names)


def test_schema_rejects_selector_without_functions():
    load_modules()
    d = get_module("in").describe()
    for p in d["params"]:
        if p["type"] == "selector":
            p["functions"] = None
    assert list(module_validator().iter_errors(d))
