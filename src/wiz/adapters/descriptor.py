"""Adapter descriptors: one YAML file per external program (docs/adapter.schema.json).

A descriptor is checked here by hand (the runtime does not need jsonschema) and
turned into the Param declarations of an ordinary module. Parameters given in
seconds (units: s) are exposed in milliseconds, like every time in wiz, and
converted back to seconds on the program's command line.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..dataset import WizError
from ..runtime.module import Param
from ..su import DATASET_FIELDS, SU_KEYS

PACKAGES = ("su", "madagascar")
MODES = ("stream", "gather")
BEHAVIORS = ("1:1", "reducing", "transform")
PARAM_TYPES = ("int", "float", "str", "bool", "ints", "floats", "strs")
UNITS = ("s", "ms", "Hz", "m", "m/s", "none")
KINDS = ("plain", "su_key")
ADAPTER_PARAMS = ("vector", "out")      # added to every adapter module
RESERVED = frozenset(ADAPTER_PARAMS) | {"drop", "base_dir", "workers"}   # workers: gather mode
WIZ_ID_FIELDS = ("unass0", "unass1")    # carry wiz_id through SU programs
NOT_WRITABLE = frozenset(DATASET_FIELDS) | set(WIZ_ID_FIELDS)

_TOP_KEYS = {"program", "package", "help", "mode", "trace_behavior", "params",
             "headers_read", "headers_written", "axis2", "review", "fixed_args", "ensemble",
             "transform"}
_REQUIRED_TOP = ("program", "package", "help", "mode", "trace_behavior")
_PARAM_KEYS = {"name", "type", "default", "required", "choices", "units", "help", "kind",
               "table", "refused"}


class DescriptorError(WizError):
    pass


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: str
    default: Any = None
    required: bool = False
    choices: tuple | None = None
    units: str = "none"
    help: str = ""
    kind: str = "plain"
    table: str | None = None
    refused: tuple[tuple[str, str], ...] = ()   # (value as written, message)

    def refusal(self, value) -> str | None:
        """The message for a refused value (compared as written, numbers by value)."""
        text = str(value).strip()
        for v, msg in self.refused:
            if text == v or _same_number(text, v):
                return msg
        return None

    @property
    def seconds(self) -> bool:
        """Given in seconds to the program, exposed in ms."""
        return self.units == "s"

    def to_param(self) -> Param:
        units = {"s": "ms", "none": None}.get(self.units, self.units)
        default, choices, help = self.default, self.choices, self.help
        if self.seconds:
            default = _scale(default, 1000.0)
            choices = _scale(choices, 1000.0)
            help = f"{help} (ms)" if help else "(ms)"
        if self.kind == "su_key":
            choices = tuple(sorted(SU_KEYS))
        return Param(self.name, self.type, default=default, required=self.required,
                     choices=choices, units=units, help=help, table=self.table)


@dataclass(frozen=True)
class Axis2:
    """Madagascar axis 2: the trace index, or a regular attribute."""
    attribute: str | None = None    # None: trace index
    tolerance: float = 0.0


@dataclass(frozen=True)
class Ensemble:
    """An SU program that groups traces itself (e.g. suradon by cdpkey=): key names
    the su_key parameter it groups by (default: the stream's gather key), size the
    int parameter bounding the traces per group (default: each gather's count)."""
    key: str | None = None
    size: str | None = None


@dataclass(frozen=True)
class TransformAxis:
    """The model axis of a transform, when its bool parameters match `when`: the
    attribute it becomes, with values scale * (o + d * i) / divide_by, i < n, from
    parameters (divide_by: an optional float parameter, e.g. sfradon's x0 for p)."""
    when: tuple[tuple[str, bool], ...]
    attribute: str
    units: str | None
    scale: float
    n: str
    o: str
    d: str
    divide_by: str | None = None


@dataclass(frozen=True)
class Transform:
    """A program that changes a gather's trace axis (trace_behavior: transform):
    the bool parameter selecting forward or inverse, the file of trace positions
    it reads (param=, filled from an attribute), the parameter giving the
    inverse's trace count, and the model axis."""
    direction: str
    forward: bool
    positions_param: str
    positions_attribute: str
    count: str
    axes: tuple[TransformAxis, ...]
    match: tuple[str, ...] = ()     # parameters the inverse must repeat from the forward


@dataclass(frozen=True)
class Descriptor:
    program: str
    package: str
    help: str
    mode: str
    trace_behavior: str
    params: tuple[ParamSpec, ...] = ()
    headers_read: tuple[str, ...] = ()
    headers_written: tuple[str, ...] = ()
    axis2: Axis2 = field(default_factory=Axis2)
    review: bool = False        # a draft (wiz adapter draft-su/-rsf): never registered
    fixed_args: tuple[str, ...] = ()    # always on the command line, e.g. half=n
    ensemble: Ensemble = field(default_factory=Ensemble)
    transform: Transform | None = None
    path: str | None = None

    def spec(self, name: str) -> ParamSpec | None:
        return next((p for p in self.params if p.name == name), None)


def _scale(v, f: float):
    """A number or list of numbers multiplied by f (None and others unchanged)."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(v * f, 9)
    if isinstance(v, (list, tuple)):
        return type(v)(_scale(x, f) for x in v)
    return v


def load_descriptor(path) -> Descriptor:
    """Read and check one YAML descriptor file."""
    import yaml

    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise DescriptorError(f"{path}: cannot read descriptor: {e}") from None
    return parse_descriptor(data, str(path))


def parse_descriptor(data, where: str = "descriptor") -> Descriptor:
    """Check a descriptor's data (as loaded from YAML) and build a Descriptor."""
    def fail(msg):
        raise DescriptorError(f"{where}: {msg}")

    if not isinstance(data, dict):
        fail("expected a mapping at the top level")
    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        fail(f"unknown key(s) {unknown}; allowed: {sorted(_TOP_KEYS)}")
    for k in _REQUIRED_TOP:
        if k not in data:
            fail(f"missing required key {k!r}")
    program = data["program"]
    if not isinstance(program, str) or not program.isidentifier():
        fail(f"program {program!r} must be an identifier (it is also the module name)")
    for k, allowed in (("package", PACKAGES), ("mode", MODES),
                       ("trace_behavior", BEHAVIORS)):
        if data[k] not in allowed:
            fail(f"{k} must be one of {list(allowed)}, got {data[k]!r}")
    if not isinstance(data["help"], str):
        fail("help must be a string")
    if not isinstance(data.get("review", False), bool):
        fail("review must be true or false")

    params = tuple(_param(p, i, fail) for i, p in enumerate(data.get("params") or []))
    names = [p.name for p in params]
    if len(set(names)) != len(names):
        fail(f"duplicate parameter names in {names}")
    by_name = {p.name: p for p in params}

    def fields(key: str) -> tuple[str, ...]:
        items = data.get(key) or []
        if not isinstance(items, list):
            fail(f"{key} must be a list")
        for f in items:
            if not isinstance(f, str):
                fail(f"{key}: {f!r} is not a string")
            if f.startswith("$"):
                p = by_name.get(f[1:])
                if p is None:
                    fail(f"{key}: {f!r} refers to an unknown parameter")
                if p.type not in ("str", "strs") or p.table is not None:
                    fail(f"{key}: {f!r} refers to parameter {p.name!r} of type {p.type}"
                         f"{' (a table column)' if p.table else ''}, expected a str or "
                         f"strs parameter with kind: su_key")
            elif f not in SU_KEYS:
                fail(f"{key}: {f!r} is not an SU header field")
            elif key == "headers_written" and f in NOT_WRITABLE:
                fail(f"{key}: {f!r} cannot be written back (it is managed by wiz)")
        return tuple(items)

    fixed = data.get("fixed_args") or []
    if not isinstance(fixed, list):
        fail("fixed_args must be a list of key=value strings")
    for a in fixed:
        key, eq, _ = str(a).partition("=") if isinstance(a, str) else ("", "", "")
        if not eq or not key.isidentifier():
            fail(f"fixed_args: {a!r} is not a key=value string")
        if key in by_name:
            fail(f"fixed_args: {key!r} is also a parameter; use one or the other")

    headers_read = fields("headers_read")
    headers_written = fields("headers_written")

    ensemble = _ensemble(data.get("ensemble"), data, by_name, fail)
    transform = _transform(data.get("transform"), data, by_name, fail)
    axis2 = Axis2()
    if data["package"] == "madagascar":
        if data["mode"] != "gather":
            fail("Madagascar programs run in gather mode only (mode: gather)")
        if data["trace_behavior"] not in ("1:1", "transform"):
            fail("Madagascar programs must keep the shape of their input (trace_behavior: "
                 "1:1) or change only the trace axis (trace_behavior: transform)")
        if headers_read or headers_written:
            fail("headers_read/headers_written are for SU programs; RSF carries no headers")
        axis2 = _axis2(data.get("axis2", "trace"), fail)
    elif "axis2" in data:
        fail("axis2 is for Madagascar programs only")

    return Descriptor(program=program, package=data["package"], help=data["help"],
                      mode=data["mode"], trace_behavior=data["trace_behavior"],
                      params=params, headers_read=headers_read,
                      headers_written=headers_written, axis2=axis2,
                      review=data.get("review", False), fixed_args=tuple(fixed),
                      ensemble=ensemble, transform=transform, path=where)


def _param(p, i: int, fail) -> ParamSpec:
    if not isinstance(p, dict):
        fail(f"params[{i}] must be a mapping")
    name = p.get("name")
    where = f"parameter {name!r}" if isinstance(name, str) else f"params[{i}]"
    unknown = sorted(set(p) - _PARAM_KEYS)
    if unknown:
        fail(f"{where}: unknown key(s) {unknown}; allowed: {sorted(_PARAM_KEYS)}")
    if not isinstance(name, str) or not name.isidentifier():
        fail(f"{where}: name must be an identifier")
    if name in RESERVED:
        fail(f"{where}: the name is reserved (every adapter has {', '.join(ADAPTER_PARAMS)}; "
             f"drop is common to all modules)")
    if p.get("type") not in PARAM_TYPES:
        fail(f"{where}: type must be one of {list(PARAM_TYPES)}, got {p.get('type')!r}")
    units = p.get("units", "none")
    if units not in UNITS:
        fail(f"{where}: units must be one of {list(UNITS)}, got {units!r}")
    kind = p.get("kind", "plain")
    if kind not in KINDS:
        fail(f"{where}: kind must be one of {list(KINDS)}, got {kind!r}")
    if kind == "su_key":
        if p["type"] not in ("str", "strs"):
            fail(f"{where}: kind su_key needs type str or strs")
        default = p.get("default")
        for k in (default if isinstance(default, list) else
                  str(default).split(",") if default is not None else []):
            if k not in SU_KEYS:
                fail(f"{where}: default {k!r} is not an SU header field")
    table = p.get("table")
    if table is not None and (not isinstance(table, str) or not table.isidentifier()):
        fail(f"{where}: table must be an identifier, got {table!r}")
    if units == "s" and p["type"] not in ("float", "floats"):
        fail(f"{where}: units s needs type float or floats (values become ms in wiz)")
    choices = p.get("choices")
    if choices is not None and not isinstance(choices, list):
        fail(f"{where}: choices must be a list")
    refused = p.get("refused") or {}
    if not isinstance(refused, dict) or not all(isinstance(m, str) and m
                                                for m in refused.values()):
        fail(f"{where}: refused must map values to messages")
    if choices is not None and any(any(str(c) == str(v) or _same_number(str(c), str(v))
                                       for c in choices) for v in refused):
        fail(f"{where}: a refused value is also one of the choices")
    spec = ParamSpec(name=name, type=p["type"], default=p.get("default"),
                     required=bool(p.get("required", False)),
                     choices=tuple(choices) if choices is not None else None,
                     units=units, help=str(p.get("help", "")), kind=kind, table=table,
                     refused=tuple((str(v), m) for v, m in refused.items()))
    try:
        param = spec.to_param()
        if param.default is not None:
            param.convert_all(param.default, "descriptor")
    except WizError as e:
        fail(f"{where}: {e}")
    return spec


def _same_number(a: str, b: str) -> bool:
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def _ensemble(v, data, by_name, fail) -> Ensemble:
    if v is None:
        return Ensemble()
    if data["package"] != "su" or data["mode"] != "gather":
        fail("ensemble is for SU programs in gather mode")
    if not isinstance(v, dict) or not v or set(v) - {"key", "size"}:
        fail(f"ensemble must be a mapping with key: and/or size:, got {v!r}")
    key, size = v.get("key"), v.get("size")
    if key is not None:
        p = by_name.get(key)
        if p is None or p.kind != "su_key" or p.type != "str":
            fail(f"ensemble: key {key!r} must name a str parameter with kind: su_key")
        if p.default is not None:
            fail(f"ensemble: parameter {key!r} must have no default (it defaults to the "
                 f"stream's gather key)")
    if size is not None:
        p = by_name.get(size)
        if p is None or p.type != "int":
            fail(f"ensemble: size {size!r} must name an int parameter")
        if p.default is not None:
            fail(f"ensemble: parameter {size!r} must have no default (it defaults to the "
                 f"number of traces of each gather)")
    return Ensemble(key, size)


def _transform(v, data, by_name, fail) -> Transform | None:
    if data["trace_behavior"] != "transform":
        if v is not None:
            fail("transform: is for trace_behavior: transform")
        return None
    if data["package"] != "madagascar" or data["mode"] != "gather":
        fail("trace_behavior: transform is for Madagascar programs (gather mode)")
    if "axis2" in data:
        fail("a transform has no axis2: its axes come from transform:")
    if not isinstance(v, dict) or not {"direction", "positions", "count", "axis"} <= set(v) \
            or set(v) - {"direction", "positions", "count", "axis", "match"}:
        fail("transform: needs direction, positions, count and axis (and optionally match)")

    def param(name, types, what):
        p = by_name.get(name)
        if p is None or p.type not in types or p.table is not None:
            fail(f"transform: {what} {name!r} must name a {'/'.join(types)} parameter")
        return p

    d = v["direction"]
    if not isinstance(d, dict) or set(d) != {"param", "forward"} or \
            not isinstance(d["forward"], bool):
        fail("transform: direction must be {param: NAME, forward: true|false}")
    param(d["param"], ("bool",), "direction")
    pos = v["positions"]
    if not isinstance(pos, dict) or set(pos) != {"param", "attribute"} or \
            not all(isinstance(x, str) and x.isidentifier() for x in pos.values()):
        fail("transform: positions must be {param: NAME, attribute: NAME}")
    if pos["param"] in by_name:
        fail(f"transform: positions param {pos['param']!r} is filled by wiz (a file of "
             f"positions); it must not be a declared parameter")
    if not isinstance(v["count"], str) or not v["count"].isidentifier() or \
            v["count"] in by_name:
        fail(f"transform: count {v['count']!r} is filled by wiz (the inverse's trace "
             f"count); it must be a name that is not a declared parameter")
    axes = []
    if not isinstance(v["axis"], list) or not v["axis"]:
        fail("transform: axis must be a non-empty list")
    for a in v["axis"]:
        if not isinstance(a, dict) or not {"attribute", "n", "o", "d"} <= set(a) or \
                set(a) - {"when", "attribute", "units", "scale", "divide_by", "n", "o", "d"}:
            fail(f"transform: axis entry {a!r} needs attribute, n, o, d (and optionally "
                 f"when, units, scale, divide_by)")
        if not isinstance(a["attribute"], str) or not a["attribute"].isidentifier() or \
                a["attribute"] != a["attribute"].lower():
            fail(f"transform: axis attribute {a['attribute']!r} must be an attribute name")
        when = a.get("when") or {}
        if not isinstance(when, dict) or not all(isinstance(b, bool) for b in when.values()):
            fail(f"transform: axis when {when!r} must map bool parameters to true/false")
        for k in when:
            param(k, ("bool",), "axis when")
        param(a["n"], ("int",), "axis n")
        param(a["o"], ("float",), "axis o")
        param(a["d"], ("float",), "axis d")
        if a.get("divide_by") is not None:
            param(a["divide_by"], ("float",), "axis divide_by")
        scale = a.get("scale", 1)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale == 0:
            fail(f"transform: axis scale {scale!r} must be a non-zero number")
        axes.append(TransformAxis(tuple(when.items()), a["attribute"], a.get("units"),
                                  float(scale), a["n"], a["o"], a["d"], a.get("divide_by")))
    match = v.get("match")
    if match is None:           # default: what selects and scales the axis
        match = list(dict.fromkeys([k for a in axes for k, _ in a.when]
                                   + [a.divide_by for a in axes if a.divide_by]))
    if not isinstance(match, list) or not all(isinstance(m, str) for m in match):
        fail("transform: match must be a list of parameter names")
    for m in match:
        if m not in by_name or m == d["param"]:
            fail(f"transform: match {m!r} must name a parameter (not the direction)")
    return Transform(d["param"], d["forward"], pos["param"], pos["attribute"], v["count"],
                     tuple(axes), tuple(match))


def _axis2(v, fail) -> Axis2:
    if v == "trace":
        return Axis2()
    if isinstance(v, dict) and set(v) <= {"attribute", "tolerance"} and "attribute" in v:
        attr, tol = v["attribute"], v.get("tolerance", 0.0)
        if not isinstance(attr, str) or not attr.isidentifier():
            fail(f"axis2: attribute {attr!r} must be an attribute name")
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol < 0:
            fail(f"axis2: tolerance must be a number >= 0, got {tol!r}")
        return Axis2(attr, float(tol))
    fail(f"axis2 must be 'trace' or {{attribute: NAME, tolerance: X}}, got {v!r}")


def command_value(value, spec: ParamSpec, package: str) -> str:
    """A configured parameter value as written on the program's command line."""
    if spec.seconds:
        value = _scale(value, 0.001)
    items = value if isinstance(value, (list, tuple)) else [value]
    return ",".join(_atom(x, package) for x in items)


def _atom(x, package: str) -> str:
    if isinstance(x, bool):
        return ("y" if x else "n") if package == "madagascar" else ("1" if x else "0")
    if isinstance(x, float):
        return format(x, ".12g")
    return str(x)
