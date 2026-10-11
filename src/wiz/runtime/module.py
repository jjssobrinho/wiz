"""Module base class, parameter declarations and the module registry.

A module declares its parameters as a class attribute and is registered by name:

    @register_module
    class Scale(Module):
        "Multiply trace samples by a constant."
        name = "scale"
        params = (Param("factor", "float", default=1.0, help="multiplier"),)

        def process(self, gather):
            gather.data *= self.values["factor"]
            yield gather

Module.describe() returns a JSON-serializable descriptor of the module; it is
the single source of truth for documentation, editor completion and adapters.
"""
from __future__ import annotations

import ast
import difflib
import numbers
from dataclasses import dataclass
from typing import Any, ClassVar, Iterable

from ..dataset import WizError
from .gather import Gather, StreamInfo

PARAM_TYPES = ("int", "float", "str", "bool", "keys", "expr", "selector")
TRACE_BEHAVIORS = ("1:1", "reducing", "generating", "barrier")
_TRUE = {"true", "yes", "on", "1"}
_FALSE = {"false", "no", "off", "0"}


@dataclass(frozen=True)
class Param:
    """A module parameter.

    type  int | float | str | bool
          keys      comma-separated attribute names (or a list); a leading '-'
                    is allowed for descending sort keys; converts to list[str]
          expr      expression string, syntax-checked
          selector  trace selection string (format defined by the selecting modules)
    """
    name: str
    type: str
    default: Any = None
    required: bool = False
    choices: tuple | None = None
    help: str = ""

    def __post_init__(self):
        if not self.name.isidentifier():
            raise WizError(f"invalid parameter name {self.name!r}")
        if self.type not in PARAM_TYPES:
            raise WizError(f"parameter {self.name!r}: unknown type {self.type!r}, "
                           f"expected one of {list(PARAM_TYPES)}")
        if self.choices is not None:
            object.__setattr__(self, "choices", tuple(self.choices))

    def describe(self) -> dict:
        return {"name": self.name, "type": self.type, "default": self.default,
                "required": self.required,
                "choices": list(self.choices) if self.choices is not None else None,
                "help": self.help}

    def convert(self, value, module: str = "?"):
        """Type-check and convert a user value (Python object or job-file string)."""
        def fail(why: str):
            raise WizError(f"{module}: parameter {self.name!r}: {why}")

        t = self.type
        if t == "int":
            if isinstance(value, str):
                try:
                    value = int(value.strip())
                except ValueError:
                    fail(f"expected an integer, got {value!r}")
            elif isinstance(value, bool) or not isinstance(value, numbers.Integral):
                fail(f"expected an integer, got {value!r}")
            value = int(value)
        elif t == "float":
            if isinstance(value, str):
                try:
                    value = float(value.strip())
                except ValueError:
                    fail(f"expected a number, got {value!r}")
            elif isinstance(value, bool) or not isinstance(value, numbers.Real):
                fail(f"expected a number, got {value!r}")
            value = float(value)
        elif t == "bool":
            if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
                value = value.strip().lower() in _TRUE
            elif not isinstance(value, bool):
                fail(f"expected true or false, got {value!r}")
        elif t == "keys":
            if isinstance(value, str):
                value = [k.strip() for k in value.split(",") if k.strip()]
            elif isinstance(value, (list, tuple)) and all(isinstance(k, str) for k in value):
                value = [k.strip() for k in value]
            else:
                fail(f"expected a comma-separated list of attribute names, got {value!r}")
            if not value:
                fail("expected at least one attribute name")
            for k in value:
                if not k.lstrip("-").isidentifier() or k.startswith("--"):
                    fail(f"{k!r} is not a valid attribute name")
            seen = [k.lstrip("-") for k in value]
            dups = sorted({k for k in seen if seen.count(k) > 1})
            if dups:
                fail(f"attribute(s) listed more than once: {', '.join(dups)}")
        else:  # str, expr, selector
            if not isinstance(value, str):
                fail(f"expected a string, got {value!r}")
            if t == "expr":
                if not value.strip():
                    fail("expression is empty")
                try:
                    ast.parse(value.strip(), mode="eval")
                except SyntaxError as e:
                    fail(f"invalid expression {value!r}: {e.msg}")
            elif t == "selector" and not value.strip():
                fail("selector is empty")

        if self.choices is not None and value not in self.choices:
            fail(f"{value!r} is not one of {list(self.choices)}")
        return value


class Module:
    """Base class for flow modules.

    Subclasses set the class attributes below and implement:
      sources       validate(None) -> StreamInfo and generate() -> Iterable[Gather]
      other modules validate(info) -> StreamInfo and process(gather) -> Iterable[Gather],
                    plus finish() -> Iterable[Gather] if they buffer gathers
    Configured values are in self.values (name -> converted value).
    """
    name: ClassVar[str] = ""
    help: ClassVar[str] = ""
    params: ClassVar[tuple[Param, ...]] = ()
    trace_behavior: ClassVar[str] = "1:1"
    requires_gathers: ClassVar[bool] = False
    is_source: ClassVar[bool] = False

    def __init__(self, **values):
        self.values: dict[str, Any] = {}
        self.configure(**values)

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.values.items())
        return f"{type(self).__name__}({args})"

    # -- description ----------------------------------------------------------
    @classmethod
    def describe(cls) -> dict:
        return {"name": cls.name, "help": cls._help_text(),
                "params": [p.describe() for p in cls.params],
                "trace_behavior": cls.trace_behavior,
                "requires_gathers": cls.requires_gathers,
                "is_source": cls.is_source}

    @classmethod
    def _help_text(cls) -> str:
        if cls.help:
            return cls.help
        doc = (cls.__doc__ or "").strip()
        return doc.split("\n\n")[0].replace("\n", " ") if doc else ""

    # -- configuration --------------------------------------------------------
    def configure(self, **values) -> None:
        """Check, convert and store parameter values; apply defaults."""
        declared = {p.name: p for p in self.params}
        unknown = [k for k in values if k not in declared]
        if unknown:
            k = unknown[0]
            close = difflib.get_close_matches(k, declared, n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            known = ", ".join(declared) or "none"
            raise WizError(f"{self.name}: unknown parameter {k!r}{hint}; "
                           f"parameters are: {known}")
        out = {}
        for p in self.params:
            if p.name in values and values[p.name] is not None:
                out[p.name] = p.convert(values[p.name], self.name)
            elif p.required:
                raise WizError(f"{self.name}: missing required parameter {p.name!r}")
            else:
                out[p.name] = (p.convert(p.default, self.name)
                               if p.default is not None else None)
        self.values = out

    # -- validation -----------------------------------------------------------
    def check_input(self, info: StreamInfo | None) -> None:
        """Generic checks on the input stream, run by Flow before validate()."""
        if self.requires_gathers and info is not None and not info.grouped:
            raise WizError("requires gathers, but its input is ungrouped chunks of "
                           "traces; add a sort before it so traces are grouped by a "
                           "primary key")

    def require_attributes(self, info: StreamInfo, names: Iterable[str]) -> None:
        """Raise if any of names (leading '-' ignored) is not in the stream."""
        missing = info.missing(names)
        if missing:
            have = ", ".join(sorted(info.attributes)) or "none"
            raise WizError(f"unknown attribute(s) {', '.join(missing)}; "
                           f"the input stream has: {have}")

    def validate(self, info: StreamInfo | None) -> StreamInfo:
        """Check the input stream and return the output stream description.

        The default suits modules that leave nt/dt/attributes/order unchanged.
        """
        if self.is_source:
            raise NotImplementedError(f"{type(self).__name__} must implement validate()")
        return info.replace()

    # -- data -----------------------------------------------------------------
    def generate(self) -> Iterable[Gather]:
        raise NotImplementedError(f"{type(self).__name__} is not a source")

    def process(self, gather: Gather) -> Iterable[Gather]:
        raise NotImplementedError(f"{type(self).__name__} must implement process()")

    def finish(self) -> Iterable[Gather]:
        """Emit anything still buffered once the input is exhausted."""
        return ()


# ----------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------
_REGISTRY: dict[str, type[Module]] = {}


def register_module(cls: type[Module]) -> type[Module]:
    """Class decorator: check a module's declaration and register it by name."""
    where = cls.__name__
    if not cls.name or not cls.name.isidentifier():
        raise WizError(f"{where}: module name {cls.name!r} must be a valid identifier")
    if cls.trace_behavior not in TRACE_BEHAVIORS:
        raise WizError(f"{cls.name}: trace_behavior {cls.trace_behavior!r} must be one "
                       f"of {list(TRACE_BEHAVIORS)}")
    names = [p.name for p in cls.params]
    if len(set(names)) != len(names):
        raise WizError(f"{cls.name}: duplicate parameter names in {names}")
    for p in cls.params:
        if p.default is not None:
            p.convert(p.default, cls.name)  # catch bad defaults at import time
    other = _REGISTRY.get(cls.name)
    if other is not None and other is not cls:
        raise WizError(f"module name {cls.name!r} already registered by "
                       f"{other.__module__}.{other.__qualname__}")
    _REGISTRY[cls.name] = cls
    return cls


def get_module(name: str) -> type[Module]:
    try:
        return _REGISTRY[name]
    except KeyError:
        close = difflib.get_close_matches(name, _REGISTRY, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        raise WizError(f"unknown module {name!r}{hint}") from None


def list_modules() -> list[type[Module]]:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]
