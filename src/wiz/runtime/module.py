"""Module base class, parameter declarations and the module registry.

A module declares its parameters as a class attribute and is registered by name:

    @register_module
    class Scale(Module):
        "Multiply trace samples by a constant."
        name = "scale"
        params = (Param("factor", "float", default=1.0, help="multiplier"),)

        def process(self, gather):
            gather.vectors["TRACE"] *= self.values["factor"]
            yield gather

Modules with several modes declare actions (job syntax: `attributes add ...`);
a Param can be limited to some actions with Param(..., actions=("add",)).

Parameters that vary (e.g. with time) are declared as a table: every Param with
the same table= name is one column, and each line of the module's block in a job
file is one row:

    gain
        time=0     scale=1
        time=1500  scale=4

    params = (Param("time", "float", required=True, table="gain"),
              Param("scale", "float", required=True, table="gain"))

Each converts to a list with one value per row (in file order).

Module.describe() returns a JSON-serializable descriptor of the module; it is
the single source of truth for documentation, editor completion and adapters.
Its shape is fixed by docs/descriptor.schema.json (`wiz modules --json` prints
the descriptors of every registered module).

Static validation: Flow.validate(static=True) sets self.static before calling
validate(). A module must then not read trace samples or compare header values
(e.g. between datasets); reading meta.json, header schemas and file layouts is
fine. Editors run static validation on every change.
"""
from __future__ import annotations

import copy
import difflib
import logging
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Iterable

from ..dataset import WizError, is_vector_name
from ..expr import Expr, ExprError
from ..select import FUNCTIONS as SELECTOR_FUNCTIONS
from ..select import Selector, SelectorError, parse_selectors
from .errors import JobWarning, Origin, ParamError
from .gather import Gather, StreamInfo

PARAM_TYPES = ("int", "float", "str", "bool", "ints", "floats", "strs", "keys", "expr",
               "selector", "path", "vector", "vectors")
_LIST_TYPES = {"ints": ("int", "integers"), "floats": ("float", "numbers"),
               "strs": ("str", "strings")}
TRACE_BEHAVIORS = ("1:1", "reducing", "generating", "barrier", "transform")
# transform: one gather in, one gather out with the same key and nt, any number of
# traces (e.g. offsets -> Radon p traces and back)
RUNTIME_BEHAVIORS = TRACE_BEHAVIORS + ("fused",)   # "fused": a planner-made step
RESERVED_PARAMS = frozenset({"base_dir", "drop"})
_TRUE = {"true", "yes", "y", "on", "1"}       # y/n: Madagascar spelling
NONE_WORD = "none"          # job-file spelling of "no value" for allow_none parameters
_FALSE = {"false", "no", "n", "off", "0"}


class VectorRef(str):
    """An item of a vectors parameter declared suffix=True: 'NAME' or 'NAME:suffix'.

    It is the text as written (so it prints and writes back unchanged), with
    .name (the vector, checked against the stream) and .suffix (str or None).
    """

    @property
    def name(self) -> str:
        return self.partition(":")[0]

    @property
    def suffix(self) -> str | None:
        name, sep, suffix = self.partition(":")
        return suffix if sep else None


@dataclass(frozen=True)
class Param:
    """A module parameter.

    type  int | float | str | bool
          ints | floats | strs
                    comma-separated values (or a list), e.g. gain_clip=0.5,2;
                    convert to list[int] / list[float] / list[str]
          keys      comma-separated attribute names (or a list); a leading '-'
                    is allowed for descending sort keys; converts to list[str]
          expr      expression over attributes (see wiz.expr); converts to Expr
          selector  trace selectors (see wiz.select), ';'-separated; converts to
                    list[Selector]
          path      file path; relative paths are resolved against the job's directory
          vector    name of a vector that must exist in the incoming stream
          vectors   comma-separated vector names (or a list), each must exist;
                    with suffix=True an item may be NAME:suffix (e.g. MODEL:hilbert):
                    NAME is checked against the stream and the item converts to a
                    VectorRef keeping the suffix
    actions   the module actions this parameter applies to (None = all)
    multiple  may be given several times (key=a key=b); the value is then a list
              of all occurrences (selectors from all occurrences are concatenated)
    table     name of the table this parameter is a column of: one value per row,
              one row per line in a job file; the value is a list (one entry per
              row). required means required in every row; a row without an
              optional column gets the default
    allow_none  the value may be "no value": `none` in a job file, None from
              Python; converts to None (overriding a default)
    suffix    vectors only: items may carry a ':suffix'
    common    accepted by every module (declared once in COMMON_PARAMS)
    units     units of the value, e.g. "ms" (documentation and editors only)
    refers    "attribute" or "vector" for a str parameter naming one that must
              exist in the stream (editors complete it; types keys, vector and
              vectors imply it)
    """
    name: str
    type: str
    default: Any = None
    required: bool = False
    choices: tuple | None = None
    help: str = ""
    actions: tuple[str, ...] | None = None
    multiple: bool = False
    table: str | None = None
    allow_none: bool = False
    suffix: bool = False
    common: bool = False
    units: str | None = None
    refers: str | None = None

    def __post_init__(self):
        if self.refers not in (None, "attribute", "vector"):
            raise WizError(f"parameter {self.name!r}: refers must be 'attribute', "
                           f"'vector' or None, got {self.refers!r}")
        if not self.name.isidentifier():
            raise WizError(f"invalid parameter name {self.name!r}")
        if self.type not in PARAM_TYPES:
            raise WizError(f"parameter {self.name!r}: unknown type {self.type!r}, "
                           f"expected one of {list(PARAM_TYPES)}")
        if self.choices is not None:
            object.__setattr__(self, "choices", tuple(self.choices))
        if self.actions is not None:
            object.__setattr__(self, "actions", tuple(self.actions))
        if self.suffix and self.type != "vectors":
            raise WizError(f"parameter {self.name!r}: suffix=True needs type 'vectors'")
        if self.table is not None:
            if not self.table.isidentifier():
                raise WizError(f"parameter {self.name!r}: invalid table name {self.table!r}")
            if self.multiple:
                raise WizError(f"parameter {self.name!r}: a table column cannot also be "
                               f"multiple=True (it already takes one value per row)")

    def applies_to(self, action: str | None) -> bool:
        return self.actions is None or action in self.actions

    def describe(self) -> dict:
        """JSON-serializable descriptor ($defs/param in docs/descriptor.schema.json).

        functions: for selector parameters, the selector functions and their
        arguments; None for other types.
        """
        return {"name": self.name, "type": self.type, "default": _jsonable(self.default),
                "required": self.required,
                "choices": _jsonable(self.choices),
                "units": self.units,
                "help": self.help,
                "actions": list(self.actions) if self.actions is not None else None,
                "multiple": self.multiple, "table": self.table,
                "allow_none": self.allow_none, "suffix": self.suffix, "common": self.common,
                "refers": self.refers,
                "functions": (copy.deepcopy(SELECTOR_FUNCTIONS) if self.type == "selector"
                              else None)}

    def convert_all(self, value, module: str = "?", base_dir=None):
        """convert(), applied to each occurrence (multiple=True) or row (table=).

        Table rows given as None get the default.
        """
        if self.table is not None:
            rows = list(value) if isinstance(value, (list, tuple)) else [value]
            default = (self.convert(self.default, module, base_dir)
                       if self.default is not None else None)
            out = []
            for i, v in enumerate(rows):
                try:
                    out.append(default if v is None else self.convert(v, module, base_dir))
                except ParamError as e:
                    e.index = i
                    raise
            return out
        if not self.multiple:
            return self.convert(value, module, base_dir)
        occurrences = list(value) if isinstance(value, (list, tuple)) else [value]
        out = []
        for i, v in enumerate(occurrences):
            try:
                c = self.convert(v, module, base_dir)
            except ParamError as e:
                e.index = i
                raise
            out.extend(c) if isinstance(c, list) else out.append(c)
        return out

    def convert(self, value, module: str = "?", base_dir=None):
        """Type-check and convert a user value (Python object or job-file string)."""
        def fail(why: str, offset: int | None = None):
            raise ParamError(module, self.name, f"parameter {self.name!r}: {why}",
                             at_value=True, offset=offset)

        if self.allow_none and (value is None or (
                isinstance(value, str) and value.strip().lower() == NONE_WORD)):
            return None
        t = self.type
        if t in _LIST_TYPES:
            item_type, what = _LIST_TYPES[t]
            if isinstance(value, str):
                items = [v.strip() for v in value.split(",")]
            elif isinstance(value, (list, tuple)):
                items = list(value)
            else:
                items = [value]
            if not items or items == [""]:
                fail(f"expected comma-separated {what}, got {value!r}")
            out, pos = [], 0
            for item in items:
                if isinstance(item, str) and not item.strip():
                    fail(f"empty item in {value!r}", pos if isinstance(value, str) else None)
                try:
                    out.append(Param(self.name, item_type).convert(item, module))
                except ParamError as e:
                    msg = e.msg.split(": ", 1)[1].replace("expected", "expected each item to be", 1)
                    fail(msg, pos if isinstance(value, str) else None)
                pos += len(str(item)) + 1
            value = out
        elif t == "int":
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
        elif t == "expr":
            if not isinstance(value, Expr):
                if not isinstance(value, str):
                    fail(f"expected an expression string, got {value!r}")
                try:
                    value = Expr(value)
                except ExprError as e:
                    fail(e.msg, e.offset)
        elif t == "path":
            if not isinstance(value, (str, Path)) or not str(value).strip():
                fail(f"expected a file path, got {value!r}")
            value = Path(str(value).strip()).expanduser()
            if base_dir is not None and not value.is_absolute():
                value = Path(base_dir) / value
        elif t in ("vector", "vectors"):
            if t == "vector":
                names = [value.strip()] if isinstance(value, str) else None
            elif isinstance(value, str):
                names = [v.strip() for v in value.split(",") if v.strip()]
            elif isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
                names = [v.strip() for v in value]
            else:
                names = None
            if not names:
                fail(f"expected {'a vector name' if t == 'vector' else 'vector names'}, "
                     f"got {value!r}")
            for v in names:
                name, sep, suffix = v.partition(":")
                if sep and not self.suffix:
                    fail(f"{v!r}: this parameter takes plain vector names (no ':suffix')")
                if not is_vector_name(name):
                    fail(f"{name!r} is not a vector name (upper case: [A-Z][A-Z0-9_]*)")
                if sep and (not suffix or any(c in suffix for c in " \t,")):
                    fail(f"{v!r}: empty or invalid suffix after ':'")
            dups = sorted({v for v in names if names.count(v) > 1})
            if dups:
                fail(f"vector(s) listed more than once: {', '.join(dups)}")
            if self.suffix:
                names = [VectorRef(v) for v in names]
            value = names[0] if t == "vector" else names
        elif t == "selector":
            items = value if isinstance(value, (list, tuple)) else [value]
            sels = []
            for item in items:
                if isinstance(item, Selector):
                    sels.append(item)
                elif isinstance(item, str):
                    try:
                        sels.extend(parse_selectors(item))
                    except SelectorError as e:
                        fail(e.msg, e.offset)
                else:
                    fail(f"expected a selector string, got {item!r}")
            if not sels:
                fail("selector is empty")
            value = sels
        else:  # str
            if not isinstance(value, str):
                fail(f"expected a string, got {value!r}")

        if self.choices is not None:
            bad = ([v for v in value if v not in self.choices] if t in _LIST_TYPES
                   else [value] if value not in self.choices else [])
            if bad:
                fail(f"{bad[0]!r} is not one of {list(self.choices)}")
        return value


class Module:
    """Base class for flow modules.

    Subclasses set the class attributes below and implement:
      sources       validate(None) -> StreamInfo and generate() -> Iterable[Gather]
      other modules validate(info) -> StreamInfo and process(gather) -> Iterable[Gather],
                    plus finish() -> Iterable[Gather] if they buffer gathers
    Configured values are in self.values (name -> converted value), the chosen
    action in self.action. Modules built from a job file carry self.origin.
    Flow.validate() sets self.flow and self.step (0-based position).
    Modules that hold resources (open files, writers) release them in abort(),
    which Flow.run() calls on every module when a run fails.
    """
    name: ClassVar[str] = ""
    help: ClassVar[str] = ""
    params: ClassVar[tuple[Param, ...]] = ()
    actions: ClassVar[tuple[str, ...]] = ()
    # one-line help per action (job syntax `MODULE ACTION ...`); the module help otherwise
    action_help: ClassVar[dict[str, str]] = {}
    # job-file examples, one module each (table rows on indented lines); with
    # actions, each starts with "NAME ACTION". The first one per action is quoted
    # in errors and fills the placeholders of the editor snippet.
    examples: ClassVar[tuple[str, ...]] = ()
    trace_behavior: ClassVar[str] = "1:1"
    requires_gathers: ClassVar[bool] = False
    is_source: ClassVar[bool] = False
    origin: Origin | None = None
    flow = None
    step: int | None = None
    base_dir = None
    static: bool = False        # set by Flow.validate(static=True); see the module docstring

    def __init__(self, action: str | None = None, /, *, base_dir=None, **values):
        self.action: str | None = None
        self.values: dict[str, Any] = {}
        self.configure(action, base_dir=base_dir, **values)

    def __repr__(self) -> str:
        args = [repr(self.action)] if self.action else []
        args += [f"{k}={v!r}" for k, v in self.values.items() if v is not None]
        return f"{type(self).__name__}({', '.join(args)})"

    @property
    def label(self) -> str:
        """Module name plus action, as written in a job file."""
        return f"{self.name} {self.action}" if self.action else self.name

    def job_line(self) -> str:
        """The configured module written back in job syntax (defaults included).

        Repeatable parameters are written once per value (selectors as one value);
        table rows follow on indented lines, one row per line.
        """
        declared = {p.name: p for p in self.all_params()}
        parts = [self.label]
        tables: dict[str, list[list[str]]] = {}
        for k, v in self.values.items():
            p = declared.get(k)
            if v is None:
                if p is not None and p.allow_none and p.default is not None:
                    parts.append(f"{k}={NONE_WORD}")     # explicitly no value
                continue
            if p is not None and p.table is not None:
                rows = tables.setdefault(p.table, [[] for _ in v])
                for row, x in zip(rows, v):
                    if x is not None:
                        row.append(f"{k}={format_value(x)}")
            elif p is not None and p.multiple and not (v and isinstance(v[0], Selector)):
                parts += [f"{k}={format_value(x)}" for x in v]
            else:
                parts.append(f"{k}={format_value(v)}")
        lines = [" ".join(parts)]
        for rows in tables.values():
            lines += ["    " + " ".join(row) for row in rows]
        return "\n".join(lines)

    def behavior(self) -> str:
        """Trace behavior of this configured module (may depend on its parameters).

        The class attribute trace_behavior is the default; modules whose behavior
        depends on parameters override this method (see behavior_is_param_dependent).
        """
        return self.trace_behavior

    def behavior_label(self) -> str:
        """behavior() as shown to people, e.g. "transform (forward)"."""
        return self.behavior()

    @classmethod
    def behavior_is_param_dependent(cls) -> bool:
        return cls.behavior is not Module.behavior

    def max_wiz_id(self) -> int | None:
        """Sources: the largest wiz_id this source can produce (None: unknown), so
        the flow can hand out fresh ids above it (Flow.new_ids). Called when a run
        starts, never during static validation."""
        return None

    @classmethod
    def all_params(cls) -> tuple[Param, ...]:
        """The module's own parameters plus those every module accepts (drop=)."""
        return tuple(cls.params) + COMMON_PARAMS

    @property
    def log(self) -> logging.Logger:
        """Logger whose messages go to the flow's stderr output and log file."""
        return logging.getLogger(f"wiz.flow.{self.name}")

    # -- description ----------------------------------------------------------
    @classmethod
    def describe(cls) -> dict:
        """JSON-serializable descriptor ($defs/module in docs/descriptor.schema.json).

        params lists every parameter; for modules with actions, action_params
        lists, per action, the parameters that action takes (in declaration order).
        """
        params = cls.all_params()
        return {"name": cls.name, "help": cls._help_text(),
                "actions": list(cls.actions),
                "action_help": {a: cls._help_text(a) for a in cls.actions},
                "examples": list(cls.examples),
                "params": [p.describe() for p in params],
                "action_params": {a: [p.describe() for p in params if p.applies_to(a)]
                                  for a in cls.actions},
                "trace_behavior": cls.trace_behavior,
                "behavior_param_dependent": cls.behavior_is_param_dependent(),
                "requires_gathers": cls.requires_gathers,
                "is_source": cls.is_source,
                "source": module_source(cls)}

    @classmethod
    def examples_for(cls, action: str | None = None) -> list[str]:
        """The examples of one action (every example if action is None)."""
        if action is None:
            return list(cls.examples)
        return [e for e in cls.examples if e.split()[1:2] == [action]]

    @classmethod
    def suggest(cls, action: str | None, key: str, value) -> str | None:
        """For an unknown parameter key=value: the key=value text the user
        probably meant (offered in the error and as an editor quick fix), or None."""
        return None

    @classmethod
    def suggest_word(cls, action: str | None, word: str) -> str | None:
        """For a bare word where key=value belongs (`traces delete MODEL`): the
        key=value meant, when the action has exactly one required parameter."""
        required = [p for p in cls.params if p.required and p.applies_to(action)]
        if len(required) == 1:
            return f"{required[0].name}={word}"
        return None

    @classmethod
    def _help_text(cls, action: str | None = None) -> str:
        if action is not None and action in cls.action_help:
            return cls.action_help[action]
        if cls.help:
            return cls.help
        doc = (cls.__doc__ or "").strip()
        return " ".join(doc.split("\n\n")[0].split()) if doc else ""

    # -- configuration --------------------------------------------------------
    def configure(self, action: str | None = None, /, *, base_dir=None, **values) -> None:
        """Check, convert and store the action and parameter values; apply defaults."""
        if self.actions:
            if action is None:
                raise WizError(f"{self.name}: missing action, expected one of "
                               f"{', '.join(self.actions)}")
            if action not in self.actions:
                close = difflib.get_close_matches(action, self.actions, n=1)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                raise WizError(f"{self.name}: unknown action {action!r}{hint}; "
                               f"actions are: {', '.join(self.actions)}")
        elif action is not None:
            raise WizError(f"{self.name}: takes no action, got {action!r}")

        params = self.all_params()
        declared = {p.name: p for p in params}
        for k in values:
            if k not in declared:
                close = difflib.get_close_matches(k, declared, n=1)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                fix = None if close else self.suggest(action, k, values[k])
                if fix is not None:
                    raise ParamError(self.name, k, f"unknown parameter {k!r}; did you mean "
                                                   f"{fix}?", fix=fix)
                known = ", ".join(p.name for p in params
                                  if p.applies_to(action)) or "none"
                raise ParamError(self.name, k, f"unknown parameter {k!r}{hint}; "
                                               f"parameters are: {known}")
            if values[k] is not None and not declared[k].applies_to(action):
                raise ParamError(self.name, k, f"parameter {k!r} is not used by "
                                               f"'{self.name} {action}'")
        out = {}
        for p in params:
            if not p.applies_to(action):
                out[p.name] = None
            elif p.name in values and (values[p.name] is not None or p.allow_none):
                out[p.name] = p.convert_all(values[p.name], self.name, base_dir)
            elif p.required:
                what = f"'{self.name} {action}'" if action else self.name
                example = self.examples_for(action)[:1]
                raise ParamError(self.name, p.name,
                                 f"missing required parameter {p.name!r}"
                                 + (f" for {what}" if action else "")
                                 + (f"; e.g. {example[0].splitlines()[0]}" if example else ""))
            elif p.table is not None:
                out[p.name] = None      # filled row by row in _check_tables
            else:
                out[p.name] = (p.convert_all(p.default, self.name, base_dir)
                               if p.default is not None else None)
        self.base_dir = base_dir
        self._check_tables(params, action, out)
        self.action = action
        self.values = out

    def _check_tables(self, params, action, out: dict) -> None:
        """Every given column of a table has one value per row; columns not given
        get their default in every row. A table with no column given stays None."""
        tables: dict[str, list[Param]] = {}
        for p in params:
            if p.table is not None and p.applies_to(action):
                tables.setdefault(p.table, []).append(p)
        for table, cols in tables.items():
            given = [p for p in cols if out[p.name] is not None]
            if not given:
                continue
            nrows = len(out[given[0].name])
            for p in given[1:]:
                n = len(out[p.name])
                if n != nrows:
                    names = ", ".join(c.name for c in cols)
                    raise ParamError(self.name, p.name,
                                     f"parameter {p.name!r}: {n} value{'s' * (n != 1)} for "
                                     f"{nrows} row{'s' * (nrows != 1)} of table {table!r} "
                                     f"({names})", at_value=True)
            for p in cols:
                if out[p.name] is None:
                    out[p.name] = p.convert_all([None] * nrows, self.name, self.base_dir)

    # -- validation -----------------------------------------------------------
    def check_input(self, info: StreamInfo | None) -> None:
        """Generic checks on the input stream, run by Flow before validate().

        Also checks that every attribute and vector used by an expr parameter
        exists, and that every vector/vectors parameter names existing vectors
        (drop= is checked against the module's output instead, by the Flow).
        """
        if info is None:
            return
        if self.requires_gathers and not info.grouped:
            raise WizError("requires gathers, but its input is ungrouped chunks of "
                           "traces; add a sort before it so traces are grouped by a "
                           "primary key")
        for p in self.params:
            e = self.values.get(p.name)
            if e is None:
                continue
            if p.type == "expr":
                missing = info.missing(e.attributes)
                if missing:
                    have = ", ".join(sorted(info.attributes)) or "none"
                    raise ParamError(self.name, p.name,
                                     f"parameter {p.name!r}: unknown attribute(s) "
                                     f"{', '.join(missing)}; the input stream has: {have}",
                                     at_value=True)
                self.require_vectors(info, e.vectors, param=p.name)
            elif p.type == "vector":
                self.require_vectors(info, [e], param=p.name)
            elif p.type == "vectors":
                self.require_vectors(info, [v.partition(":")[0] for v in e], param=p.name)

    def require_vectors(self, info: StreamInfo, names: Iterable[str],
                        param: str | None = None) -> None:
        """Raise if a vector is not in the stream (naming who removed it, if known)."""
        for n in names:
            if n not in info.vectors:
                msg = info.vector_problem(n)
                if param is None:
                    raise WizError(msg)
                raise ParamError(self.name, param, f"parameter {param!r}: {msg}",
                                 at_value=True)

    def warn(self, msg: str, param: str | None = None, at_value: bool = False) -> None:
        """Report a validation warning, located at param (its value if at_value)
        or at the module. Collected in flow.warnings; logged if not in a flow."""
        exc = ParamError(self.name, param, msg, at_value=at_value) if param else None
        o = self.origin
        if o is not None:
            line, col = o.locate(exc)
            w = JobWarning(self.name, msg, o.path, line, col, o.span(exc), (self.step or 0) + 1)
        else:
            w = JobWarning(self.name, msg, step=(self.step or 0) + 1)
        if self.flow is not None:
            self.flow.warnings.append(w)
        else:
            self.log.warning("%s: warning: %s", self.name, msg)

    def require_attributes(self, info: StreamInfo, names: Iterable[str],

                           param: str | None = None) -> None:
        """Raise if any of names (leading '-' ignored) is not in the stream.

        Pass param= to point job-file errors at that parameter's value.
        """
        missing = info.missing(names)
        if missing:
            have = ", ".join(sorted(info.attributes)) or "none"
            msg = f"unknown attribute(s) {', '.join(missing)}; the input stream has: {have}"
            if param is None:
                raise WizError(msg)
            raise ParamError(self.name, param, f"parameter {param!r}: {msg}", at_value=True)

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

    def abort(self) -> None:
        """Release resources after a failed run (e.g. delete partial output)."""


COMMON_PARAMS: tuple[Param, ...] = (
    Param("drop", "vectors", common=True,
          help="vectors to remove from the stream after this module"),
)


def _jsonable(v):
    """A parameter default or choice as plain JSON data (tuples become lists,
    paths and other objects their text)."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return str(v)


def format_value(v) -> str:

    """A configured parameter value written back in job syntax."""
    if isinstance(v, bool):
        text = "true" if v else "false"
    elif isinstance(v, (list, tuple)):
        sep = "; " if v and isinstance(v[0], Selector) else ","
        text = sep.join(map(str, v))
    else:
        text = repr(v) if isinstance(v, float) else str(v)
    if _bare_ok(text):
        return text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _bare_ok(text: str) -> bool:
    """True if text can be written unquoted: blanks only inside balanced parentheses."""
    depth = 0
    for c in text:
        if c in '"#' or (c in " \t" and depth == 0):
            return False
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return False
    return bool(text) and depth == 0 and not text.endswith("\\")


# ----------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------
_REGISTRY: dict[str, type[Module]] = {}
BUILTIN = "builtin"
_loading_source: list[str] = []     # package of the plugin being loaded (see plugins.py)


def module_source(cls: type[Module]) -> str:
    """Package a module comes from: 'builtin' for wiz's own, else the plugin's
    distribution (or top-level package) name."""
    src = cls.__dict__.get("_source")
    if src:
        return src
    top = cls.__module__.split(".")[0]
    return BUILTIN if top == "wiz" else top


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
    reserved = RESERVED_PARAMS.intersection(names)
    if reserved:
        raise WizError(f"{cls.name}: parameter name(s) {sorted(reserved)} are reserved")
    for a in cls.actions:
        if not a.isidentifier():
            raise WizError(f"{cls.name}: action {a!r} must be a valid identifier")
    for p in cls.params:
        if p.common:
            raise WizError(f"{cls.name}: parameter {p.name!r}: common parameters are "
                           f"declared in COMMON_PARAMS only")
        bad = [a for a in p.actions or () if a not in cls.actions]
        if bad:
            raise WizError(f"{cls.name}: parameter {p.name!r} names undeclared action(s) {bad}")
        if p.default is not None:
            p.convert_all(p.default, cls.name)  # catch bad defaults at import time
    other = _REGISTRY.get(cls.name)
    if other is not None and other is not cls:
        raise WizError(f"module name {cls.name!r} already registered by "
                       f"{other.__module__}.{other.__qualname__}")
    if _loading_source:
        cls._source = _loading_source[-1]
    _REGISTRY[cls.name] = cls
    return cls


def get_module(name: str) -> type[Module]:
    try:
        return _REGISTRY[name]
    except KeyError:
        from ..adapters import UNAVAILABLE

        u = UNAVAILABLE.get(name)
        if u is not None:
            what = {"su": "an SU program", "madagascar": "a Madagascar program"}.get(
                u.package, "an external program")
            if u.package is None:
                raise WizError(f"module {name!r}: its adapter descriptor {u.path} is "
                               f"invalid: {u.reason}") from None
            raise WizError(f"module {name!r} is an adapter for {what} that is not "
                           f"installed: {u.reason}") from None
        close = difflib.get_close_matches(name, _REGISTRY, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        raise WizError(f"unknown module {name!r}{hint}") from None


def list_modules() -> list[type[Module]]:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]
