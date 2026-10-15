"""Errors that point back at module parameters and job-file positions."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..dataset import WizError


class ParamError(WizError):
    """A problem with one parameter of one module.

    msg      message without the module prefix
    param    parameter name, or None if the problem is not about one parameter
    at_value True if the value is at fault (else the parameter name itself)
    offset   0-based position inside the value, when known (e.g. expressions)
    index    which occurrence of a repeatable parameter is at fault
    fix      text to replace the whole key=value with (an editor quick fix)
    """

    def __init__(self, module: str, param: str | None, msg: str, *,
                 at_value: bool = False, offset: int | None = None, index: int = 0,
                 fix: str | None = None):
        super().__init__(f"{module}: {msg}")
        self.module, self.param, self.msg = module, param, msg
        self.at_value, self.offset, self.index = at_value, offset, index
        self.fix = fix


@dataclass(frozen=True)
class Span:
    """A token's place in a job file: 1-based line and columns, end_col exclusive."""
    line: int
    col: int
    end_col: int


class JobError(WizError):
    """An error located in a job file: 'demo.job:3:12: qcamp: message'.

    line, col  where the message points (e.g. inside an expression)
    span       the whole token at fault: the value for a bad value, the key for an
               unknown key, the module name for a module-level problem
    fix        (span, text): a suggested replacement of that part of the file
    """

    def __init__(self, path: str, line: int, col: int, module: str | None, msg: str,
                 span: Span | None = None, fix: tuple[Span, str] | None = None):
        prefix = f"{path}:{line}:{col}: " + (f"{module}: " if module else "")
        super().__init__(prefix + msg)
        self.path, self.line, self.col, self.module, self.msg = path, line, col, module, msg
        self.span = span if span is not None else Span(line, col, col + 1)
        self.fix = fix


@dataclass
class JobWarning:
    """A warning from validation (Module.warn), located like a JobError when the
    module came from a job file (path, line, col and span are None otherwise)."""
    module: str
    msg: str
    path: str | None = None
    line: int | None = None
    col: int | None = None
    span: Span | None = None
    step: int | None = None     # 1-based position in the flow

    def __str__(self) -> str:
        if self.path is None:
            return f"step {self.step} ({self.module}): {self.msg}"
        return f"{self.path}:{self.line}:{self.col}: {self.module}: {self.msg}"


@dataclass(frozen=True)
class RawValue:

    """A key=value as written in a job file, with 1-based positions."""
    text: str
    line: int
    col: int            # column of the value (of the opening quote if quoted)
    quoted: bool
    key_line: int
    key_col: int
    row: int = 0        # logical line within the module's block (0 = the module line)
    end_col: int = 0    # exclusive end of the value (after the closing quote)
    key_end_col: int = 0

    @property
    def span(self) -> Span:
        return Span(self.line, self.col, max(self.end_col, self.col + 1))

    @property
    def key_span(self) -> Span:
        return Span(self.key_line, self.key_col, max(self.key_end_col, self.key_col + 1))


@dataclass
class Origin:
    """Where a configured module came from in a job file."""
    path: str
    line: int
    col: int
    # every occurrence; for table parameters one entry per row (None: not given there)
    params: dict[str, list[RawValue | None]] = field(default_factory=dict)
    name_span: Span | None = None   # the module name
    end_line: int | None = None     # last line of the module's block

    def _value(self, exc: BaseException | None) -> RawValue | None:
        """The occurrence a ParamError is about, if it names a given parameter."""
        if isinstance(exc, ParamError) and exc.param in self.params:
            occ = self.params[exc.param]
            rv = occ[min(exc.index, len(occ) - 1)]
            if rv is None:
                rv = next(r for r in occ if r is not None)
            return rv
        return None

    def locate(self, exc: BaseException | None = None) -> tuple[int, int]:
        """Best (line, col) for an error: the parameter or value at fault, else the module."""
        rv = self._value(exc)
        if rv is not None:
            if exc.at_value:
                return rv.line, rv.col + int(rv.quoted) + (exc.offset or 0)
            return rv.key_line, rv.key_col
        return self.line, self.col

    def span(self, exc: BaseException | None = None) -> Span:
        """The token at fault: the value, the key, else the module name."""
        rv = self._value(exc)
        if rv is not None:
            return rv.span if exc.at_value else rv.key_span
        return self.name_span or Span(self.line, self.col, self.col + 1)

    def error(self, module: str, msg: str, exc: BaseException | None = None) -> "JobError":
        """A JobError about this module (or the part of it exc is about); a
        ParamError's fix replaces its whole key=value."""
        line, col = self.locate(exc)
        fix = None
        rv = self._value(exc)
        if rv is not None and exc.fix is not None and rv.key_line == rv.line:
            fix = (Span(rv.key_line, rv.key_col, max(rv.end_col, rv.col)), exc.fix)
        return JobError(self.path, line, col, module, msg, self.span(exc), fix)
