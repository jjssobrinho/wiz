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
    """

    def __init__(self, module: str, param: str | None, msg: str, *,
                 at_value: bool = False, offset: int | None = None, index: int = 0):
        super().__init__(f"{module}: {msg}")
        self.module, self.param, self.msg = module, param, msg
        self.at_value, self.offset, self.index = at_value, offset, index


class JobError(WizError):
    """An error located in a job file: 'demo.job:3:12: qcamp: message'."""

    def __init__(self, path: str, line: int, col: int, module: str | None, msg: str):
        prefix = f"{path}:{line}:{col}: " + (f"{module}: " if module else "")
        super().__init__(prefix + msg)
        self.path, self.line, self.col, self.module, self.msg = path, line, col, module, msg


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


@dataclass
class Origin:
    """Where a configured module came from in a job file."""
    path: str
    line: int
    col: int
    # every occurrence; for table parameters one entry per row (None: not given there)
    params: dict[str, list[RawValue | None]] = field(default_factory=dict)

    def locate(self, exc: BaseException | None = None) -> tuple[int, int]:
        """Best (line, col) for an error: the parameter or value at fault, else the module."""
        if isinstance(exc, ParamError) and exc.param in self.params:
            occ = self.params[exc.param]
            rv = occ[min(exc.index, len(occ) - 1)]
            if rv is None:
                rv = next(r for r in occ if r is not None)
            if exc.at_value:
                return rv.line, rv.col + int(rv.quoted) + (exc.offset or 0)
            return rv.key_line, rv.key_col
        return self.line, self.col
