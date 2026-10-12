"""Trace selectors, evaluated on header columns before any trace is read.

    list(key, v1, v2, ...)          value is one of v1, v2, ...
    range(key, min, max[, step])    min <= value <= max, and (value - min) % step == 0

Several selectors are combined with AND: separate them with ';' or repeat the
select= parameter. Parsing uses ast (never eval); arguments must be one
attribute name followed by numbers.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np

from .dataset import WizError

KINDS = ("list", "range")

# The selector functions and their arguments, for descriptors (Param.describe)
# and editors. Argument types: "attribute" (a name) or "number".
FUNCTIONS: list[dict] = [
    {"name": "list", "signature": "list(key, v1, v2, ...)",
     "help": "value is one of v1, v2, ...",
     "args": [{"name": "key", "type": "attribute", "optional": False, "variadic": False},
              {"name": "values", "type": "number", "optional": False, "variadic": True}]},
    {"name": "range", "signature": "range(key, min, max[, step])",
     "help": "min <= value <= max, and (value - min) % step == 0",
     "args": [{"name": "key", "type": "attribute", "optional": False, "variadic": False},
              {"name": "min", "type": "number", "optional": False, "variadic": False},
              {"name": "max", "type": "number", "optional": False, "variadic": False},
              {"name": "step", "type": "number", "optional": True, "variadic": False}]},
]
assert tuple(f["name"] for f in FUNCTIONS) == KINDS



class SelectorError(WizError):
    """Invalid selector. offset: 0-based char position in the source text."""

    def __init__(self, msg: str, offset: int = 0):
        super().__init__(msg)
        self.msg, self.offset = msg, offset


@dataclass(frozen=True)
class Selector:
    kind: str                       # "list" or "range"
    key: str
    values: tuple                   # list: the values; range: (min, max) or (min, max, step)

    def __str__(self) -> str:
        return f"{self.kind}({self.key}, {', '.join(_fmt(v) for v in self.values)})"

    def mask(self, col) -> np.ndarray:
        """Boolean mask over a header column."""
        col = np.asarray(col)
        if self.kind == "list":
            return np.isin(col, np.asarray(self.values))
        lo, hi = self.values[0], self.values[1]
        m = (col >= lo) & (col <= hi)
        if len(self.values) == 3:
            step = self.values[2]
            exact = col.dtype.kind in "iu" and all(isinstance(v, int) for v in self.values)
            if exact:
                m &= (col - lo) % step == 0
            else:
                # tolerance follows the column's precision (float32 0.3 != 0.3)
                eps = np.finfo(col.dtype).eps if col.dtype.kind == "f" else np.finfo(float).eps
                tol = 8 * eps * max(1.0, abs(lo), abs(hi), step)
                r = np.mod(col.astype(np.float64) - lo, step)
                m &= (r <= tol) | (step - r <= tol)
        return m


def _fmt(v) -> str:
    return repr(v) if isinstance(v, float) else str(v)


def combined_mask(selectors, columns: dict, ntr: int) -> np.ndarray:
    """AND of all selector masks; columns maps key -> header column."""
    m = np.ones(ntr, dtype=bool)
    for s in selectors:
        m &= s.mask(columns[s.key])
    return m


def parse_selectors(text: str) -> list[Selector]:
    """Parse 'sel; sel; ...' into Selectors (empty parts are ignored)."""
    out, pos = [], 0
    for part in text.split(";"):
        body = part.strip()
        if body:
            out.append(_parse_one(body, pos + len(part) - len(part.lstrip())))
        pos += len(part) + 1
    if not out:
        raise SelectorError("selector is empty")
    return out


def _parse_one(src: str, base: int) -> Selector:
    def fail(msg, node=None):
        raise SelectorError(msg, base + (getattr(node, "col_offset", 0) if node else 0))

    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError as e:
        raise SelectorError(f"invalid selector {src!r}: {e.msg}",
                            base + (e.offset - 1 if e.offset else len(src))) from None
    except (RecursionError, MemoryError, ValueError):
        fail(f"invalid selector {src!r}")
    if not (isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name)
            and tree.func.id in KINDS):
        fail(f"expected list(key, ...) or range(key, min, max[, step]), got {src!r}", tree)
    kind = tree.func.id
    if tree.keywords:
        fail(f"{kind}(): keyword arguments are not allowed", tree)
    if not tree.args or not isinstance(tree.args[0], ast.Name):
        fail(f"{kind}(): first argument must be an attribute name", tree)
    key = tree.args[0].id
    if key.startswith("__"):
        fail(f"{kind}(): invalid attribute name {key!r}", tree.args[0])
    values = []
    for a in tree.args[1:]:
        v = _number(a)
        if v is None:
            fail(f"{kind}(): values must be numbers", a)
        values.append(v)
    if kind == "list" and not values:
        fail("list(): give at least one value", tree)
    if kind == "range":
        if len(values) not in (2, 3):
            fail(f"range(): expected range(key, min, max[, step]), got {len(values)} "
                 f"value{'s' * (len(values) != 1)}", tree)
        if values[0] > values[1]:
            fail(f"range(): min {_fmt(values[0])} is greater than max {_fmt(values[1])}", tree)
        if len(values) == 3 and values[2] <= 0:
            fail("range(): step must be positive", tree.args[3])
    return Selector(kind, key, tuple(values))


def _number(node):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)):
        return sign * node.value
    return None
