"""Safe arithmetic expressions over trace attributes.

    e = Expr("1000*sqrt((2*450)**2 + offset**2)/1500")
    e.names                      # ('offset',)
    e.evaluate(gather.headers, gather.ntr)   # float64 array, one value per trace

The source is parsed with ast and checked against a whitelist; evaluation is a
small interpreter over the checked tree (eval/compile are never used). Allowed:
numbers, attribute names, + - * / ** %, unary + -, comparisons (true = 1.0),
and calls to the functions in FUNCTIONS. Everything is computed in float64,
so integer attributes and huge powers behave (9**9**9 is inf, not a hang).
"""
from __future__ import annotations

import ast
import operator
from typing import Mapping

import numpy as np

from .dataset import WizError

MAX_LENGTH = 10_000
MAX_DEPTH = 100

# name -> (function, min args, max args)
FUNCTIONS = {
    "sqrt": (np.sqrt, 1, 1), "abs": (np.abs, 1, 1), "exp": (np.exp, 1, 1),
    "log": (np.log, 1, 1), "sin": (np.sin, 1, 1), "cos": (np.cos, 1, 1),
    "tan": (np.tan, 1, 1), "floor": (np.floor, 1, 1), "ceil": (np.ceil, 1, 1),
    "round": (np.round, 1, 2), "arctan2": (np.arctan2, 2, 2),
    "minimum": (np.minimum, 2, 2), "maximum": (np.maximum, 2, 2),
    "where": (np.where, 3, 3),
}
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
_FORBIDDEN = {
    ast.Attribute: "attribute access ('.') is not allowed",
    ast.Subscript: "indexing ('[...]') is not allowed",
    ast.Lambda: "lambda is not allowed",
    ast.IfExp: "'if ... else' is not allowed; use where(cond, a, b)",
    ast.BoolOp: "'and'/'or' are not allowed; combine comparisons with * or where()",
    ast.NamedExpr: "assignment (':=') is not allowed",
    ast.JoinedStr: "strings are not allowed",
    ast.ListComp: "comprehensions are not allowed",
    ast.SetComp: "comprehensions are not allowed",
    ast.DictComp: "comprehensions are not allowed",
    ast.GeneratorExp: "comprehensions are not allowed",
    ast.List: "lists are not allowed", ast.Tuple: "tuples are not allowed",
    ast.Set: "sets are not allowed", ast.Dict: "dicts are not allowed",
    ast.Starred: "'*' arguments are not allowed",
    ast.Await: "await is not allowed", ast.Yield: "yield is not allowed",
    ast.YieldFrom: "yield is not allowed",
}


class ExprError(WizError):
    """Invalid or unsafe expression. offset: 0-based char position in the source."""

    def __init__(self, msg: str, offset: int = 0):
        super().__init__(msg)
        self.msg = msg
        self.offset = offset


class Expr:
    def __init__(self, source: str):
        if not isinstance(source, str):
            raise ExprError(f"expression must be a string, got {type(source).__name__}")
        if len(source) > MAX_LENGTH:
            raise ExprError(f"expression longer than {MAX_LENGTH} characters")
        self.source = source
        body = source.lstrip()
        self._lead = len(source) - len(body)
        if not body.strip():
            raise ExprError("expression is empty")
        try:
            tree = ast.parse(body, mode="eval")
        except SyntaxError as e:
            # offset is 1-based; 0/None means "ran out of input": point at the end
            pos = e.offset - 1 if e.offset else len(body.rstrip())
            raise ExprError(f"invalid syntax: {e.msg}", self._lead + pos) from None
        except (RecursionError, MemoryError, ValueError):
            raise ExprError("expression is too deeply nested or malformed") from None
        self._body = body
        self._names: list[str] = []
        self._check(tree.body, 0)
        self._tree = tree.body

    def __repr__(self) -> str:
        return f"Expr({self.source!r})"

    def __str__(self) -> str:
        return self.source

    def __eq__(self, other) -> bool:
        return isinstance(other, Expr) and other.source == self.source

    def __hash__(self) -> int:
        return hash(self.source)

    @property
    def names(self) -> tuple[str, ...]:
        """Attribute names used, in order of first appearance."""
        return tuple(self._names)

    # -- checking -------------------------------------------------------------
    def _offset(self, node) -> int:
        col = getattr(node, "col_offset", 0) or 0
        # ast offsets are in UTF-8 bytes; convert to characters
        chars = len(self._body.encode()[:col].decode(errors="ignore"))
        return self._lead + chars

    def _fail(self, node, msg: str):
        raise ExprError(msg, self._offset(node))

    def _check(self, node, depth: int) -> None:
        if depth > MAX_DEPTH:
            self._fail(node, f"expression nested deeper than {MAX_DEPTH} levels")
        d = depth + 1
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                what = "strings" if isinstance(v, (str, bytes)) else repr(v)
                self._fail(node, f"{what} not allowed; only numbers")
        elif isinstance(node, ast.Name):
            self._check_name(node)
            if node.id in FUNCTIONS:
                self._fail(node, f"{node.id!r} is a function; call it as {node.id}(...)")
            if node.id not in self._names:
                self._names.append(node.id)
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                self._fail(node, f"operator {type(node.op).__name__} is not allowed; "
                                 f"use + - * / ** %")
            self._check(node.left, d)
            self._check(node.right, d)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY:
                what = "'not'" if isinstance(node.op, ast.Not) else "'~'"
                self._fail(node, f"{what} is not allowed")
            self._check(node.operand, d)
        elif isinstance(node, ast.Compare):
            for op in node.ops:
                if type(op) not in _COMPARE:
                    self._fail(node, f"comparison {type(op).__name__} is not allowed; "
                                     f"use == != < <= > >=")
            self._check(node.left, d)
            for c in node.comparators:
                self._check(c, d)
        elif isinstance(node, ast.Call):
            self._check_call(node, d)
        else:
            msg = _FORBIDDEN.get(type(node))
            if msg is None and isinstance(node, ast.FormattedValue):
                msg = "strings are not allowed"
            self._fail(node, msg or f"{type(node).__name__} is not allowed")

    def _check_name(self, node: ast.Name) -> None:
        if node.id.startswith("__"):
            self._fail(node, f"name {node.id!r} is not allowed")

    def _check_call(self, node: ast.Call, depth: int) -> None:
        f = node.func
        if not isinstance(f, ast.Name):
            self._fail(node, "only plain function calls like sqrt(x) are allowed")
        self._check_name(f)
        if f.id not in FUNCTIONS:
            self._fail(node, f"unknown function {f.id!r}; allowed: {', '.join(FUNCTIONS)}")
        if node.keywords:
            self._fail(node, f"{f.id}(): keyword arguments are not allowed")
        for a in node.args:
            if isinstance(a, ast.Starred):
                self._fail(a, "'*' arguments are not allowed")
        _, lo, hi = FUNCTIONS[f.id]
        n = len(node.args)
        if not lo <= n <= hi:
            want = str(lo) if lo == hi else f"{lo} or {hi}"
            self._fail(node, f"{f.id}() takes {want} argument{'s' * (hi > 1)}, got {n}")
        if f.id == "round" and n == 2 and _int_constant(node.args[1]) is None:
            self._fail(node.args[1], "round(): number of decimals must be an integer constant")
        for a in node.args:
            self._check(a, depth)

    # -- evaluation -----------------------------------------------------------
    def evaluate(self, headers: Mapping[str, np.ndarray], ntr: int) -> np.ndarray:
        """Evaluate for ntr traces; returns a new float64 array of shape (ntr,)."""
        missing = [n for n in self._names if n not in headers]
        if missing:
            raise ExprError(f"unknown attribute(s) {', '.join(missing)} in {self.source!r}")
        with np.errstate(all="ignore"):
            out = self._eval(self._tree, headers)
        out = np.asarray(out, dtype=np.float64)
        if out.shape != (ntr,):
            try:
                out = np.broadcast_to(out, (ntr,))
            except ValueError:
                raise ExprError(f"{self.source!r}: result has shape {out.shape}, "
                                f"expected ({ntr},)") from None
        return out.copy()  # never hand back a view of a header column

    def _eval(self, node, h):
        if isinstance(node, ast.Constant):
            return np.float64(node.value)
        if isinstance(node, ast.Name):
            return np.asarray(h[node.id], dtype=np.float64)
        if isinstance(node, ast.BinOp):
            return _BINOPS[type(node.op)](self._eval(node.left, h), self._eval(node.right, h))
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](self._eval(node.operand, h))
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, h)
            result = None
            for op, comp in zip(node.ops, node.comparators):
                right = self._eval(comp, h)
                r = _COMPARE[type(op)](left, right)
                result = r if result is None else np.logical_and(result, r)
                left = right
            return np.asarray(result, dtype=np.float64)
        if isinstance(node, ast.Call):
            fn = FUNCTIONS[node.func.id][0]
            if node.func.id == "round" and len(node.args) == 2:
                return fn(self._eval(node.args[0], h), _int_constant(node.args[1]))
            return fn(*(self._eval(a, h) for a in node.args))
        raise ExprError(f"internal error: unchecked node {type(node).__name__}")


def _int_constant(node) -> int | None:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if (isinstance(node, ast.Constant) and isinstance(node.value, int)
            and not isinstance(node.value, bool)):
        return sign * node.value
    return None
