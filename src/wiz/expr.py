"""Safe arithmetic expressions over trace attributes and vectors.

    e = Expr("1000*sqrt((2*450)**2 + offset**2)/1500")
    e.attributes                 # ('offset',)
    e.evaluate(gather.headers, gather.ntr)   # float64 array, one value per trace

    d = Expr("(TRACE - MODEL) * scale")
    d.vectors, d.attributes      # ('TRACE', 'MODEL'), ('scale',)
    values, nzero = d.evaluate_counted(g.headers, g.ntr, vectors=g.vectors)  # (ntr, nt)

Names follow the dataset naming rules: upper-case names ([A-Z][A-Z0-9_]*) are
vectors, shape (ntr, nt); names with a lower-case letter are attributes, one
value per trace (broadcast as (ntr, 1) next to vectors).

The source is parsed with ast and checked against a whitelist; evaluation is a
small interpreter over the checked tree (eval/compile are never used). Allowed:
numbers, names, + - * / ** %, unary + -, comparisons (true = 1.0), and calls to
the functions in FUNCTIONS. Everything is computed in float64, so integer
attributes and huge powers behave (9**9**9 is inf, not a hang). Division (and
%) by zero gives 0; evaluate_counted() reports how many results that affected.
"""
from __future__ import annotations

import ast
import operator
from typing import Mapping

import numpy as np

from .dataset import WizError, is_attribute_name, is_vector_name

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
        self._divides = False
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
        """All names used (vectors and attributes), in order of first appearance."""
        return tuple(self._names)

    @property
    def attributes(self) -> tuple[str, ...]:
        """Attribute names used, in order of first appearance."""
        return tuple(n for n in self._names if not is_vector_name(n))

    @property
    def vectors(self) -> tuple[str, ...]:
        """Vector names used, in order of first appearance."""
        return tuple(n for n in self._names if is_vector_name(n))

    @property
    def divides(self) -> bool:
        """True if the expression contains / or % (which can meet a zero denominator)."""
        return self._divides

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
            if not (is_vector_name(node.id) or is_attribute_name(node.id)):
                self._fail(node, f"name {node.id!r} is neither a vector (upper case, e.g. "
                                 f"TRACE) nor an attribute (with a lower-case letter)")
            if node.id not in self._names:
                self._names.append(node.id)
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                self._fail(node, f"operator {type(node.op).__name__} is not allowed; "
                                 f"use + - * / ** %")
            if isinstance(node.op, (ast.Div, ast.Mod)):
                self._divides = True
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
    def evaluate(self, headers: Mapping[str, np.ndarray], ntr: int,
                 vectors: Mapping[str, np.ndarray] | None = None,
                 nt: int | None = None) -> np.ndarray:
        """Like evaluate_counted(), returning only the values."""
        return self.evaluate_counted(headers, ntr, vectors, nt)[0]

    def evaluate_counted(self, headers: Mapping[str, np.ndarray], ntr: int,
                         vectors: Mapping[str, np.ndarray] | None = None,
                         nt: int | None = None) -> tuple[np.ndarray, int]:
        """Evaluate for ntr traces; returns (new float64 array, zero-denominator count).

        The result has shape (ntr,) for expressions over attributes only, and
        (ntr, nt) when the expression uses a vector or nt is given. The count is
        the number of result values computed through a division (or %) by zero,
        which yields 0.
        """
        vectors = vectors or {}
        missing = [n for n in self.attributes if n not in headers]
        if missing:
            raise ExprError(f"unknown attribute(s) {', '.join(missing)} in {self.source!r}")
        missing = [n for n in self.vectors if n not in vectors]
        if missing:
            raise ExprError(f"unknown vector(s) {', '.join(missing)} in {self.source!r}")
        if self.vectors:
            nt = np.shape(vectors[self.vectors[0]])[1]
        shape = (ntr,) if nt is None else (ntr, nt)
        env = {}
        for n in self.attributes:
            col = np.asarray(headers[n], dtype=np.float64)
            env[n] = col if nt is None else col[:, None]
        for n in self.vectors:
            env[n] = np.asarray(vectors[n], dtype=np.float64)
        with np.errstate(all="ignore"):
            out, zero = self._eval(self._tree, env)
        out = np.asarray(out, dtype=np.float64)
        try:
            out = np.broadcast_to(out, shape)
            count = 0 if zero is None else int(np.count_nonzero(np.broadcast_to(zero, shape)))
        except ValueError:
            raise ExprError(f"{self.source!r}: result has shape {out.shape}, "
                            f"expected {shape}") from None
        return out.copy(), count  # never hand back a view of an input array

    def _eval(self, node, env):
        """(value, mask of values that went through a zero denominator, or None)."""
        if isinstance(node, ast.Constant):
            return np.float64(node.value), None
        if isinstance(node, ast.Name):
            return env[node.id], None
        if isinstance(node, ast.BinOp):
            (a, za), (b, zb) = self._eval(node.left, env), self._eval(node.right, env)
            zero = _either(za, zb)
            if isinstance(node.op, (ast.Div, ast.Mod)):
                den0 = np.asarray(b) == 0
                if np.any(den0):
                    res = _BINOPS[type(node.op)](a, np.where(den0, 1.0, b))
                    hit = np.broadcast_to(den0, np.shape(res))
                    return np.where(hit, 0.0, res), _either(zero, hit)
            return _BINOPS[type(node.op)](a, b), zero
        if isinstance(node, ast.UnaryOp):
            v, z = self._eval(node.operand, env)
            return _UNARY[type(node.op)](v), z
        if isinstance(node, ast.Compare):
            left, zero = self._eval(node.left, env)
            result = None
            for op, comp in zip(node.ops, node.comparators):
                right, z = self._eval(comp, env)
                zero = _either(zero, z)
                r = _COMPARE[type(op)](left, right)
                result = r if result is None else np.logical_and(result, r)
                left = right
            return np.asarray(result, dtype=np.float64), zero
        if isinstance(node, ast.Call):
            fn = FUNCTIONS[node.func.id][0]
            if node.func.id == "round" and len(node.args) == 2:
                v, z = self._eval(node.args[0], env)
                return fn(v, _int_constant(node.args[1])), z
            args = [self._eval(a, env) for a in node.args]
            if node.func.id == "where":
                # only the branch that is chosen counts: where(x == 0, 0, 1/x) is clean
                (c, zc), (a, za), (b, zb) = args
                za = np.zeros((), bool) if za is None else za
                zb = np.zeros((), bool) if zb is None else zb
                picked = np.where(c != 0, za, zb) if (za.any() or zb.any()) else None
                return fn(c != 0, a, b), _either(zc, picked)
            zero = None
            for _, z in args:
                zero = _either(zero, z)
            return fn(*(v for v, _ in args)), zero
        raise ExprError(f"internal error: unchecked node {type(node).__name__}")


def _either(a, b):
    """OR of two optional (broadcastable) masks."""
    if a is None:
        return b
    if b is None:
        return a
    return np.logical_or(a, b)


def _int_constant(node) -> int | None:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if (isinstance(node, ast.Constant) and isinstance(node.value, int)
            and not isinstance(node.value, bool)):
        return sign * node.value
    return None
