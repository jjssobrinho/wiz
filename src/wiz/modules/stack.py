"""The `stack` module: one trace per gather, after SU's sustack, keeping every
attribute.

Samples are summed and each one divided by (number of non-zero values
stacked)**normpow, as sustack does (normpow=0: no division), on every vector.
Attributes are reduced, not dropped: a value shared by every trace of the
gather is kept exactly; one that varies is reduced by a rule (mean, median,
min, max, first, last, sum), by default mean for floats and first for integers
(sustack keeps the first trace's header). As sustack, nhs is the fold, tracl
counts the output traces and offset is 0 (stacking on offset keeps it); unlike
sustack, the fold adds up the nhs of every stacked trace (sustack only the
first's). The stacked trace gets a fresh wiz_id.
"""
from __future__ import annotations

import numpy as np

from ..runtime import Module, Param, register_module
from ..runtime.errors import ParamError
from ..runtime.gather import Gather

RULES = {
    "mean": lambda c: c.mean(),
    "median": np.median,
    "min": np.min,
    "max": np.max,
    "first": lambda c: c[0],
    "last": lambda c: c[-1],
    "sum": np.sum,
}
MANAGED = {"nhs": "the fold", "tracl": "the output trace count", "wiz_id": "managed by wiz"}
TYPES = {"i32": np.int32, "i64": np.int64, "f32": np.float32, "f64": np.float64}


@register_module
class Stack(Module):
    """Stack each gather to one trace (after SU's sustack), reducing every attribute."""
    name = "stack"
    trace_behavior = "reducing"
    requires_gathers = True
    examples = (
        "stack",
        "stack normpow=0 reduce=offset:max,wb_twt:median",
    )
    params = (
        Param("normpow", "float", default=1.0,
              help="divide each sample by the number of non-zero values stacked to this "
                   "power (0: no division), as sustack"),
        Param("reduce", "strs",
              help="name:rule for attributes that vary within a gather, rule one of "
                   f"{', '.join(RULES)} (default: mean for floats, first for integers; "
                   "offset is 0 unless given here)"),
    )

    def _fail(self, param, msg):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=param is not None)

    def validate(self, info):
        key = info.sort_keys[0].lstrip("-") if info.sort_keys else None
        if key is None or not info.grouped:
            self._fail(None, "stacks gathers, and the stream has none; add a sort (e.g. "
                             "sort keys=cdp,offset)")
        rules = {}
        for item in self.values["reduce"] or []:
            name, sep, rule = item.partition(":")
            name, rule = name.strip(), rule.strip()
            if not sep or rule not in RULES:
                self._fail("reduce", f"{item!r} is not name:rule with rule one of "
                                     f"{', '.join(RULES)}")
            if name in MANAGED:
                self._fail("reduce", f"{name} is set by stack ({MANAGED[name]})")
            if name == key:
                self._fail("reduce", f"{name} is the gather key (one value per gather)")
            if name in rules:
                self._fail("reduce", f"{name} given twice")
            rules[name] = rule
        self.require_attributes(info, rules, param="reduce")
        self.key = key
        out = info.replace(sort_keys=[info.sort_keys[0]], grouped=True)
        if "nhs" not in out.attributes:
            out.attributes["nhs"] = {"type": "i32", "created_by": "stack"}
        self.types = {n: TYPES[s["type"]] for n, s in out.attributes.items()}
        self.rules = {}
        for n, s in info.attributes.items():
            if n in MANAGED or n == key:
                continue
            if n in rules:
                self.rules[n] = rules[n]
            elif n == "offset":
                self.rules[n] = "zero"
            else:
                self.rules[n] = "mean" if s["type"].startswith("f") else "first"
        for n in ("nhs", "tracl", "wiz_id", "offset"):
            out.origins.pop(n, None)
        self.varied: dict[str, int] = {}
        self.ngathers = self.ntr = 0
        return out

    def _fold(self, g) -> int:
        if "nhs" not in g.headers:
            return g.ntr
        nhs = np.asarray(g.headers["nhs"], np.int64)
        return int(np.where(nhs != 0, nhs, 1).sum())

    def process(self, g):
        fold = self._fold(g)
        p = self.values["normpow"]
        vectors = {}
        for name, data in g.vectors.items():
            s = data.astype(np.float64).sum(axis=0)
            if p and fold != 1:
                nnz = np.count_nonzero(data, axis=0)
                s = np.where(nnz > 0, s / np.maximum(nnz, 1).astype(np.float64) ** p, s)
            vectors[name] = s[None, :].astype(data.dtype)
        headers = {}
        for n, col in g.headers.items():
            col = np.asarray(col)
            typ = self.types[n]
            if n == "nhs":
                v = fold
            elif n == "tracl":
                v = self.ngathers + 1
            elif n == "wiz_id":
                v = self.flow.new_ids(1)[0] if self.flow is not None else self.ngathers
            elif n == self.key or not col.size or np.all(col == col[0]):
                v = col[0] if col.size else 0
                if n == "offset" and self.rules.get(n) == "zero":
                    v = 0
            else:
                rule = self.rules[n]
                self.varied[n] = self.varied.get(n, 0) + 1
                v = 0 if rule == "zero" else RULES[rule](col.astype(np.float64) if rule in
                                                         ("mean", "median", "sum") else col)
            if np.dtype(typ).kind == "i" and isinstance(v, (float, np.floating)):
                v = np.rint(v)
            headers[n] = np.array([v], dtype=typ)
        if "nhs" not in headers:
            headers["nhs"] = np.array([fold], np.int32)
        self.ngathers += 1
        self.ntr += g.ntr
        yield Gather(g.key, headers, vectors)

    def finish(self):
        self.log.info("%s: %d traces stacked into %d (normpow=%g)", self.name, self.ntr,
                      self.ngathers, self.values["normpow"])
        if self.varied:
            shown = ", ".join(f"{n} ({'set to 0' if self.rules[n] == 'zero' else self.rules[n]}"
                              f", {k} gathers)" for n, k in sorted(self.varied.items()))
            self.log.info("%s: attributes varying within gathers, reduced: %s", self.name,
                          shown)
        return ()
