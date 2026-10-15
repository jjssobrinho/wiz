"""The `traces` module: compute, copy, rename and delete vectors."""
from __future__ import annotations

import numpy as np

from ..dataset import is_vector_name
from ..runtime import Module, Param, register_module
from ..runtime.module import format_value
from ..runtime.errors import ParamError

COMPUTE, COPY, RENAME, DELETE = ("compute",), ("copy",), ("rename",), ("delete",)


@register_module
class Traces(Module):
    """Compute, copy, rename or delete vectors (sample arrays) in the stream."""
    name = "traces"
    actions = ("compute", "copy", "rename", "delete")
    action_help = {
        "compute": "Compute a new vector from an expression over vectors and attributes.",
        "copy": "Copy a vector under a new name.",
        "rename": "Rename a vector.",
        "delete": "Delete vectors from the stream.",
    }
    examples = (
        "traces compute name=PRIM expr=TRACE-MODEL",
        "traces compute name=GAINED expr=TRACE*(offset/1000)**2",
        "traces copy from=TRACE to=RAW",
        "traces rename from=MODEL to=MULT",
        "traces delete names=MODEL",
    )
    params = (
        Param("name", "str", required=True, actions=COMPUTE, help="vector to create"),
        Param("expr", "expr", required=True, actions=COMPUTE,
              help="expression over vectors (UPPER case) and attributes (lower case); "
                   "division by zero gives 0"),
        Param("from", "vector", required=True, actions=COPY + RENAME, help="source vector"),
        Param("to", "str", required=True, actions=COPY + RENAME, help="new vector name"),
        Param("names", "vectors", required=True, actions=DELETE, help="vectors to delete"),
        Param("overwrite", "bool", default=False, actions=COMPUTE + COPY + RENAME,
              help="replace an existing vector of the new name"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.zero_denominators = 0
        self.ntr = 0

    @classmethod
    def suggest(cls, action, key, value):
        """`traces compute PRIM=TRACE-MODEL` -> name=PRIM expr=TRACE-MODEL."""
        if action == "compute" and is_vector_name(key) and isinstance(value, str):
            return f"name={key} expr={format_value(value)}"
        return None

    def _new_name(self, info, param: str, name: str) -> None:
        if not is_vector_name(name):
            raise ParamError(self.name, param, f"parameter {param!r}: {name!r} is not a vector "
                             f"name (upper case: [A-Z][A-Z0-9_]*)", at_value=True)
        if name in info.vectors and not self.values["overwrite"]:
            raise ParamError(self.name, param, f"parameter {param!r}: vector {name} already "
                             f"exists (set overwrite=true to replace it)", at_value=True)

    def validate(self, info):
        v, out = self.values, info.replace()
        self.nt = info.nt
        if self.action == "compute":
            self._new_name(info, "name", v["name"])
            out.vectors[v["name"]] = {"type": "f32"}
            out.origins.pop(v["name"], None)        # new samples, even with the same spec
        elif self.action in ("copy", "rename"):
            if v["to"] != v["from"]:
                self._new_name(info, "to", v["to"])
            vecs = dict(out.vectors)
            if self.action == "rename":
                out.vectors = {(v["to"] if k == v["from"] else k): s for k, s in vecs.items()
                               if k != v["to"] or v["to"] == v["from"]}
            else:
                out.vectors[v["to"]] = dict(vecs[v["from"]])
            if v["to"] != v["from"]:
                out.origins.pop(v["to"], None)
        else:
            for n in v["names"]:
                del out.vectors[n]
            if not out.vectors:
                raise ParamError(self.name, "names", "parameter 'names': this would delete "
                                 "every vector; a stream needs at least one", at_value=True)
        return out

    def process(self, g):
        v = self.values
        if self.action == "compute":
            vals, nzero = v["expr"].evaluate_counted(g.headers, g.ntr, vectors=g.vectors,
                                                     nt=g.nt)
            self.zero_denominators += nzero
            g.vectors[v["name"]] = vals.astype(np.float32)
        elif self.action == "copy":
            g.vectors[v["to"]] = g.vectors[v["from"]].copy()
        elif self.action == "rename":
            if v["to"] != v["from"]:
                g.vectors = {(v["to"] if k == v["from"] else k): a
                             for k, a in g.vectors.items() if k != v["to"]}
        else:
            for n in v["names"]:
                del g.vectors[n]
        self.ntr += g.ntr
        yield g

    def finish(self):
        if self.action == "compute" and self.values["expr"].divides:
            n, name = self.zero_denominators, self.values["name"]
            msg = (f"{self.name}: {name}: {n} zero-denominator sample{'s' * (n != 1)} "
                   f"set to 0 ({self.ntr} traces)")
            if n:
                self.log.warning("%s", msg.replace(": ", ": warning: ", 1))
            else:
                self.log.info("%s", msg)
        return ()
