"""The `attributes` module: add, delete and rename trace attributes.

In a flow it edits gather headers as they pass. The same configured module can
also edit a dataset in place (apply_in_place, used by `wiz attr`): columns are
added/deleted/renamed without rewriting traces, computing new values in chunks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..dataset import DTYPES, PROTECTED, Dataset, WizError, cast_column, is_attribute_name
from ..runtime import Module, Param, StreamInfo, register_module
from ..runtime.errors import ParamError
from ..runtime.module import format_value

ADD, DELETE, RENAME = ("add",), ("delete",), ("rename",)


def load_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column text file (key value); '#' starts a comment.

    Returns (keys, values) sorted by key. Columns may be separated by blanks or commas.
    """
    try:
        lines = path.read_text().splitlines()
    except OSError as e:
        raise WizError(f"cannot read {path}: {e.strerror or e}") from None
    xs, ys = [], []
    for n, line in enumerate(lines, 1):
        body = line.split("#", 1)[0].replace(",", " ").split()
        if not body:
            continue
        try:
            if len(body) != 2:
                raise ValueError
            x, y = float(body[0]), float(body[1])
        except ValueError:
            raise WizError(f"{path}:{n}: expected two numbers (key value), "
                           f"got {line.strip()!r}") from None
        xs.append(x)
        ys.append(y)
    if not xs:
        raise WizError(f"{path}: no (key value) pairs found")
    xs, ys = np.array(xs), np.array(ys)
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    dup = xs[1:][xs[1:] == xs[:-1]]
    if len(dup):
        raise WizError(f"{path}: key {dup[0]:g} appears more than once")
    return xs, ys


@register_module
class Attributes(Module):
    """Add, delete or rename trace attributes."""
    name = "attributes"
    action_help = {
        "add": "Add an attribute: a constant, an expression over attributes, or values "
               "interpolated from a file.",
        "delete": "Delete attributes.",
        "rename": "Rename an attribute.",
    }
    examples = (
        "attributes add name=t_direct expr=abs(offset)/1.5 units=ms",
        "attributes add name=line value=1001 type=i32",
        "attributes add name=wb file=wb.txt key=cdp units=ms",
        "attributes delete names=wb_twt",
        "attributes rename from=offset to=dist",
    )
    actions = ("add", "delete", "rename")
    params = (
        Param("name", "str", required=True, actions=ADD, help="new attribute name"),
        Param("type", "str", default="f32", choices=tuple(DTYPES), actions=ADD,
              help="column type"),
        Param("units", "str", actions=ADD, help="units, e.g. ms or m"),
        Param("expr", "expr", actions=ADD, help="expression over attributes"),
        Param("value", "float", actions=ADD, help="constant value"),
        Param("file", "path", actions=ADD,
              help="two-column text file (key value), interpolated linearly at key="),
        Param("key", "str", actions=ADD, refers="attribute",
              help="attribute to interpolate file= at"),
        Param("names", "keys", required=True, actions=DELETE, help="attributes to delete"),
        Param("from", "str", required=True, actions=RENAME, refers="attribute",
              help="current name"),

        Param("to", "str", required=True, actions=RENAME, help="new name"),
        Param("overwrite", "bool", default=False, actions=ADD + RENAME,
              help="replace an existing attribute of the new name"),
    )

    # -- validation -----------------------------------------------------------

    @classmethod
    def suggest(cls, action, key, value):
        """`attributes add t2=offset/1.5` -> name=t2 expr=offset/1.5."""
        if action == "add" and is_attribute_name(key) and isinstance(value, str):
            return f"name={key} expr={format_value(value)}"
        return None
    def _fail(self, param, msg, at_value=True):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=at_value)

    def _check_target(self, info: StreamInfo, param: str, name: str) -> None:
        if not is_attribute_name(name):
            self._fail(param, f"{name!r} is not a valid attribute name (an identifier with "
                              f"at least one lower-case letter)")
        if name in PROTECTED:
            self._fail(param, f"{name!r} is managed by wiz and cannot be changed")
        if name in info.attributes and not self.values["overwrite"]:
            self._fail(param, f"attribute {name!r} already exists (set overwrite=true "
                              f"to replace it)")

    def validate(self, info):
        v = self.values
        out = info.replace()
        if self.action == "add":
            self._check_target(info, "name", v["name"])
            sources = [k for k in ("expr", "value", "file") if v[k] is not None]
            if len(sources) != 1:
                given = ", ".join(f"{k}=" for k in sources) or "none"
                raise ParamError(self.name, sources[1] if len(sources) > 1 else None,
                                 f"give exactly one of expr=, value=, file= (got {given})")
            if v["file"] is not None:
                if v["key"] is None:
                    self._fail(None, "file= needs key= (the attribute to interpolate at)")
                self.require_attributes(info, [v["key"]], param="key")
                try:
                    self.table = load_table(v["file"])
                except WizError as e:
                    self._fail("file", str(e))
            elif v["key"] is not None:
                self._fail("key", "key= is only used with file=")
            spec = {"type": v["type"], "created_by": "attributes add"}
            if v["units"]:
                spec["units"] = v["units"]
            out.attributes[v["name"]] = spec
            out.origins.pop(v["name"], None)        # new values, even with the same spec
            _invalidate_order(out, v["name"])
        elif self.action == "delete":
            for n in v["names"]:
                if n.startswith("-"):
                    self._fail("names", f"{n!r} is not a valid attribute name")
                if n in PROTECTED:
                    self._fail("names", f"{n!r} is managed by wiz and cannot be deleted")
            self.require_attributes(info, v["names"], param="names")
            for n in v["names"]:
                del out.attributes[n]
                _invalidate_order(out, n)
        else:
            old, new = v["from"], v["to"]
            if old in PROTECTED:
                self._fail("from", f"{old!r} is managed by wiz and cannot be renamed")
            self.require_attributes(info, [old], param="from")
            self._check_target(info, "to", new)
            if new != old:
                if new in out.attributes:
                    del out.attributes[new]
                    _invalidate_order(out, new)
                out.attributes = {(new if k == old else k): s for k, s in out.attributes.items()}
                if out.sort_keys:
                    out.sort_keys = [("-" if k.startswith("-") else "") + new
                                     if k.lstrip("-") == old else k for k in out.sort_keys]
        return out

    # -- computing ------------------------------------------------------------
    def needed(self) -> list[str]:
        """Attributes the new values are computed from."""
        v = self.values
        if v["expr"] is not None:
            return list(v["expr"].names)
        return [v["key"]] if v["file"] is not None else []

    def compute(self, headers, ntr: int) -> np.ndarray:
        """Values of the added attribute for ntr traces, cast to its type."""
        v = self.values
        if v["expr"] is not None:
            vals = v["expr"].evaluate(headers, ntr)
        elif v["value"] is not None:
            vals = np.full(ntr, v["value"])
        else:
            xs, ys = self.table
            vals = np.interp(np.asarray(headers[v["key"]], dtype=np.float64), xs, ys)
        return cast_column(v["name"], vals, v["type"])

    # -- in a flow --------------------------------------------------------------
    def process(self, g):
        v = self.values
        if self.action == "add":
            g.headers[v["name"]] = self.compute(g.headers, g.ntr)
        elif self.action == "delete":
            for n in v["names"]:
                del g.headers[n]
        elif v["from"] != v["to"]:
            g.headers[v["to"]] = g.headers.pop(v["from"])
        yield g

    # -- in place -----------------------------------------------------------------
    def apply_in_place(self, ds: Dataset, chunk: int = 100_000) -> None:
        """Apply the action to a dataset opened with mode 'r+'; traces are not rewritten."""
        from .io import dataset_stream_info

        info = dataset_stream_info(ds)
        self.check_input(info)
        out = self.validate(info)
        v = self.values
        if self.action == "add":
            need = self.needed()

            def chunks():
                for a in range(0, ds.ntr, chunk):
                    b = min(a + chunk, ds.ntr)
                    yield self.compute({n: np.asarray(ds.header(n)[a:b]) for n in need}, b - a)

            spec = out.attributes[v["name"]]
            ds.add_attribute_chunks(v["name"], chunks(), v["type"], units=spec.get("units"),
                                    created_by=spec["created_by"], overwrite=v["overwrite"])
        elif self.action == "delete":
            for n in v["names"]:
                ds.delete_attribute(n)
        elif v["from"] != v["to"]:
            if ds.has(v["to"]):
                ds.delete_attribute(v["to"])
            ds.rename_attribute(v["from"], v["to"])
        if (ds.sorted_by or None) != (out.sort_keys or None):
            ds.sorted_by = out.sort_keys
        ds.add_history(op="wiz attr", command=self.job_line())


def _invalidate_order(info: StreamInfo, name: str) -> None:
    """A changed or removed attribute ends the part of the sort order that is still true."""
    if not info.sort_keys:
        return
    keep = []
    for k in info.sort_keys:
        if k.lstrip("-") == name:
            break
        keep.append(k)
    info.sort_keys = keep or None
