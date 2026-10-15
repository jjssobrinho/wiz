"""The `list` module: print header values, per trace or per gather.

Also used by `wiz list DATASET keys=...`, which reads header columns only
(list_dataset); traces are never touched, so it is fast on big files.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from ..dataset import WizError, _tmp_sibling
from ..formatting import format_number, number_width
from ..runtime import Module, Param, register_module
from ..runtime.errors import ParamError
from ..select import combined_mask
from ..sorting import runs


@register_module
class List(Module):
    """Print attribute values per trace (or per gather); gathers pass through."""
    name = "list"
    examples = (
        "list keys=fldr,tracf,offset every=10",
        "list keys=fldr,offset gathers=true",
    )
    params = (
        Param("keys", "keys", required=True, help="attributes to print"),
        Param("every", "int", default=1,
              help="print every Nth trace (every Nth gather with gathers=true)"),
        Param("gathers", "bool", default=False,
              help="one line per gather: key, trace count, min and max of each other key"),
        Param("digits", "int", default=5,
              help="significant digits of floating-point values"),
        Param("file", "path", help="write to this file instead of stdout"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requires_gathers = self.values["gathers"]
        self._out = None
        self._tmp: Path | None = None
        self._n = 0          # traces (or gathers) seen, for every=

    def validate(self, info):
        keys = self.values["keys"]
        for k in keys:
            if k.startswith("-"):
                raise ParamError(self.name, "keys", f"parameter 'keys': {k!r}: a '-' prefix "
                                 f"has no meaning here", at_value=True)
        self.require_attributes(info, keys, param="keys")
        if self.values["every"] < 1:
            raise ParamError(self.name, "every", "parameter 'every': must be at least 1",
                             at_value=True)
        digits = self.values["digits"]
        if not 1 <= digits <= 17:
            raise ParamError(self.name, "digits", "parameter 'digits': must be between "
                             "1 and 17", at_value=True)
        f = self.values["file"]
        if f is not None and not f.parent.is_dir():
            raise ParamError(self.name, "file", f"parameter 'file': directory {f.parent} "
                             f"does not exist", at_value=True)
        types = {k: info.attributes[k]["type"] for k in keys}
        if self.values["gathers"]:
            kname = info.sort_keys[0].lstrip("-") if info.sort_keys else "key"
            ktype = info.attributes.get(kname, {}).get("type", "f64")
            cols = [(kname, number_width(ktype, digits)), ("ntr", 8)]
            # the key column already shows the gather key's value
            self.range_keys = [k for k in keys if k != kname]
            for k in self.range_keys:
                w = number_width(types[k], digits)
                cols += [(f"min({k})", w), (f"max({k})", w)]
        else:
            cols = [(k, number_width(types[k], digits)) for k in keys]
        self.columns = [(name, max(len(name), w)) for name, w in cols]
        return info.replace()

    # -- output ----------------------------------------------------------------
    def _line(self, cells) -> None:
        self._out.write("  ".join(c.rjust(w) for c, (_, w) in zip(cells, self.columns)).rstrip()
                        + "\n")

    def start(self) -> None:
        f = self.values["file"]
        if f is None:
            self._out = sys.stdout
        else:
            self._tmp = _tmp_sibling(f)
            self._out = self._tmp.open("w")
        self._line([name for name, _ in self.columns])

    def emit_traces(self, headers, ntr: int) -> None:
        """Lines for ntr traces (every Nth overall)."""
        every = self.values["every"]
        first = (-self._n) % every
        cols = [headers[k] for k in self.values["keys"]]
        digits = self.values["digits"]
        for i in range(first, ntr, every):
            self._line([format_number(c[i], digits) for c in cols])
        self._n += ntr

    def emit_gather(self, key, headers, ntr: int) -> None:
        """One line for a gather (every Nth gather)."""
        if self._n % self.values["every"] == 0:
            digits = self.values["digits"]
            cells = [format_number(key[0], digits) if key else "", str(ntr)]
            for k in self.range_keys:
                col = np.asarray(headers[k])
                cells += ([format_number(col.min(), digits), format_number(col.max(), digits)]
                          if ntr else ["", ""])
            self._line(cells)
        self._n += 1

    def end(self) -> None:
        if self._out is None:
            self.start()
        if self._tmp is not None:
            self._out.close()
            os.replace(self._tmp, self.values["file"])
            self._tmp = None
        else:
            self._out.flush()
        self._out = None

    # -- in a flow ---------------------------------------------------------------
    def process(self, g):
        if self._out is None:
            self.start()
        if self.values["gathers"]:
            self.emit_gather(g.key, g.headers, g.ntr)
        else:
            self.emit_traces(g.headers, g.ntr)
        yield g

    def finish(self):
        self.end()
        return ()

    def abort(self) -> None:
        if self._tmp is not None:
            self._out.close()
            self._tmp.unlink(missing_ok=True)
            self._tmp = None
        self._out = None


def list_dataset(path, select=None, chunk: int = 200_000, **params) -> None:
    """`wiz list`: list header values of a wiz dataset or SU file, columns only."""
    from .io import open_source, source_info

    m = List(**params)
    sels = Param("select", "selector", multiple=True).convert_all(select, "list") \
        if select is not None else []
    path = Path(path)
    if not path.exists():
        raise WizError(f"{path} does not exist")
    src = open_source(path)
    info = source_info(src)
    m.check_input(info)
    m.validate(info)
    for s in sels:
        m.require_attributes(info, [s.key], param="select")
    k0 = info.sort_keys[0].lstrip("-") if m.values["gathers"] else None
    names = list(dict.fromkeys(m.values["keys"] + [s.key for s in sels] + ([k0] if k0 else [])))
    cols = src.columns(names)
    idx = (np.flatnonzero(combined_mask(sels, cols, src.ntr)) if sels
           else np.arange(src.ntr))
    m.start()
    try:
        if k0:
            keys = np.asarray(cols[k0])[idx]
            for run in runs(keys):
                sub = idx[run]
                m.emit_gather((keys[run.start].item(),),
                              {k: np.asarray(cols[k])[sub] for k in m.values["keys"]}, len(sub))
        else:
            for a in range(0, len(idx), chunk):
                sub = idx[a:a + chunk]
                m.emit_traces({k: np.asarray(cols[k])[sub] for k in m.values["keys"]}, len(sub))
        m.end()
    except BaseException:
        m.abort()
        raise
