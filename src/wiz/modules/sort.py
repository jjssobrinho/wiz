"""The `sort` module and its fusion with `in`.

Three execution strategies for one logical operation:
  scope=gather            reorder traces inside each incoming gather (streaming)
  scope=all after `in`    fused by the planner: `in` reads traces in sorted order
  scope=all elsewhere     barrier: spill the stream to a temporary wiz dataset,
                          then re-read it in sorted order
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from ..dataset import DatasetWriter
from ..runtime import Fused, Gather, Module, Param, planner_rule, register_module
from ..runtime.errors import ParamError
from ..sorting import read_ordered, runs, sort_permutation
from .io import In


@register_module
class Sort(Module):
    """Sort traces by keys; the first key defines the gathers."""
    name = "sort"
    examples = (
        "sort keys=fldr,offset",
        "sort keys=fldr,-offset scope=gather",
    )
    trace_behavior = "barrier"
    params = (
        Param("keys", "keys", required=True,
              help="sort keys, '-' prefix for descending; the first key defines gathers"),
        Param("scope", "str", default="all", choices=("all", "gather"),
              help="all: sort the whole stream; gather: reorder inside each gather only"),
        Param("tmpdir", "path",
              help="directory for the temporary dataset of a full sort (default: system temp)"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requires_gathers = self.values["scope"] == "gather"
        self._tmp: Path | None = None
        self._writer: DatasetWriter | None = None

    def behavior(self) -> str:
        return "1:1" if self.values["scope"] == "gather" else "barrier"

    def validate(self, info):
        keys = self.values["keys"]
        self.require_attributes(info, keys, param="keys")
        tmpdir = self.values["tmpdir"]
        if tmpdir is not None and not tmpdir.is_dir():
            raise ParamError(self.name, "tmpdir", f"parameter 'tmpdir': {tmpdir} is not an "
                             f"existing directory", at_value=True)
        self.info = info
        sort_keys = list(keys)
        if self.values["scope"] == "gather":
            # the gathers keep their incoming key, so that key stays primary
            prim = info.sort_keys[0] if info.sort_keys else None
            if prim is None:
                sort_keys = None
            elif keys[0].lstrip("-") == prim.lstrip("-"):
                sort_keys = [prim] + keys[1:]
            else:
                sort_keys = [prim] + [k for k in keys if k.lstrip("-") != prim.lstrip("-")]
        return info.replace(sort_keys=sort_keys, grouped=True)

    # -- scope=gather ------------------------------------------------------------
    def process(self, g):
        if self.values["scope"] == "gather":
            yield g.subset(sort_permutation(g.headers, self.values["keys"]))
            return
        self._spill(g)

    # -- scope=all, barrier --------------------------------------------------------
    def _spill(self, g) -> None:
        if self._writer is None:
            info = self.info
            self._tmp = Path(tempfile.mkdtemp(prefix="wiz-sort-", dir=self.values["tmpdir"]))
            w = DatasetWriter(self._tmp / "spill.wiz", nt=info.nt, dt=info.dt, t0=info.t0)
            for v in info.vectors:
                w.define_vector(v)
            for n, spec in info.attributes.items():
                if n != "wiz_id":
                    w.define(n, spec["type"], spec.get("units"))
            self._writer = w
        self._writer.append(g.vectors, {n: g.headers[n] for n in self.info.attributes})

    def finish(self):
        if self.values["scope"] == "gather":
            return ()
        return self._sorted_output()

    def _sorted_output(self):
        try:
            if self._writer is None:
                self.log.info("%s: barrier, spilled 0 traces", self.name)
                return
            ds = self._writer.close()
            self._writer = None
            self.log.info("%s: barrier, spilled %d traces", self.name, ds.ntr)
            keys = self.values["keys"]
            perm = sort_permutation({k.lstrip("-"): ds.header(k.lstrip("-")) for k in keys}, keys)
            k0 = np.asarray(ds.header(keys[0].lstrip("-")))[perm]
            names = list(self.info.attributes)

            def read(index):
                return ds.read(index, names=names, vectors=list(self.info.vectors))

            for run in runs(k0):
                vecs, hdr = read_ordered(read, perm[run])
                yield Gather((k0[run.start].item(),), hdr, vecs)
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        if self._writer is not None:
            self._writer.abort()
            self._writer = None
        if self._tmp is not None:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None

    def abort(self) -> None:
        self._cleanup()


# ----------------------------------------------------------------------------
# fusion with `in`
# ----------------------------------------------------------------------------
class FusedInSort(Fused):
    """`in` immediately followed by `sort scope=all`: read traces in sorted order."""
    fused_note = "in reads traces in sorted order; no samples are buffered"

    def generate(self):
        inp, srt = self.parts
        srt.log.info("%s: fused with %s", srt.name, inp.name)
        return inp._generate(order=srt.values["keys"])


@planner_rule
def fuse_sort_into_in(steps: list[Module]) -> list[Module]:
    out: list[Module] = []
    for m in steps:
        if isinstance(m, Sort) and m.behavior() == "barrier" and out and isinstance(out[-1], In):
            out[-1] = FusedInSort(out[-1], m)
        else:
            out.append(m)
    return out
