"""Transform adapters (trace_behavior: transform): programs that change the trace
axis of a gather, e.g. sfradon offsets -> Radon p (forward) and back (inverse).

Forward: every vector of a gather goes through the program; the output gather
has m traces along the model axis (an attribute built from parameters, checked
against the program's o2/d2), the gather key and keep= attributes (constant per
gather), tracf = 1..m and fresh wiz_ids (Flow.new_ids). The gather's original
attributes are stashed in Gather.attachments["domains"], and StreamInfo.domains
records the stream before the transform.

Inverse: the original attributes come from that stash (exactly, wiz_id
included), or from geometry= (a dataset in the original domain, by gather key)
when the transformed stream was read from disk.

tpad= (forward) puts zero time on top of every trace before the program and
keeps it: the transformed stream starts tpad earlier and is tpad longer. The
inverse finds the pad from the two time axes (the stream's against the original
domain's) and cuts it off, restoring the original nt and t0.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from ..dataset import Dataset, WizError
from ..runtime.errors import ParamError
from ..runtime.gather import Gather, StreamInfo
from . import rsf
from .descriptor import TransformAxis
from .pipe import run

ATTACH = "domains"          # Gather.attachments key: a stack, innermost last


class GeometryIndex:
    """A dataset in the original domain, looked up by gather key."""

    def __init__(self, path, key: str):
        self.path, self.key = path, key
        self.ds = Dataset.open(path, "r")
        self.names = list(self.ds.attributes(hidden=True))
        self._groups: dict | None = None
        self._cols: dict[str, np.ndarray] = {}

    def headers(self, key_value) -> dict[str, np.ndarray]:
        if self._groups is None:
            col = np.asarray(self.ds.header(self.key))
            order = np.argsort(col, kind="stable")
            values, starts = np.unique(col[order], return_index=True)
            ends = list(starts[1:]) + [len(order)]
            self._groups = {v.item(): np.sort(order[a:b]) for v, a, b in
                            zip(values, starts, ends)}
        idx = self._groups.get(key_value)
        if idx is None:
            raise WizError(f"gather ({key_value!r},) is not in geometry dataset {self.path} "
                           f"(no trace with {self.key}={key_value!r})")
        out = {}
        for n in self.names:
            if n not in self._cols:
                self._cols[n] = np.asarray(self.ds.header(n))
            out[n] = self._cols[n][idx].copy()
        return out


class TransformMixin:
    """The transform side of AdapterModule (self.descriptor.transform is set)."""

    # -- configuration --------------------------------------------------------
    @property
    def forward(self) -> bool:
        t = self.descriptor.transform
        return bool(self.values[t.direction]) == t.forward

    def behavior_label(self) -> str:
        return f"transform ({'forward' if self.forward else 'inverse'})"

    def transform_axis(self) -> TransformAxis:
        t = self.descriptor.transform
        for ax in t.axes:
            if all(bool(self.values.get(k)) == v for k, v in ax.when):
                return ax
        raise WizError(f"{self.program}: no transform axis matches the parameters "
                       f"({', '.join(f'{k}={self.values.get(k)}' for ax in t.axes for k, _ in ax.when)})")

    def axis_scale(self) -> float:
        """The factor from the program's model axis to the attribute's units."""
        ax = self.axis
        if ax.divide_by is None:
            return ax.scale
        return ax.scale / float(self.values[ax.divide_by])

    def axis_settings(self) -> dict:
        """The parameters an inverse must repeat from its forward (descriptor
        transform match:, e.g. sfradon parab and x0)."""
        return {k: self.values.get(k) for k in self.descriptor.transform.match}

    def _fail(self, param, msg):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=param is not None)

    # -- validation -----------------------------------------------------------
    def _validate_transform(self, info: StreamInfo) -> StreamInfo:
        t, v = self.descriptor.transform, self.values
        if v.get("workers") is not None and v["workers"] < 1:
            self._fail("workers", "must be >= 1")
        self.info_in = info
        self.axis = ax = self.transform_axis()
        if ax.divide_by is not None and not self.values[ax.divide_by]:
            self._fail(ax.divide_by, "must not be 0 (the model axis is divided by it)")
        if info.t0 is None and "delrt" not in info.attributes:
            raise WizError("the stream has no t0 and no delrt attribute; Madagascar needs o1")
        primary = info.sort_keys[0].lstrip("-") if info.sort_keys else None
        if primary is None:
            raise WizError(f"{self.program} transforms gathers, and the stream has no gather "
                           f"key; add a sort")
        self.key_name = primary
        direction = f"{t.direction}={'y' if v[t.direction] else 'n'}"
        self.npad = 0
        if self.forward:
            if v["geometry"] is not None:
                self._fail("geometry", f"only used by the inverse ({direction} is the forward)")
            self.npad = self._npad(info)
            missing = [p for p in (ax.n, ax.o, ax.d) if p not in self.given]
            if missing:
                raise WizError(f"{self.program} {direction} (forward) needs "
                               f"{', '.join(p + '=' for p in missing)}")
            if v[ax.n] < 1:
                self._fail(ax.n, "must be at least 1")
            return self._forward_info(info, ax, primary)
        if v["keep"]:
            self._fail("keep", f"only used by the forward transform ({direction} is the "
                               f"inverse)")
        if v["tpad"]:
            self._fail("tpad", f"only used by the forward transform ({direction} is the "
                               f"inverse, which removes the forward's pad by itself)")
        return self._inverse_info(info, ax, primary)

    def _npad(self, info) -> int:
        """Forward: tpad= in samples."""
        tpad = float(self.values["tpad"] or 0.0)
        if tpad == 0:
            return 0
        if tpad < 0:
            self._fail("tpad", "must be >= 0")
        if info.t0 is None:
            self._fail("tpad", "needs a stream with one t0 (here delrt varies per trace)")
        npad = int(round(tpad / info.dt))
        if abs(npad * info.dt - tpad) > 1e-6 * info.dt:
            self._fail("tpad", f"must be a multiple of dt={info.dt:g} ms, got {tpad:g}")
        return npad

    def _unpad(self, info, nt: int, t0, where: str) -> None:
        """Inverse: self.npad from the stream's time axis against the original
        domain's (nt, t0)."""
        if info.dt is None or t0 is None or info.t0 is None:
            npad = 0
        else:
            npad = int(round((t0 - info.t0) / info.dt))
            if abs(t0 - info.t0 - npad * info.dt) > 1e-6 * info.dt:
                npad = -1
        if npad < 0 or info.nt != nt + npad:
            def axis(n, s):
                return f"nt={n} t0={'varies' if s is None else f'{s:g}'}"
            raise WizError(f"{self.program} inverse: the stream ({axis(info.nt, info.t0)}) "
                           f"is not {where} ({axis(nt, t0)}) with a pad on top (the "
                           f"forward's tpad=)")
        self.npad = npad

    def _forward_info(self, info, ax, primary) -> StreamInfo:
        t = self.descriptor.transform
        keep = [k for k in (self.values["keep"] or []) if k != primary]
        self.require_attributes(info, [t.positions_attribute])
        self.require_attributes(info, keep, param="keep")
        if ax.attribute in info.attributes:
            raise WizError(f"the stream already has attribute {ax.attribute}, which the "
                           f"{self.program} forward transform creates (its model axis)")
        if ax.attribute in keep or "tracf" in keep:
            self._fail("keep", f"{ax.attribute} and tracf are set by the transform")
        self.keep = keep
        out = info.replace()
        if self.npad:
            out.nt = info.nt + self.npad
            out.t0 = info.t0 - self.npad * info.dt
        out.attributes = {primary: dict(info.attributes[primary])}
        for k in keep:
            out.attributes[k] = dict(info.attributes[k])
        spec = {"type": "f32"}
        if ax.units:
            spec["units"] = ax.units
        out.attributes[ax.attribute] = spec
        out.attributes["tracf"] = {"type": "i32"}
        if "wiz_id" in info.attributes:
            out.attributes["wiz_id"] = dict(info.attributes["wiz_id"])
        for n in (ax.attribute, "tracf", "wiz_id"):
            out.origins.pop(n, None)
        out.origins = {n: o for n, o in out.origins.items()
                       if n in out.attributes or n in out.vectors}
        out.sort_keys = [info.sort_keys[0], ax.attribute]
        out.grouped = True
        self.dropped = [n for n in info.attributes
                        if n not in out.attributes and not info.attributes[n].get("hidden")]
        self.domain_id = f"{self.name}@{(self.step or 0) + 1}"
        out.domains.append({"id": self.domain_id, "program": self.program,
                            "axis": ax.attribute, "key": primary,
                            "settings": self.axis_settings(),
                            "nt": info.nt, "t0": info.t0,
                            "attributes": dict(info.attributes),
                            "sort_keys": list(info.sort_keys or []),
                            "grouped": info.grouped, "origins": dict(info.origins)})
        self.logged_drop = False
        return out

    def _inverse_info(self, info, ax, primary) -> StreamInfo:
        t, v = self.descriptor.transform, self.values
        if ax.attribute not in info.attributes:
            fwd = f"{t.direction}={'y' if t.forward else 'n'}"
            when = " ".join(f"{k}={'y' if b else 'n'}" for k, b in ax.when)
            raise WizError(f"{self.program} {t.direction}={'y' if v[t.direction] else 'n'} "
                           f"(inverse) expects the {ax.attribute} domain (attribute "
                           f"{ax.attribute}), e.g. after {self.program} {fwd} {when}; this "
                           f"stream has no {ax.attribute}".replace("  ", " "))
        out = info.replace()
        entry_at = next((i for i in range(len(out.domains) - 1, -1, -1)
                         if out.domains[i]["axis"] == ax.attribute), None)
        entry = out.domains.pop(entry_at) if entry_at is not None else None
        self.domain_id = entry["id"] if entry else None
        if entry is not None:
            mine = self.axis_settings()
            for k, used in (entry.get("settings") or {}).items():
                if k in mine and mine[k] != used:
                    self._fail(k, f"the forward transform used {k}={used}; the inverse must "
                                  f"use the same value, got {k}={mine[k]}")
        self.geometry = None
        self.geometry_written = written = info.written.get(str(Path(v["geometry"]).resolve())) \
            if v["geometry"] is not None else None
        if written is not None:
            # out writes it earlier in this flow, complete only when the flow ends:
            # the forward's stash (the same original traces) is what the inverse uses
            if entry is None:
                self._fail("geometry", f"{v['geometry']} is written by {written['by']} in "
                                       f"this flow and exists only when the flow ends, and "
                                       f"no {self.program} forward in this flow precedes the "
                                       f"inverse; run the inverse in a later job")
            if primary not in written["attributes"]:
                self._fail("geometry", f"{v['geometry']} (written by {written['by']}) has "
                                       f"no attribute {primary}, the stream's gather key")
        if v["geometry"] is not None and written is None:
            path = v["geometry"]
            try:
                ds = Dataset.open(path, "r")
            except (WizError, OSError) as e:
                self._fail("geometry", str(e))
            if primary not in ds.attributes(hidden=True):
                self._fail("geometry", f"{path} has no attribute {primary}, the stream's "
                                       f"gather key")
            if ds.dt != info.dt:
                self._fail("geometry", f"{path} has dt={ds.dt:g}, the stream dt={info.dt:g}")
            try:
                self._unpad(info, ds.nt, ds.t0, f"geometry {path}")
            except WizError as e:
                self._fail("geometry", str(e))
            nt, t0 = ds.nt, ds.t0
            attrs = {n: dict(s) for n, s in ds.attributes(hidden=True).items()}
            sorted_by = list(ds.sorted_by or [])
            sort_keys = sorted_by if sorted_by and sorted_by[0].lstrip("-") == primary \
                else [info.sort_keys[0]]
            origins = {n: {"file": str(path)} for n in attrs}
            if not self.static:
                self.geometry = GeometryIndex(path, primary)
        elif entry is not None:
            attrs, sort_keys = entry["attributes"], entry["sort_keys"] or [info.sort_keys[0]]
            origins = entry["origins"]
            nt, t0 = entry["nt"], entry["t0"]
            self._unpad(info, nt, t0, "the forward's input")
        else:
            raise WizError(f"no geometry for the {self.program} inverse: the "
                           f"{ax.attribute}-domain stream was read from disk (or regrouped), "
                           f"so the original traces are unknown; give geometry=<the dataset "
                           f"in the original domain>")
        if t.positions_attribute not in attrs:
            raise WizError(f"the original domain has no attribute {t.positions_attribute}, "
                           f"which the {self.program} inverse needs (its trace positions)")
        out.attributes = attrs
        out.sort_keys = sort_keys
        out.grouped = True
        if self.npad:
            out.nt, out.t0 = nt, t0
        out.origins = {**{n: o for n, o in origins.items() if n in attrs},
                       **{n: o for n, o in info.origins.items() if n in out.vectors}}
        return out

    # -- per gather -----------------------------------------------------------
    def _tmp(self) -> str:
        if getattr(self, "tmpdir", None) is None:
            self.tmpdir = tempfile.mkdtemp(prefix=f"wiz-{self.program}-")
            self.seq = 0
        self.seq += 1
        return f"{self.tmpdir}/positions_{self.seq}.rsf"

    def _t0(self, g: Gather) -> float:
        if self.info_in.t0 is not None:
            return self.info_in.t0
        delrt = np.asarray(g.headers["delrt"], dtype=np.float64)
        if g.ntr and np.any(delrt != delrt[0]):
            raise WizError(f"{self.program}: delrt varies within gather {g.key}, but a "
                           f"Madagascar time axis has a single origin o1")
        return float(delrt[0]) if g.ntr else 0.0

    def _original_headers(self, g: Gather) -> dict[str, np.ndarray]:
        """Inverse: the gather's original attributes (stash, else geometry=)."""
        stack = g.attachments.get(ATTACH) or []
        stash = next((e for e in reversed(stack) if e["id"] == self.domain_id), None) \
            if self.domain_id else None
        if self.geometry is not None:
            geo = self.geometry.headers(g.key[0] if g.key else None)
            n_geo = len(next(iter(geo.values())))
            if stash is not None:
                n_fwd = len(next(iter(stash["headers"].values())))
                if n_fwd != n_geo:
                    raise WizError(f"gather {g.key}: the forward transform had {n_fwd} "
                                   f"traces, geometry {self.geometry.path} has {n_geo}")
            return geo
        if stash is None and self.geometry_written is not None:
            raise WizError(f"gather {g.key} carries no stash of its original traces (it "
                           f"was regrouped since the forward transform), and geometry= is "
                           f"written by {self.geometry_written['by']} in this flow, complete "
                           f"only when the flow ends; run the inverse in a later job")
        if stash is None:
            raise WizError(f"gather {g.key} carries no stash of its original traces (it "
                           f"was regrouped or read from disk since the forward transform); "
                           f"give geometry=<the dataset in the original domain>")
        return stash["headers"]

    def _prepare_transform(self, g: Gather) -> tuple:
        """Main thread: positions file, command line, one payload per vector."""
        t, ax = self.descriptor.transform, self.axis
        t0, dt = self._t0(g), self.info_in.dt
        pos_file = self._tmp()
        if self.forward:
            original = None
            rsf.write_file(pos_file, np.asarray(g.headers[t.positions_attribute], np.float64))
            o2, d2, label = 0.0, 1.0, t.positions_attribute
            cmd = self.command(g) + [f"{t.positions_param}={pos_file}"]
            shape = None
        else:
            original = self._original_headers(g)
            n_orig = len(original[t.positions_attribute])
            rsf.write_file(pos_file, np.asarray(original[t.positions_attribute], np.float64))
            values = np.asarray(g.headers[ax.attribute], np.float64) / self.axis_scale()
            o2, d2 = _regular(self.program, ax.attribute, values, g.key, self.axis_scale())
            label = ax.attribute
            cmd = self.command(g) + [f"{t.count}={n_orig}", f"{t.positions_param}={pos_file}"]
            shape = (n_orig, g.nt)
        vectors = g.vectors
        if self.forward and self.npad:
            t0 -= self.npad * dt
            vectors = {name: np.pad(data, ((0, 0), (self.npad, 0)))
                       for name, data in vectors.items()}
        payloads = {name: rsf.encode(data, dt, t0, o2, d2, label)
                    for name, data in vectors.items()}
        return cmd, payloads, pos_file, shape, original

    def _execute_transform(self, cmd, payloads, pos_file, shape, original):
        """Worker thread: the program once per vector."""
        try:
            out = {}
            for name, payload in payloads.items():
                collector = rsf.Collector()
                run(cmd, self.program, payload, collector, self.log, self.counters,
                    self.running)
                out[name] = rsf.read_stream(collector.data(), self.program)
            return out, shape, original
        finally:
            for f in (pos_file, pos_file + "@"):
                try:
                    os.unlink(f)
                except OSError:
                    pass

    def _complete_transform(self, g: Gather, result) -> Gather:
        outs, shape, original = result
        ax = self.axis
        m = {name: data.shape[0] for name, (_, data) in outs.items()}
        if len(set(m.values())) != 1:
            raise WizError(f"{self.program}: the vectors of gather {g.key} came back with "
                           f"different trace counts {m}")
        vectors = {name: data for name, (_, data) in outs.items()}
        if not self.forward:
            for name, data in vectors.items():
                if data.shape != shape:
                    raise WizError(f"{self.program}: inverse of gather {g.key} returned "
                                   f"{data.shape[0]} x {data.shape[1]} samples for vector "
                                   f"{name}, expected {shape[0]} x {shape[1]}")
            if self.npad:
                vectors = {name: np.ascontiguousarray(data[:, self.npad:])
                           for name, data in vectors.items()}
            att = dict(g.attachments)
            stack = [e for e in att.get(ATTACH, []) if e["id"] != self.domain_id]
            if stack:
                att[ATTACH] = stack
            else:
                att.pop(ATTACH, None)
            return Gather(g.key, {n: original[n] for n in self.info_out.attributes
                                  if n in original}, vectors, att)
        n = self.values[ax.n]
        o, d = float(self.values[ax.o]), float(self.values[ax.d])
        hdr = outs[next(iter(outs))][0]
        got = (int(hdr.get("n2", 0)), float(hdr.get("o2", 0)), float(hdr.get("d2", 0)))
        if got[0] != n or not np.isclose(got[1], o, rtol=1e-5, atol=1e-12) or \
                not np.isclose(got[2], d, rtol=1e-5, atol=1e-12):
            raise WizError(f"{self.program}: forward output axis n2={got[0]} o2={got[1]:g} "
                           f"d2={got[2]:g} differs from {ax.n}={n} {ax.o}={o:g} {ax.d}={d:g}")
        headers = {}
        for k in [self.key_name, *self.keep]:
            col = np.asarray(g.headers[k])
            if col.size and np.any(col != col[0]):
                bad = np.flatnonzero(col != col[0])[0]
                raise WizError(f"{self.program}: attribute {k} is not constant in gather "
                               f"{g.key} ({col[0]!r} on its first trace, {col[bad]!r} on "
                               f"trace {bad + 1}); keep= only takes attributes constant per "
                               f"gather")
            headers[k] = np.full(n, col[0], dtype=col.dtype)
        headers[ax.attribute] = (self.axis_scale() * (o + d * np.arange(n))).astype(np.float32)
        headers["tracf"] = np.arange(1, n + 1, dtype=np.int32)
        if "wiz_id" in self.info_out.attributes:
            headers["wiz_id"] = self.flow.new_ids(n) if self.flow is not None else \
                np.arange(n, dtype=np.int64)
        if not self.logged_drop:
            self.logged_drop = True
            if self.dropped:
                self.log.info("%s: forward to %s: dropped trace attributes %s (kept: %s; "
                              "keep= adds others constant per gather)", self.name,
                              ax.attribute, ", ".join(self.dropped),
                              ", ".join([self.key_name, *self.keep]))
        att = dict(g.attachments)
        att[ATTACH] = [*att.get(ATTACH, []), {"id": self.domain_id, "headers": g.headers}]
        return Gather(g.key, headers, vectors, att)

    def _cleanup_transform(self) -> None:
        if getattr(self, "tmpdir", None) is not None:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
            self.tmpdir = None


def _regular(program, name, values, key, scale) -> tuple[float, float]:
    """(o2, d2) of a regular model axis (in the program's units)."""
    if values.size < 2:
        return (float(values[0]) if values.size else 0.0), 1.0
    o2, d2 = float(values[0]), (float(values[-1]) - float(values[0])) / (values.size - 1)
    err = np.abs(values - (o2 + d2 * np.arange(values.size)))
    tol = 1e-4 * abs(d2) if d2 else 1e-12
    bad = np.flatnonzero(err > tol)
    if bad.size or d2 == 0:
        where = f"trace {int(bad[0]) + 1}" if bad.size else "every trace (the same value)"
        raise WizError(f"{program}: attribute {name} is not a regular axis in gather {key} "
                       f"(first problem at {where}); the inverse needs the model axis the "
                       f"forward made")
    return o2, d2
