"""AdapterModule: a flow module that runs an external SU or Madagascar program.

One subclass is made per descriptor (make_module_class). Its parameters are the
descriptor's plus vector= (the vector sent to the program) and out= (where the
result goes; default: replace vector). Other vectors pass through 1:1 programs;
reducing programs run every vector through the program so they stay aligned.

SU programs run either once for the whole flow (mode stream: gathers are
reassembled from the returned traces) or once per gather (mode gather).
wiz_id travels in unass0/unass1 and is checked on return for 1:1 programs; only
the headers the descriptor declares as written are read back. Madagascar
programs run once per gather on an RSF stream (see rsf.py).
"""
from __future__ import annotations

from collections import deque
from typing import ClassVar

import numpy as np

from ..dataset import DTYPES, WizError, is_vector_name
from ..runtime.errors import ParamError
from ..runtime.gather import Gather, StreamInfo
from ..runtime.module import Module, Param
from ..sorting import runs
from ..su import SU_KEYS, decode_headers, su_attribute_specs, su_dt_us, wiz_type
from . import rsf
from .descriptor import NOT_WRITABLE, WIZ_ID_FIELDS, Descriptor, command_value
from ..runtime.parallel import OrderedWorkers
from .pipe import Counters, Pipe, Running, run
from .transform import TransformMixin
from .sutrace import SuParser, decode_ids, encode_gather, id_mismatch

ADAPTER_PARAMS = (
    Param("vector", "vector", default="TRACE", help="vector sent to the program"),
    Param("out", "str", allow_none=True,
          help="vector receiving the program's output (default: replace vector)"),
)
TRANSFORM_PARAMS = (     # transforms run every vector, so no vector=/out=
    Param("keep", "keys", help="forward: attributes constant within each gather to keep "
                               "(besides the gather key); the others are dropped"),
    Param("geometry", "path", help="inverse: a dataset in the original domain, for a "
                                   "transformed stream read from disk (otherwise the "
                                   "forward's stash in this flow is used)"),
    Param("tpad", "float", default=0.0, units="ms",
          help="forward: zero time added on top of each trace before the program, kept "
               "in the output (it then starts tpad earlier), so model energy at negative "
               "time is not cut off; the inverse removes it. A multiple of dt"),
)
WORKERS = Param("workers", "int", default=1,
                help="gathers processed at once (program runs in parallel); the results "
                     "and the log are the same as with 1")


class AdapterModule(TransformMixin, Module):
    """Base class of the modules made from adapter descriptors."""
    descriptor: ClassVar[Descriptor]
    executable: ClassVar[str]

    def __init__(self, *args, **kwargs):
        self.given: set[str] = set()
        super().__init__(*args, **kwargs)
        self.counters = Counters()
        self.pipes: list[Pipe] = []
        self.running = Running()        # gather mode: programs in flight, killed on abort
        self.pool: OrderedWorkers | None = None
        self.lossy: set[str] = set()

    def configure(self, action=None, /, *, base_dir=None, **values) -> None:
        for spec in self.descriptor.params:      # before the generic choices= check
            if spec.refused and values.get(spec.name) is not None:
                msg = spec.refusal(values[spec.name])
                if msg is not None:
                    raise ParamError(self.name, spec.name, f"parameter {spec.name!r}: "
                                     f"{spec.name}={values[spec.name]} {msg}", at_value=True)
        super().configure(action, base_dir=base_dir, **values)
        self.given = {k for k, v in values.items() if v is not None}

    # -- instrumentation (read by Flow.run) -----------------------------------
    @property
    def processes(self) -> int:
        return self.counters.processes

    @property
    def external_seconds(self) -> float:
        return self.counters.seconds

    # -- configuration helpers ------------------------------------------------
    @property
    def program(self) -> str:
        return self.descriptor.program

    def command(self, g: Gather | None = None) -> list[str]:
        """The program's command line: the descriptor's fixed_args, then the
        parameters set in the job only, in
        descriptor order; a table's columns are written row by row
        (tnmo=.. vnmo=.. tnmo=.. vnmo=..), each row's values once. For a program
        that groups traces itself (descriptor ensemble:), the group key defaults
        to the gather key (set at validation) and, given gather g, the group size
        to g's trace count."""
        d = self.descriptor
        args = [self.executable, *d.fixed_args]
        size = d.ensemble.size
        if g is not None and size is not None:
            if size not in self.given:
                args.append(f"{size}={g.ntr}")
            elif g.ntr > self.values[size]:
                raise WizError(f"{self.program}: gather {g.key} has {g.ntr} traces, more "
                               f"than {size}={self.values[size]}; raise {size}= (or leave "
                               f"it out: it then follows each gather's size)")
        done: set[str] = set()
        for spec in d.params:
            if spec.name in done or spec.name not in self.given:
                continue
            if spec.table is None:
                if self.values.get(spec.name) is not None:
                    args.append(f"{spec.name}="
                                f"{command_value(self.values[spec.name], spec, d.package)}")
                continue
            cols = [c for c in d.params if c.table == spec.table and c.name in self.given]
            done.update(c.name for c in cols)
            for row in range(len(self.values[spec.name])):
                for c in cols:
                    v = self.values[c.name][row]
                    if v is not None:
                        args.append(f"{c.name}={command_value(v, c, d.package)}")
        return args

    def _fields(self, items) -> list[str]:
        """Header field names with $param references resolved: a list value
        names several fields, an unset parameter none."""
        out = []
        for f in items:
            names = [f]
            if f.startswith("$"):
                v = self.values.get(f[1:])
                names = [] if v is None else v if isinstance(v, list) else [v]
            for n in names:
                if n not in out:
                    out.append(n)
        return out

    # -- validation -----------------------------------------------------------
    def behavior_label(self) -> str:
        if self.descriptor.transform is not None:
            return TransformMixin.behavior_label(self)
        return self.behavior()

    def validate(self, info: StreamInfo) -> StreamInfo:
        d, v = self.descriptor, self.values
        if d.transform is not None:
            self.info_out = out = self._validate_transform(info)
            return out
        vec = v["vector"]
        self.out_name = out_name = v["out"] or vec
        if out_name != vec:
            if not is_vector_name(out_name):
                raise ParamError(self.name, "out", f"parameter 'out': {out_name!r} is not a "
                                 f"vector name (upper case: [A-Z][A-Z0-9_]*)", at_value=True)
            if d.trace_behavior == "reducing":
                raise ParamError(self.name, "out", f"parameter 'out': {self.program} reduces "
                                 f"the number of traces, so its output cannot be kept beside "
                                 f"vector {vec}; leave out= unset", at_value=True)
            if out_name in info.vectors:
                raise ParamError(self.name, "out", f"parameter 'out': vector {out_name} "
                                 f"already exists", at_value=True)
        self.written = self._fields(d.headers_written)
        self.read = self._fields(d.headers_read)
        self.info_in = info
        if v.get("workers") is not None and v["workers"] < 1:
            raise ParamError(self.name, "workers", "parameter 'workers': must be >= 1",
                             at_value=True)
        if d.package == "su":
            out = self._validate_su(info)
        else:
            out = self._validate_rsf(info)
        if out_name != vec:
            out.vectors[out_name] = {"type": "f32"}
            out.origins.pop(out_name, None)
        else:
            out.origins.pop(vec, None)      # new samples under the same name
        self.info_out = out
        return out

    def _validate_su(self, info: StreamInfo) -> StreamInfo:
        try:
            self.dt_us = su_dt_us(info.nt, info.dt)
        except WizError as e:
            raise WizError(f"{self.program} is an SU program: {e}") from None
        # Static validation of an SU input lists every SU field (its header values
        # are not read), so unass0/unass1 may be there only in name: check for real.
        clash = [n for n in WIZ_ID_FIELDS if n in info.attributes]
        if clash and not self.static:
            raise WizError(f"the stream has attribute(s) {', '.join(clash)}, which SU "
                           f"programs run by wiz use to carry wiz_id; rename them first")
        bad = [f for f in self.written if f not in SU_KEYS or f in NOT_WRITABLE]
        if bad:
            raise WizError(f"{self.program} would write header(s) {bad}, which cannot be "
                           f"read back (not SU fields, or managed by wiz)")
        self._ensemble_key(info)
        absent = [f for f in self.read if f not in info.attributes and f in SU_KEYS]
        if absent:
            self.warn(f"{self.program} reads header(s) {', '.join(absent)}, which the "
                      f"stream does not have; they are sent as 0")
        out = info.replace()
        if self.descriptor.trace_behavior == "reducing":
            dropped = sorted(n for n in info.attributes if n not in SU_KEYS and n != "wiz_id")
            if dropped:
                self.warn(f"{self.program} reduces traces, so attributes are taken from its "
                          f"SU output headers; attributes that are not SU fields are "
                          f"dropped: {', '.join(dropped)}")
            for n in dropped:
                del out.attributes[n]
                _cut_order(out, n)
        specs = su_attribute_specs(self.written)
        for f in self.written:
            if f not in out.attributes:
                out.attributes[f] = specs[f]
            else:
                out.origins.pop(f, None)    # rewritten by the program
            _cut_order(out, f)
        self._grouping(info, out)
        return out

    def _ensemble_key(self, info: StreamInfo) -> None:
        """A program grouping traces by a key parameter (ensemble: key) must group
        exactly by wiz's gathers: the parameter defaults to the gather key."""
        param = self.descriptor.ensemble.key
        if param is None:
            return
        primary = info.sort_keys[0].lstrip("-") if info.sort_keys else None
        given = self.values.get(param) if param in self.given else None
        if given is not None:
            if primary is not None and given != primary:
                raise ParamError(self.name, param, f"parameter {param!r}: {self.program} "
                                 f"groups traces by {param}={given}, but the stream's "
                                 f"gathers are by {primary}; leave {param}= out (it then "
                                 f"follows the gathers) or sort by {given}", at_value=True)
            return
        if primary is None:
            raise WizError(f"{self.program} groups traces by {param}=, and the stream has "
                           f"no gather key to default to; add a sort, or set {param}=")
        if primary not in SU_KEYS or wiz_type(primary) != "i32":
            raise WizError(f"{self.program} groups traces by {param}= (an integer SU header "
                           f"field), but the stream's gathers are by {primary!r}, which is "
                           f"not one; sort by an integer SU field such as cdp, or set "
                           f"{param}=")
        self.values[param] = primary
        self.given.add(param)
        self.read = self._fields(self.descriptor.headers_read)

    def _grouping(self, info: StreamInfo, out: StreamInfo) -> None:
        """Whether output traces still form gathers (after _cut_order on out).

        1:1 programs and gather mode give back one gather per input gather, which
        stays a gather unless its primary key was rewritten or dropped. Reducing
        programs in stream mode are regrouped on the primary key, if it is kept.
        """
        primary = info.sort_keys[0].lstrip("-") if info.sort_keys else None
        kept = bool(out.sort_keys) and out.sort_keys[0].lstrip("-") == primary
        d = self.descriptor
        self.regroup_key = None
        if d.mode == "stream" and d.trace_behavior == "reducing":
            out.grouped = info.grouped and kept
            self.regroup_key = primary if out.grouped else None
        else:
            out.grouped = info.grouped and (primary is None or kept)

    def _validate_rsf(self, info: StreamInfo) -> StreamInfo:
        ax = self.descriptor.axis2
        if ax.attribute is not None:
            self.require_attributes(info, [ax.attribute])
        if info.t0 is None and "delrt" not in info.attributes:
            raise WizError("the stream has no t0 and no delrt attribute; Madagascar needs o1")
        return info.replace()

    # -- execution ------------------------------------------------------------
    def process(self, g: Gather):
        if self.descriptor.mode == "stream":
            yield from self._stream_push(g)
            return
        # gather mode (SU, every Madagascar program): prepare here, run the program
        # (maybe on a worker thread), finish here in input order
        if self.descriptor.transform is not None:
            job, execute = self._prepare_transform(g), self._execute_transform
        elif self.descriptor.package == "madagascar":
            job, execute = self._prepare_rsf(g), self._execute_rsf
        else:
            job, execute = self._prepare_su(g), self._execute_su
        workers = self.values.get("workers") or 1
        if workers == 1:
            results = [(g, execute(*job))]
        else:
            if self.pool is None:
                self.pool = OrderedWorkers(workers, self.program)
            results = self.pool.push(g, execute, *job)
        for done, result in results:
            out = self._complete(done, result)
            if out is not None:
                yield out

    def _complete(self, g: Gather, result) -> Gather | None:
        """Main thread, in input order: the output gather (None: no traces back)."""
        if self.descriptor.transform is not None:
            return self._complete_transform(g, result)
        if self.descriptor.package == "madagascar":
            return self._complete_rsf(g, result)
        return self._complete_su(g, result)

    def finish(self):
        if self.descriptor.package == "su" and self.descriptor.mode == "stream":
            yield from self._stream_finish()
        if self.pool is not None:
            try:
                for done, result in self.pool.drain():
                    out = self._complete(done, result)
                    if out is not None:
                        yield out
            finally:
                self.pool.close()
                self.pool = None
        self._cleanup_transform()
        self._report()

    def abort(self) -> None:
        for p in self.pipes:
            p.abort()
        self.pipes = []
        self.running.kill()
        if self.pool is not None:
            self.pool.close(cancel=True)
            self.pool = None
        self._cleanup_transform()

    def _report(self) -> None:
        if self.lossy:
            self.log.warning("%s: warning: values rounded to fit integer SU fields: %s",
                             self.name, ", ".join(sorted(self.lossy)))

    def _vectors_run(self, g) -> list[str]:
        """Vectors sent through the program: vector= only for 1:1 programs, all
        of them (vector= first) for reducing ones."""
        vec = self.values["vector"]
        if self.descriptor.trace_behavior == "1:1":
            return [vec]
        return [vec] + [n for n in g.vectors if n != vec]

    def _ids(self, g: Gather) -> np.ndarray:
        ids = g.headers.get("wiz_id")
        if ids is None:     # a stream without wiz_id: number the traces to check order
            start = getattr(self, "_seq", 0)
            ids = np.arange(start, start + g.ntr, dtype=np.int64)
            self._seq = start + g.ntr
        return np.asarray(ids, dtype=np.int64)

    def _payload(self, g: Gather, vector: str, ids: np.ndarray) -> bytes:
        return encode_gather(g.headers, g.vectors[vector], ids, self.dt_us,
                             self.info_in.t0, self.lossy)

    # -- SU, 1:1 results --------------------------------------------------------
    def _apply_1to1(self, g: Gather, rec: np.ndarray) -> Gather:
        """g with the program's samples in out= and the declared headers read back."""
        headers = dict(g.headers)
        if self.written:
            cols = decode_headers(rec["hdr"], self.written)
            for f, col in cols.items():
                headers[f] = col.astype(DTYPES[self.info_out.attributes[f]["type"]])
        vectors = dict(g.vectors)
        vectors[self.out_name] = np.ascontiguousarray(rec["data"], dtype=np.float32)
        key = g.key if self.info_out.grouped else None
        return Gather(key, headers, vectors)

    def _reduced(self, key, recs: dict[str, np.ndarray]) -> Gather:
        """A gather from the outputs of every vector of a reducing program."""
        vectors_run = list(recs)
        first = recs[vectors_run[0]]
        ids = decode_ids(first["hdr"])
        for name in vectors_run[1:]:
            r = recs[name]
            if len(r) != len(first) or not np.array_equal(decode_ids(r["hdr"]), ids):
                raise WizError(f"{self.program}: vector {name} came back as {len(r)} traces "
                               f"that do not match the {len(first)} traces of vector "
                               f"{vectors_run[0]} (every vector of a reducing program must "
                               f"reduce the same way)")
        names = [n for n in self.info_out.attributes if n in SU_KEYS]
        cols = decode_headers(first["hdr"], names)
        headers = {n: c.astype(DTYPES[self.info_out.attributes[n]["type"]])
                   for n, c in cols.items()}
        if "wiz_id" in self.info_out.attributes:
            headers["wiz_id"] = ids
        vectors = {n: np.ascontiguousarray(recs[n]["data"], dtype=np.float32)
                   for n in vectors_run}
        return Gather(key, headers, vectors)

    # -- SU, gather mode ------------------------------------------------------
    def _prepare_su(self, g: Gather) -> tuple:
        """Main thread: ids, the command line and one payload per vector run."""
        ids = self._ids(g)
        payloads = {name: self._payload(g, name, ids) for name in self._vectors_run(g)}
        return self.command(g), payloads, ids, g.nt

    def _execute_su(self, cmd, payloads, ids, nt) -> tuple[dict, np.ndarray]:
        """Worker thread: run the program on each payload."""
        recs = {}
        for name, payload in payloads.items():
            parts = run(cmd, self.program, payload, SuParser(nt, self.program), self.log,
                        self.counters, self.running)
            recs[name] = _concat(parts, nt)
        return recs, ids

    def _complete_su(self, g: Gather, result) -> Gather | None:
        recs, ids = result
        if self.descriptor.trace_behavior == "1:1":
            rec = recs[self.values["vector"]]
            err = id_mismatch(self.program, ids, decode_ids(rec["hdr"]))
            if err is not None:
                raise err
            return self._apply_1to1(g, rec)
        if not len(recs[self.values["vector"]]):
            return None
        return self._reduced(g.key if self.info_out.grouped else None, recs)

    # -- SU, stream mode ------------------------------------------------------
    def _stream_start(self, g: Gather) -> None:
        self.run_vectors = self._vectors_run(g)
        self.stream_pipes = {n: Pipe(self.command(), self.program, SuParser(g.nt, self.program),
                                     self.log, self.counters)
                             for n in self.run_vectors}
        self.pipes = list(self.stream_pipes.values())
        self.pending: deque[tuple[Gather, np.ndarray]] = deque()   # 1:1: waiting gathers
        self.returned = {n: [] for n in self.run_vectors}           # record arrays
        self.nret = {n: 0 for n in self.run_vectors}
        self.sent = 0           # traces sent
        self.done = 0           # 1:1: traces matched to their gather so far
        self.open_run: Gather | None = None   # reducing: last group, may continue

    def _stream_push(self, g: Gather):
        if not self.pipes:
            self._stream_start(g)
        ids = self._ids(g)
        for name, p in self.stream_pipes.items():
            p.send(self._payload(g, name, ids))
        self.sent += g.ntr
        if self.descriptor.trace_behavior == "1:1":
            self.pending.append((g, ids))
        yield from self._stream_collect(final=False)

    def _stream_finish(self):
        if not self.pipes:
            return
        try:
            for name, p in self.stream_pipes.items():
                self._stash(name, p.finish())
        finally:
            self.pipes = []
        yield from self._stream_collect(final=True)

    def _stash(self, name: str, parts: list) -> None:
        for r in parts:
            if len(r):
                self.returned[name].append(r)
                self.nret[name] += len(r)

    def _take(self, name: str, n: int) -> np.ndarray:
        """The next n returned records of a vector's program."""
        parts, out, got = self.returned[name], [], 0
        while got < n:
            r = parts[0]
            need = n - got
            if len(r) <= need:
                out.append(parts.pop(0))
                got += len(r)
            else:
                out.append(r[:need])
                parts[0] = r[need:]
                got = n
        self.nret[name] -= n
        return out[0] if len(out) == 1 else np.concatenate(out)

    def _stream_collect(self, final: bool):
        if not final:
            for name, p in self.stream_pipes.items():
                self._stash(name, p.take())
        if self.descriptor.trace_behavior == "1:1":
            yield from self._collect_1to1(final)
        else:
            yield from self._collect_reduced(final)

    def _collect_1to1(self, final: bool):
        name = self.values["vector"]
        while self.pending and self.nret[name] >= self.pending[0][0].ntr:
            g, ids = self.pending.popleft()
            rec = self._take(name, g.ntr)
            err = id_mismatch(self.program, ids, decode_ids(rec["hdr"]), offset=self.done,
                              partial=True)
            if err is not None:
                raise err
            self.done += g.ntr
            yield self._apply_1to1(g, rec)
        if final and (self.pending or self.nret[name]):
            total_got = self.done + self.nret[name]
            sent = np.concatenate([ids for _, ids in self.pending]) if self.pending else \
                np.empty(0, np.int64)
            got = (decode_ids(self._take(name, self.nret[name])["hdr"]) if self.nret[name]
                   else np.empty(0, np.int64))
            raise (id_mismatch(self.program, sent, got, offset=self.done,
                               total_sent=self.sent, total_got=total_got)
                   or WizError(f"{self.program}: returned {total_got} traces for "
                               f"{self.sent} sent"))

    def _collect_reduced(self, final: bool):
        n = min(self.nret.values())
        if n:
            recs = {name: self._take(name, n) for name in self.run_vectors}
            chunk = self._reduced(None, recs)
            yield from self._regroup(chunk)
        if final:
            left = {k: v for k, v in self.nret.items() if v}
            if left:
                raise WizError(f"{self.program}: the vectors came back with different "
                               f"numbers of traces ({left} more than the others)")
            if self.open_run is not None:
                yield self.open_run
                self.open_run = None

    def _regroup(self, chunk: Gather):
        """Gathers by the primary key from a reducing program's output; the last
        group is held back until it can no longer continue."""
        key = self.regroup_key
        if key is None:
            yield chunk
            return
        if self.open_run is not None:
            chunk = _join(self.open_run, chunk)
            self.open_run = None
        values = chunk.headers[key]
        groups = list(runs(values))
        for run_ in groups[:-1]:
            yield _keyed(chunk.subset(run_), values[run_.start])
        last = groups[-1]
        self.open_run = _keyed(chunk.subset(last), values[last.start])

    # -- Madagascar -----------------------------------------------------------
    def _prepare_rsf(self, g: Gather) -> tuple:
        """Main thread: axis 2, the time origin and the RSF payload."""
        vec = self.values["vector"]
        o2, d2, label2 = rsf.axis2_values(self.program, g.headers, g.ntr,
                                          self.descriptor.axis2)
        t0 = self.info_in.t0
        if t0 is None:
            delrt = np.asarray(g.headers["delrt"], dtype=np.float64)
            if g.ntr and np.any(delrt != delrt[0]):
                raise WizError(f"{self.program}: delrt varies within gather {g.key}, but a "
                               f"Madagascar time axis has a single origin o1")
            t0 = float(delrt[0]) if g.ntr else 0.0
        payload = rsf.encode(g.vectors[vec], self.info_in.dt, t0, o2, d2, label2)
        return self.command(g), payload, (g.ntr, g.nt)

    def _execute_rsf(self, cmd, payload, shape) -> np.ndarray:
        """Worker thread: run the program and read its output."""
        collector = rsf.Collector()
        run(cmd, self.program, payload, collector, self.log, self.counters, self.running)
        return rsf.decode(collector.data(), shape, self.program)

    def _complete_rsf(self, g: Gather, data: np.ndarray) -> Gather:
        vectors = dict(g.vectors)
        vectors[self.out_name] = data
        return Gather(g.key, dict(g.headers), vectors)


def make_module_class(d: Descriptor, executable: str) -> type[AdapterModule]:
    """A Module subclass for one descriptor (not registered)."""
    attrs = {
        "name": d.program,
        "help": d.help,
        "params": (tuple(p.to_param() for p in d.params)
                   + (TRANSFORM_PARAMS if d.transform is not None else ADAPTER_PARAMS)
                   + ((WORKERS,) if d.mode == "gather" else ())),
        "trace_behavior": d.trace_behavior,
        "requires_gathers": d.mode == "gather",
        "descriptor": d,
        "executable": executable,
        "_source": d.package,
        "__module__": __name__,
        "__doc__": d.help,
    }
    return type(f"Adapter_{d.program}", (AdapterModule,), attrs)


def _cut_order(info: StreamInfo, name: str) -> None:
    """A rewritten or removed attribute ends the part of the order still true."""
    if not info.sort_keys:
        return
    keep = []
    for k in info.sort_keys:
        if k.lstrip("-") == name:
            break
        keep.append(k)
    info.sort_keys = keep or None


def _concat(parts: list, ns: int) -> np.ndarray:
    parts = [p for p in parts if len(p)]
    if not parts:
        from ..su import trace_dtype
        return np.empty(0, trace_dtype(ns, "<"))
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _join(a: Gather, b: Gather) -> Gather:
    return Gather(None, {k: np.concatenate([a.headers[k], b.headers[k]]) for k in a.headers},
                  {k: np.concatenate([a.vectors[k], b.vectors[k]]) for k in a.vectors})


def _keyed(g: Gather, value) -> Gather:
    g.key = (value.item() if hasattr(value, "item") else value,)
    return g
