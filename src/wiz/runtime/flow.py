"""Flow: an ordered chain of configured modules, validated up front and streamed.

Gathers are pushed through the chain one at a time, depth first: each output of
module i is handed to module i+1 before module i is asked for its next output,
so only a few gathers are alive at once (plus whatever modules buffer).
Every call into a module is timed individually, so the reported seconds are the
time spent inside that module, excluding its neighbours.

Before validation the planner (see planner.py) may rewrite the user's modules
into fewer steps, e.g. fusing `in` + `sort`; flow.steps is what actually runs.

Static validation (validate(static=True)) does every check that needs no trace
samples and no comparison of header values between datasets, so editors can run
it on every change; validate(until_line=N) stops before the module at line N of
the job file (see stream_at, for context-aware completion).
"""
from __future__ import annotations

import logging
import shutil
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from ..dataset import WizError
from .effects import apply_effects
from .errors import JobWarning, ParamError
from .gather import Gather, StreamInfo
from .module import RUNTIME_BEHAVIORS, Module
from .planner import plan

log = logging.getLogger("wiz.flow")


@dataclass
class ModuleStats:
    name: str
    step: int = 0           # 1-based position of the (first) module in the user's flow
    behavior: str = ""      # 1:1, barrier, fused, ...
    vectors_in: int = 0     # vectors in the stream entering the step (0 for a source)
    vectors_out: int = 0    # ... and leaving it (after drop=)
    gathers_in: int = 0
    gathers_out: int = 0
    traces_in: int = 0
    traces_out: int = 0
    seconds: float = 0.0
    processes: int | None = None        # external programs started (adapters only)
    external_seconds: float = 0.0       # wall time inside those programs


class Flow:
    """modules: what the user wrote. After validate(), steps: what runs (planned)
    and infos: the output StreamInfo of each step."""

    def __init__(self, modules: Iterable[Module] = (), optimize: bool = True):
        self.modules: list[Module] = list(modules)
        self.optimize = optimize
        self.steps: list[Module] | None = None
        self.infos: list[StreamInfo] | None = None
        self.stream: StreamInfo | None = None   # after validate(until_line=): the stream there
        self.warnings: list[JobWarning] = []    # from the last validate() (Module.warn)
        self.log_path: str | None = None        # absolute path of the run log, during run()
        self.header_checks = False
        self._live: _LiveTable | None = None   # during run(), on a terminal
        self._next_id: int | None = None        # new_ids(): the next fresh wiz_id

    def add(self, module: Module) -> "Flow":
        self.modules.append(module)
        return self

    def _error(self, m: Module, msg: str, exc: BaseException | None = None) -> WizError:
        """An error about module m (or the part of a fused step that raised exc),
        located in the job file when the module has an origin."""
        m = getattr(exc, "wiz_module", None) or m
        if m.origin is None:
            return WizError(f"step {(m.step or 0) + 1} ({m.name}): {msg}")
        return m.origin.error(m.name, msg, exc)

    # -- validation -----------------------------------------------------------
    def validate(self, static: bool = False, until_line: int | None = None,
                 header_checks: bool = False) -> list[StreamInfo]:
        """Plan and validate the whole chain without touching trace samples.

        static      also skip anything that reads header values (e.g. checking
                    that merged datasets match trace by trace); reading meta.json,
                    header schemas and the SU file layout is still done
        until_line  validate only the modules before the one at this line of the
                    job file, and store the stream entering it in self.stream
                    (see stream_at)
        header_checks  with static: still read the header columns that cheap
                    checks need (e.g. warning that a selection matches no
                    traces); never samples

        Returns the output StreamInfo of each validated step (one per module
        when no planner rule fired).
        """
        if not self.modules:
            raise WizError("flow is empty")
        self.warnings = []
        self.header_checks = header_checks
        modules = self.modules

        if until_line is not None:
            modules = modules[:self._index_at(until_line)]
        for i, m in enumerate(self.modules):
            m.flow, m.step, m.static = self, i, static
            if i >= len(modules):
                continue
            if i == 0 and not m.is_source:
                raise self._error(m, "a flow must start with a source module")
            if i > 0 and m.is_source:
                raise self._error(m, "a source module can only be the first step")
        self.steps = plan(modules) if self.optimize else list(modules)
        for m in self.steps:
            m.static = static           # a fused step passes it on to its parts
        # filled as steps validate, so the streams before a failing step survive
        # the error (editors use them)
        self.infos = infos = []
        info: StreamInfo | None = None
        for m in self.steps:
            try:
                if m.behavior() not in RUNTIME_BEHAVIORS:
                    raise WizError(f"behavior() returned {m.behavior()!r}, expected one of "
                                   f"{', '.join(RUNTIME_BEHAVIORS)}")
                m.check_input(info)
                out = m.validate(info)
                if not isinstance(out, StreamInfo):
                    raise WizError(f"validate() returned {type(out).__name__}, "
                                   f"expected StreamInfo")
                if not hasattr(m, "parts"):          # fused steps apply effects per part
                    out = apply_effects(m, info, out)
            except WizError as e:
                raise self._error(m, _msg(e), e) from None
            infos.append(out)
            info = out
        self.stream = info
        return infos

    def stream_at(self, line: int, static: bool = True) -> StreamInfo | None:
        """The stream entering the module at a job-file line (None: the source).

        The module at a line is the one whose block (its line and indented
        continuation lines) holds it; on a blank or comment line between modules
        it is the next module, and past the last module the stream is the flow's
        output. Modules from that one on are not validated, so their errors
        (e.g. a half-typed line) do not get in the way.
        """
        self.validate(static=static, until_line=line)
        return self.stream

    def _index_at(self, line: int) -> int:
        """Index of the module at a job-file line (len(modules) past the end)."""
        for i, m in enumerate(self.modules):
            o = m.origin
            if o is None:
                raise WizError(f"step {i + 1} ({m.name}) was not read from a job file, "
                               f"so it has no line")
            if line <= (o.end_line or o.line):
                return i
        return len(self.modules)


    # -- fresh trace identities -------------------------------------------------
    def new_ids(self, n: int):
        """n wiz_id values unique within this run (for traces a transform makes):
        above every id the source can produce and every id handed out before."""
        import numpy as np

        if self._next_id is None:
            src = self.steps[0] if self.steps else None
            top = None
            for m in [src, *getattr(src, "parts", ())]:
                if m is not None and top is None:
                    top = m.max_wiz_id()
            self._next_id = (top if top is not None else -1) + 1
        ids = np.arange(self._next_id, self._next_id + n, dtype=np.int64)
        self._next_id += n
        return ids

    # -- execution ------------------------------------------------------------
    def run(self, log_path=None, progress_interval: float = 2.0,
            log_header: str | None = None,
            live_interval: float = 1.0) -> list[ModuleStats]:
        """Validate, then stream all data through the flow. Returns per-module stats.

        Progress goes to stderr at most every progress_interval seconds, and a
        summary table at the end; both are also written to log_path if given,
        preceded by log_header (e.g. the job file text). On a terminal, stderr
        shows a live table instead of the progress lines, redrawn at most every
        live_interval seconds.
        """
        infos = self.validate()
        self._next_id = None
        self.log_path = str(Path(log_path).resolve()) if log_path is not None else None
        stats = [ModuleStats(m.name, (m.step or 0) + 1, m.behavior_label(),
                             vectors_in=len(infos[i - 1].vectors) if i else 0,
                             vectors_out=len(infos[i].vectors))
                 for i, m in enumerate(self.steps)]
        start = time.monotonic()
        self._live = _live_table(sys.stderr, progress_interval,
                                 lambda: _live_lines(stats, time.monotonic() - start))
        handlers = [self._live if self._live is not None else logging.StreamHandler(sys.stderr)]
        handlers[0].setFormatter(logging.Formatter("%(message)s"))
        handlers[0].setLevel(logging.INFO)     # debug messages go to the log file only
        if log_path is not None:
            fh = logging.FileHandler(Path(log_path), mode="w")
            fh.setFormatter(_LogFileFormatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
            if log_header:
                fh.stream.write(log_header.rstrip("\n") + "\n\n")
            handlers.append(fh)
        saved = (log.level, log.propagate)
        log.setLevel(logging.DEBUG)
        log.propagate = False
        for h in handlers:
            log.addHandler(h)

        state = {"next_progress": start + progress_interval,
                 "next_live": start + live_interval, "live_interval": live_interval}
        ok = False
        try:
            log.info("flow: %s", " -> ".join(m.name for m in self.steps))
            if self._live is not None:
                self._live.refresh()
            self._execute(infos, stats, start, progress_interval, state)
            ok = True
        except BaseException:
            for m in self.steps:
                try:
                    m.abort()
                except Exception as e:  # keep the original error
                    log.warning("%s: cleanup failed: %s: %s", m.name, type(e).__name__, e)
            raise
        finally:
            for m, st in zip(self.steps, stats):
                if hasattr(m, "external_seconds"):
                    st.processes = m.processes
                    st.external_seconds = m.external_seconds
            if self._live is not None:
                self._live.stop()            # the summary takes the table's place
            self._summary(stats, time.monotonic() - start, ok)
            for h in handlers:
                log.removeHandler(h)
                h.close()
            log.setLevel(saved[0])
            log.propagate = saved[1]
        return stats

    def _execute(self, infos, stats, start, interval, state) -> None:
        steps = self.steps
        n = len(steps)
        drops = [getattr(m, "drops", None) or m.values.get("drop") or [] for m in steps]
        # attachments of gathers a step received, by key, until it outputs that key
        carry: list[dict] = [{} for _ in steps]
        # transform steps: keys received and not yet output (outputs keep input order)
        pending: list[deque] = [deque() for _ in steps]
        transform = [m.behavior() == "transform" for m in steps]

        def pull(i: int, it: Iterator[Gather], g_in: Gather | None) -> None:
            """Drain module i's output iterator, pushing each gather downstream."""
            st = stats[i]
            while True:
                t = time.perf_counter()
                try:
                    g = next(it)
                except StopIteration:
                    st.seconds += time.perf_counter() - t
                    return
                except WizError as e:
                    raise self._error(steps[i], f"{_msg(e)}{_on(g_in)}", e) from e
                except BrokenPipeError:     # stdout closed (e.g. `| head`); the CLI exits quietly
                    raise
                except Exception as e:
                    raise self._error(steps[i], f"failed{_on(g_in)}: "
                                                f"{type(e).__name__}: {e}", e) from e
                st.seconds += time.perf_counter() - t
                if drops[i] and isinstance(g, Gather):
                    for v in drops[i]:
                        g.vectors.pop(v, None)
                self._check_output(i, g, infos[i],
                                   pending[i].popleft() if transform[i] and pending[i]
                                   else _NO_KEY)
                if carry[i] and g.key is not None:
                    att = carry[i].pop(g.key, None)
                    if att is not None and not g.attachments:
                        g.attachments = att
                st.gathers_out += 1
                st.traces_out += g.ntr
                if i + 1 < n:
                    push(i + 1, g)
                now = time.monotonic()
                if now >= state["next_progress"]:
                    self._progress(stats, now - start)      # also redraws the live table
                    state["next_progress"] = now + interval
                    state["next_live"] = now + state["live_interval"]
                elif self._live is not None and now >= state["next_live"]:
                    self._live.refresh()
                    state["next_live"] = now + state["live_interval"]

        def push(i: int, g: Gather) -> None:
            stats[i].gathers_in += 1
            stats[i].traces_in += g.ntr
            if g.attachments and g.key is not None:
                carry[i][g.key] = g.attachments
            if transform[i]:
                pending[i].append(g.key)
            pull(i, self._call(i, steps[i].process, g), g)

        pull(0, self._call(0, steps[0].generate), None)
        for i in range(1, n):
            pull(i, self._call(i, steps[i].finish), None)

    def _call(self, i: int, fn, *args) -> Iterator[Gather]:
        try:
            return iter(fn(*args))
        except WizError as e:
            raise self._error(self.steps[i], _msg(e), e) from e
        except BrokenPipeError:
            raise
        except Exception as e:
            raise self._error(self.steps[i], f"failed: {type(e).__name__}: {e}", e) from e

    def _check_output(self, i: int, g, info: StreamInfo, key_in=None) -> None:
        m = self.steps[i]
        if not isinstance(g, Gather):
            raise self._error(m, f"produced {type(g).__name__}, expected Gather")
        try:
            g.validate()
        except WizError as e:
            raise self._error(m, f"produced an invalid gather: {e}") from None
        if m.behavior() == "transform":
            if g.nt != info.nt:
                raise self._error(m, f"transform changed nt from {info.nt} to {g.nt} in "
                                     f"gather {g.key}; a transform keeps the trace length")
            if key_in is _NO_KEY:
                raise self._error(m, f"transform produced gather {g.key} with no input "
                                     f"gather left to match it; a transform outputs one "
                                     f"gather per input gather")
            if g.key != key_in:
                raise self._error(m, f"transform turned gather {key_in} into gather "
                                     f"{g.key}; a transform keeps the gather key")
        if set(g.vectors) != set(info.vectors):
            raise self._error(m, f"produced gather {g.key} with vectors {sorted(g.vectors)}, "
                                 f"but validate() declared {sorted(info.vectors)}")
        if g.nt != info.nt:
            raise self._error(m, f"produced gather {g.key} with nt={g.nt}, "
                                 f"but validate() declared nt={info.nt}")

    # -- reporting ------------------------------------------------------------
    def _progress(self, stats: list[ModuleStats], elapsed: float) -> None:
        """The progress line (on a terminal: to the log file only, and the
        live table on stderr is redrawn instead)."""
        src, last = stats[0], stats[-1]
        rate = src.traces_out / elapsed if elapsed > 0 else 0.0
        log.info("%8.1fs  read %d gathers / %d traces (%.0f traces/s)  "
                 "out %d gathers / %d traces",
                 elapsed, src.gathers_out, src.traces_out, rate,
                 last.gathers_out, last.traces_out, extra={"progress": True})
        if self._live is not None:
            self._live.refresh()

    def _summary(self, stats: list[ModuleStats], elapsed: float, ok: bool) -> None:
        lines = _table(stats)
        head = lines[0]
        external = [s for s in stats if s.processes is not None]
        if external:
            lines.append("-" * len(head))       # the module rows end here
        w = max(len("module"), *(len(f"{s.step} {s.name}") for s in stats))
        for s in external:
            lines.append(f"{f'{s.step} {s.name}':<{w}}  {s.processes} external process"
                         f"{'es' * (s.processes != 1)}, {s.external_seconds:.3f} s inside them")
        status = "done" if ok else "FAILED"
        lines.append(f"flow {status} in {elapsed:.3f} s")
        log.info("\n".join(lines), extra={"plain": True})   # no timestamp: keeps columns


_NO_KEY = object()      # _check_output: a transform output with no input left


def _table(stats: list[ModuleStats]) -> list[str]:
    """The per-step table of the summary (and of the live progress): header,
    rule and one row per step."""
    w = max(len("module"), *(len(f"{s.step} {s.name}") for s in stats))
    b = max(len("behavior"), *(len(s.behavior) for s in stats))
    vec = [_vectors(s) for s in stats]
    v = max(len("vectors"), *map(len, vec))
    head = (f"{'module':<{w}}  {'behavior':<{b}}  {'vectors':>{v}}  {'gathers in':>10}  "
            f"{'gathers out':>11}  {'traces in':>10}  {'traces out':>10}  {'seconds':>8}")
    lines = [head, "-" * len(head)]
    for s, n in zip(stats, vec):
        lines.append(f"{f'{s.step} {s.name}':<{w}}  {s.behavior:<{b}}  {n:>{v}}  "
                     f"{s.gathers_in:>10}  {s.gathers_out:>11}  {s.traces_in:>10}  "
                     f"{s.traces_out:>10}  {s.seconds:>8.3f}")
    return lines


def _vectors(s: ModuleStats) -> str:
    """The summary's vectors column: the count through a step, 'in->out' when
    the step changed it (a source shows what it produced)."""
    if s.vectors_in in (0, s.vectors_out):
        return str(s.vectors_out)
    return f"{s.vectors_in}->{s.vectors_out}"


def _live_lines(stats: list[ModuleStats], elapsed: float) -> list[str]:
    """The live progress: the summary's table so far and the elapsed time."""
    lines = _table(stats)
    rate = stats[0].traces_out / elapsed if elapsed > 0 else 0.0
    return lines + ["-" * len(lines[0]),
                    f"running {elapsed:.1f} s, read {stats[0].traces_out} traces "
                    f"({rate:.0f} traces/s)"]


def _live_table(stream, interval: float, render) -> "_LiveTable | None":
    """A _LiveTable on stream if it is a terminal and progress is on; None
    otherwise (plain progress lines)."""
    try:
        tty = stream.isatty()
    except (AttributeError, ValueError):
        return None
    if not tty or interval == float("inf"):
        return None
    return _LiveTable(stream, render)


def _fit(lines: list[str], rows: int) -> list[str]:
    """The live table cut to a terminal of `rows` lines, one kept free for the
    cursor: the first step rows that fit, a note on the hidden ones, and the
    status line (the last of lines, after a rule)."""
    if len(lines) < rows:
        return lines
    if rows < 6:                            # not even one step row: the status only
        return lines[-1:]
    keep = rows - 3                         # header, rule and at least one step row
    hidden = len(lines) - 2 - keep          # step rows not shown
    return lines[:keep] + [f"... {hidden} more step{'s' * (hidden != 1)} "
                           f"(a taller terminal shows them)", lines[-1]]


class _LiveTable(logging.StreamHandler):
    """stderr on a terminal: the progress table (render() -> lines) stays drawn
    below the log messages and is redrawn in place, cursor up and clear to the
    end of the screen, after each message and at each refresh(); progress-line
    records go to the log file only."""

    def __init__(self, stream, render):
        super().__init__(stream)
        self.render = render
        self.lines: list[str] = []      # the table as drawn

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "progress", False):
            return
        self._erase()                   # handle() holds the lock
        super().emit(record)
        self._draw()

    def refresh(self) -> None:
        with self.lock:
            self._erase()
            self._draw()

    def stop(self) -> None:
        """Remove the table; later messages are plain lines."""
        with self.lock:
            self._erase()
            self.render = None

    def _erase(self) -> None:
        if self.lines:
            self.stream.write(f"\x1b[{len(self.lines)}F\x1b[J")
            self.lines = []

    def _draw(self) -> None:
        if self.render is not None:
            cols, rows = shutil.get_terminal_size()
            # no wrapping and no scrolling past the top: the count stays exact
            self.lines = [ln[:cols - 1] for ln in _fit(self.render(), rows)]
            self.stream.write("\n".join(self.lines) + "\n")
        self.flush()


class _LogFileFormatter(logging.Formatter):
    """Timestamped lines, except records logged with extra={"plain": True}
    (the summary table), whose header must line up with the rows below it."""

    def format(self, record: logging.LogRecord) -> str:
        if getattr(record, "plain", False):
            return record.getMessage()
        return super().format(record)


def _msg(e: WizError) -> str:
    return e.msg if isinstance(e, ParamError) else str(e)


def _on(g: Gather | None) -> str:
    return f" on gather {g.key}" if g is not None else ""
