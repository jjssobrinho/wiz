"""Flow: an ordered chain of configured modules, validated up front and streamed.

Gathers are pushed through the chain one at a time, depth first: each output of
module i is handed to module i+1 before module i is asked for its next output,
so only a few gathers are alive at once (plus whatever modules buffer).
Every call into a module is timed individually, so the reported seconds are the
time spent inside that module, excluding its neighbours.
"""
from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from ..dataset import WizError
from .errors import JobError, ParamError
from .gather import Gather, StreamInfo
from .module import Module

log = logging.getLogger("wiz.flow")


@dataclass
class ModuleStats:
    name: str
    gathers_in: int = 0
    gathers_out: int = 0
    traces_in: int = 0
    traces_out: int = 0
    seconds: float = 0.0


class Flow:
    def __init__(self, modules: Iterable[Module] = ()):
        self.modules: list[Module] = list(modules)
        self.infos: list[StreamInfo] | None = None

    def add(self, module: Module) -> "Flow":
        self.modules.append(module)
        return self

    def _error(self, i: int, msg: str, exc: BaseException | None = None) -> WizError:
        """An error about step i, located in the job file when the module has an origin."""
        m = self.modules[i]
        if m.origin is None:
            return WizError(f"step {i + 1} ({m.name}): {msg}")
        line, col = m.origin.locate(exc)
        return JobError(m.origin.path, line, col, m.name, msg)

    # -- validation -----------------------------------------------------------
    def validate(self) -> list[StreamInfo]:
        """Validate the whole chain without touching data; return each module's output info."""
        if not self.modules:
            raise WizError("flow is empty")
        infos: list[StreamInfo] = []
        info: StreamInfo | None = None
        for i, m in enumerate(self.modules):
            m.flow, m.step = self, i
            if i == 0 and not m.is_source:
                raise self._error(i, "a flow must start with a source module")
            if i > 0 and m.is_source:
                raise self._error(i, "a source module can only be the first step")
            try:
                m.check_input(info)
                out = m.validate(info)
            except WizError as e:
                raise self._error(i, _msg(e), e) from None
            if not isinstance(out, StreamInfo):
                raise self._error(i, f"validate() returned {type(out).__name__}, "
                                     f"expected StreamInfo")
            infos.append(out)
            info = out
        self.infos = infos
        return infos

    # -- execution ------------------------------------------------------------
    def run(self, log_path=None, progress_interval: float = 2.0,
            log_header: str | None = None) -> list[ModuleStats]:
        """Validate, then stream all data through the flow. Returns per-module stats.

        Progress goes to stderr at most every progress_interval seconds, and a
        summary table at the end; both are also written to log_path if given,
        preceded by log_header (e.g. the job file text).
        """
        infos = self.validate()
        stats = [ModuleStats(m.name) for m in self.modules]
        handlers = [logging.StreamHandler(sys.stderr)]
        handlers[0].setFormatter(logging.Formatter("%(message)s"))
        if log_path is not None:
            fh = logging.FileHandler(Path(log_path), mode="w")
            fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
            if log_header:
                fh.stream.write(log_header.rstrip("\n") + "\n\n")
            handlers.append(fh)
        saved = (log.level, log.propagate)
        log.setLevel(logging.INFO)
        log.propagate = False
        for h in handlers:
            log.addHandler(h)

        start = time.monotonic()
        state = {"next_progress": start + progress_interval}
        ok = False
        try:
            log.info("flow: %s", " -> ".join(m.name for m in self.modules))
            self._execute(infos, stats, start, progress_interval, state)
            ok = True
        except BaseException:
            for m in self.modules:
                try:
                    m.abort()
                except Exception as e:  # keep the original error
                    log.warning("%s: cleanup failed: %s: %s", m.name, type(e).__name__, e)
            raise
        finally:
            self._summary(stats, time.monotonic() - start, ok)
            for h in handlers:
                log.removeHandler(h)
                h.close()
            log.setLevel(saved[0])
            log.propagate = saved[1]
        return stats

    def _execute(self, infos, stats, start, interval, state) -> None:
        n = len(self.modules)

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
                    raise self._error(i, f"{_msg(e)}{_on(g_in)}", e) from e
                except Exception as e:
                    raise self._error(i, f"failed{_on(g_in)}: {type(e).__name__}: {e}") from e
                st.seconds += time.perf_counter() - t
                self._check_output(i, g, infos[i])
                st.gathers_out += 1
                st.traces_out += g.ntr
                if i + 1 < n:
                    push(i + 1, g)
                now = time.monotonic()
                if now >= state["next_progress"]:
                    self._progress(stats, now - start)
                    state["next_progress"] = now + interval

        def push(i: int, g: Gather) -> None:
            stats[i].gathers_in += 1
            stats[i].traces_in += g.ntr
            pull(i, self._call(i, self.modules[i].process, g), g)

        pull(0, self._call(0, self.modules[0].generate), None)
        for i in range(1, n):
            pull(i, self._call(i, self.modules[i].finish), None)

    def _call(self, i: int, fn, *args) -> Iterator[Gather]:
        try:
            return iter(fn(*args))
        except WizError as e:
            raise self._error(i, _msg(e), e) from e
        except Exception as e:
            raise self._error(i, f"failed: {type(e).__name__}: {e}") from e

    def _check_output(self, i: int, g, info: StreamInfo) -> None:
        if not isinstance(g, Gather):
            raise self._error(i, f"produced {type(g).__name__}, expected Gather")
        try:
            g.validate()
        except WizError as e:
            raise self._error(i, f"produced an invalid gather: {e}") from None
        if g.nt != info.nt:
            raise self._error(i, f"produced gather {g.key} with nt={g.nt}, "
                                 f"but validate() declared nt={info.nt}")

    # -- reporting ------------------------------------------------------------
    def _progress(self, stats: list[ModuleStats], elapsed: float) -> None:
        src, last = stats[0], stats[-1]
        rate = src.traces_out / elapsed if elapsed > 0 else 0.0
        log.info("%8.1fs  read %d gathers / %d traces (%.0f traces/s)  "
                 "out %d gathers / %d traces",
                 elapsed, src.gathers_out, src.traces_out, rate,
                 last.gathers_out, last.traces_out)

    def _summary(self, stats: list[ModuleStats], elapsed: float, ok: bool) -> None:
        w = max(len("module"), *(len(f"{i + 1} {s.name}") for i, s in enumerate(stats)))
        head = (f"{'module':<{w}}  {'gathers in':>10}  {'gathers out':>11}  "
                f"{'traces in':>10}  {'traces out':>10}  {'seconds':>8}")
        lines = [head, "-" * len(head)]
        for i, s in enumerate(stats):
            lines.append(f"{f'{i + 1} {s.name}':<{w}}  {s.gathers_in:>10}  "
                         f"{s.gathers_out:>11}  {s.traces_in:>10}  {s.traces_out:>10}  "
                         f"{s.seconds:>8.3f}")
        status = "done" if ok else "FAILED"
        lines.append(f"flow {status} in {elapsed:.3f} s")
        log.info("\n".join(lines))


def _msg(e: WizError) -> str:
    return e.msg if isinstance(e, ParamError) else str(e)


def _on(g: Gather | None) -> str:
    return f" on gather {g.key}" if g is not None else ""
