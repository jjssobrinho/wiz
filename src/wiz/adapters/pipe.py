"""Running an external program with concurrent writes, reads and stderr capture.

A Pipe owns one subprocess and three threads: a writer feeding stdin from a
bounded queue (so the flow waits when the program is slow to read), a reader
that always drains stdout into a parser (so a program writing before it has
read everything never blocks), and a stderr reader keeping the last lines for
error messages. Exceptions from the threads are re-raised in the caller.
"""
from __future__ import annotations

import logging
import queue
import shlex
import signal
import subprocess
import threading
import time
from collections import deque

from ..dataset import WizError

STDERR_LINES = 20
_CHUNK = 1 << 16


class Counters:
    """Per-module instrumentation of external programs (safe across threads)."""

    def __init__(self):
        self.processes = 0
        self.seconds = 0.0          # wall time from start to exit, summed over processes
        self._lock = threading.Lock()

    def started(self) -> None:
        with self._lock:
            self.processes += 1

    def ran(self, seconds: float) -> None:
        with self._lock:
            self.seconds += seconds


class Pipe:
    """One running program. parser.feed(bytes) gets stdout as it arrives; its
    results are collected and handed out by take()."""

    def __init__(self, cmd: list[str], program: str, parser, log: logging.Logger,
                 counters: Counters, queue_size: int = 4):
        self.cmd, self.program, self.parser = cmd, program, parser
        self.cmdline = shlex.join(cmd)
        self.log, self.counters = log, counters
        self.tail: deque[str] = deque(maxlen=STDERR_LINES)
        self.inq: queue.Queue = queue.Queue(maxsize=queue_size)
        self.out: list = []
        self.lock = threading.Lock()
        self.error: BaseException | None = None   # from the reader (parsing)
        self.broken = False                         # the program stopped reading stdin
        self.written = 0
        self.rc: int | None = None
        log.debug("%s: %s", program, self.cmdline)
        self.start = time.perf_counter()
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE)
        except OSError as e:
            raise WizError(f"{program}: cannot start {self.cmdline}: {e}") from None
        counters.started()
        self.threads = [threading.Thread(target=f, name=f"{program}-{f.__name__}", daemon=True)
                        for f in (self._write, self._read, self._stderr)]
        for t in self.threads:
            t.start()

    # -- threads --------------------------------------------------------------
    def _write(self) -> None:
        stdin = self.proc.stdin
        while True:
            item = self.inq.get()
            if item is None:
                break
            if self.broken:
                continue                # keep draining so send() never blocks forever
            try:
                stdin.write(item)
                self.written += len(item)
            except (BrokenPipeError, OSError):
                self.broken = True
        try:
            stdin.close()
        except (BrokenPipeError, OSError):
            self.broken = True

    def _read(self) -> None:
        stdout = self.proc.stdout
        try:
            while True:
                chunk = stdout.read1(_CHUNK) if hasattr(stdout, "read1") else stdout.read(_CHUNK)
                if not chunk:
                    break
                if self.error is None:
                    got = self.parser.feed(chunk)
                    if got is not None:
                        with self.lock:
                            self.out.append(got)
            if self.error is None:
                self.parser.close()
        except BaseException as e:      # noqa: BLE001 - re-raised in the caller
            self.error = e
            self._kill()
            stdout.read()               # drain whatever is left so nothing blocks

    def _stderr(self) -> None:
        for raw in self.proc.stderr:
            line = raw.decode(errors="replace").rstrip("\n")
            self.tail.append(line)
            self.log.debug("%s: stderr: %s", self.program, line)

    # -- caller side ----------------------------------------------------------
    def send(self, data: bytes) -> None:
        self.check()
        if self.broken:         # the program stopped reading (most likely it failed)
            self.finish()       # raises
        self.inq.put(data)

    def take(self) -> list:
        """Everything the parser produced since the last call."""
        self.check()
        with self.lock:
            out, self.out = self.out, []
        return out

    def check(self) -> None:
        if self.error is not None:
            raise self.error

    def finish(self) -> list:
        """Close stdin, wait for the program, raise on failure; the remaining output."""
        self.inq.put(None)
        for t in self.threads:
            t.join()
        self.rc = self.proc.wait()
        self.counters.ran(time.perf_counter() - self.start)
        self.check()                    # a parse error killed the program: report it
        if self.rc != 0:
            raise self.failure()
        if self.broken:
            raise self.failure(f"exited after reading only {self.written} bytes of its "
                               f"input (it stopped reading stdin)")
        return self.take()

    def failure(self, what: str | None = None) -> WizError:
        if what is None:
            rc = self.rc
            what = (f"was killed by signal {_signal_name(-rc)}" if rc is not None and rc < 0
                    else f"failed with exit status {rc}")
        lines = [f"{self.program} {what}", f"  command: {self.cmdline}"]
        if self.tail:
            lines.append(f"  stderr (last {len(self.tail)} lines):")
            lines += [f"    {s}" for s in self.tail]
        else:
            lines.append("  stderr: (empty)")
        return WizError("\n".join(lines))

    def _kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()

    def abort(self) -> None:
        """Kill the program and release the threads (after a failure elsewhere)."""
        self._kill()
        try:
            while True:
                self.inq.get_nowait()
        except queue.Empty:
            pass
        self.inq.put(None)
        for t in self.threads:
            t.join(timeout=5)
        if self.rc is None:
            self.rc = self.proc.wait()
            self.counters.ran(time.perf_counter() - self.start)


class Running:
    """The pipes started by run() and not finished yet, so an abort from another
    thread (a failed flow) can kill programs that worker threads wait on."""

    def __init__(self):
        self._pipes: set[Pipe] = set()
        self._lock = threading.Lock()
        self.killed = False

    def add(self, p: Pipe) -> None:
        with self._lock:
            if self.killed:
                p._kill()
            self._pipes.add(p)

    def discard(self, p: Pipe) -> None:
        with self._lock:
            self._pipes.discard(p)

    def kill(self) -> None:
        with self._lock:
            self.killed = True
            for p in self._pipes:
                p._kill()


def run(cmd: list[str], program: str, payload: bytes, parser, log, counters,
        running: Running | None = None) -> list:
    """Run a program once on a payload; the parser's results (concurrent I/O).
    With running=, the pipe is registered there while it runs."""
    p = Pipe(cmd, program, parser, log, counters)
    if running is not None:
        running.add(p)
    try:
        view = memoryview(payload)
        for a in range(0, len(view), 1 << 20):
            p.send(view[a:a + (1 << 20)])
        return p.finish()
    except BaseException:
        p.abort()
        raise
    finally:
        if running is not None:
            running.discard(p)


def _signal_name(n: int) -> str:
    try:
        return signal.Signals(n).name
    except ValueError:
        return str(n)
