"""Ordered parallel work for modules that process gathers independently.

The work happens in other processes (sfradon, suradon, ...) or in numpy code
that releases the GIL (rankreduce's batched SVDs), so threads are enough. A
module prepares each gather in the main
thread (payloads, command lines, checks that may fail early), hands the slow
part to OrderedWorkers, and finishes the results in the main thread, in input
order, so outputs and log lines are the same as with one worker.

    pool = OrderedWorkers(workers, name)
    for item, result in pool.push(item, fn, *args):   # done items, in order
        ...
    for item, result in pool.drain():                 # at the end
        ...
    pool.close(cancel=True)                           # after a failure
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Iterator


class OrderedWorkers:
    """Runs fn(*args) on up to `workers` threads; results come back in the order
    the items were pushed. At most `lookahead` (default 2 x workers) items are
    in flight: push() then waits for the oldest. An exception from fn is raised
    when its item's turn comes."""

    def __init__(self, workers: int, name: str, lookahead: int | None = None):
        self.workers = workers
        self.lookahead = lookahead or 2 * workers
        self.name = name
        self._ex: ThreadPoolExecutor | None = None
        self._pending: deque[tuple[Any, Future]] = deque()

    def push(self, item, fn: Callable, *args) -> Iterator[tuple[Any, Any]]:
        """Start fn(*args) for item; yield (item, result) of the items now done
        at the front of the queue (waiting for the oldest if the queue is full)."""
        if self._ex is None:
            self._ex = ThreadPoolExecutor(self.workers, thread_name_prefix=self.name)
        self._pending.append((item, self._ex.submit(fn, *args)))
        while self._pending and (len(self._pending) >= self.lookahead
                                 or self._pending[0][1].done()):
            yield self._pop()

    def drain(self) -> Iterator[tuple[Any, Any]]:
        """(item, result) of every item still in flight, in order."""
        while self._pending:
            yield self._pop()

    def _pop(self) -> tuple[Any, Any]:
        item, fut = self._pending.popleft()
        return item, fut.result()

    def close(self, cancel: bool = False) -> None:
        """Stop the threads; cancel=True drops the items not started yet (the
        caller kills the programs already running)."""
        if self._ex is not None:
            self._ex.shutdown(wait=True, cancel_futures=cancel)
            self._ex = None
        if cancel:
            self._pending.clear()
