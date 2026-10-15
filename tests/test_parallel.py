"""OrderedWorkers: parallel work, results in input order."""
import threading
import time

import pytest

from wiz.runtime.parallel import OrderedWorkers


def slow(i, pause):
    time.sleep(pause)
    return i * 10


def test_results_in_input_order_although_later_items_finish_first():
    pool = OrderedWorkers(4, "t")
    got = []
    for i in range(8):
        got += pool.push(i, slow, i, 0.05 * (8 - i))    # the first item is the slowest
    got += pool.drain()
    pool.close()
    assert got == [(i, i * 10) for i in range(8)]


def test_parallel_and_bounded():
    active, peak, lock = [0], [0], threading.Lock()

    def work(i):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return i

    pool = OrderedWorkers(3, "t", lookahead=4)
    start = time.perf_counter()
    in_flight = []
    for i in range(12):
        list(pool.push(i, work, i))
        in_flight.append(len(pool._pending))
    list(pool.drain())
    pool.close()
    assert peak[0] == 3                                  # never more than `workers` at once
    assert max(in_flight) <= 4                           # nor more than `lookahead` queued
    assert time.perf_counter() - start < 12 * 0.05 * 0.7  # faster than one by one


def test_an_error_surfaces_at_its_turn():
    def work(i):
        if i == 2:
            raise ValueError("item 2")
        return i

    pool = OrderedWorkers(2, "t")
    got = []
    with pytest.raises(ValueError, match="item 2"):
        for i in range(5):
            for _, r in pool.push(i, work, i):
                got.append(r)
        for _, r in pool.drain():
            got.append(r)
    pool.close(cancel=True)
    assert got == [0, 1]                                 # the items before it came out
    assert not pool._pending
