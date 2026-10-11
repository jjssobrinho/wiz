"""Sorting helpers shared by `in` (fused sorts) and `sort`."""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np


def sort_permutation(columns: Mapping[str, np.ndarray], keys) -> np.ndarray:
    """Stable permutation ordering traces by keys ('-key' = descending).

    Descending keys sort on negated dense ranks, which is exact for any
    numeric type (negating int64 values could overflow) and keeps ties in
    input order.
    """
    cols = []
    for k in keys:
        name = k.lstrip("-")
        col = np.asarray(columns[name])
        if k.startswith("-"):
            _, rank = np.unique(col, return_inverse=True)
            col = -rank.reshape(-1).astype(np.int64)
        cols.append(col)
    if not cols or len(cols[0]) == 0:
        return np.arange(len(cols[0]) if cols else 0)
    return np.lexsort(cols[::-1])  # lexsort's primary key is the last one


def runs(values) -> list[slice]:
    """Slices of runs of equal consecutive values (gather boundaries)."""
    values = np.asarray(values)
    if len(values) == 0:
        return []
    bounds = np.flatnonzero(values[1:] != values[:-1]) + 1
    edges = [0, *bounds.tolist(), len(values)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def read_ordered(read: Callable, idx: np.ndarray):
    """read(index) for an arbitrary index order, touching the file in ascending order.

    read takes a slice or an ascending index array and returns (data, headers),
    where data is one array or a dict of arrays (vectors).
    """
    idx = np.asarray(idx)
    if len(idx) == 0 or np.all(idx[1:] > idx[:-1]):
        return read(_as_slice(idx))
    order = np.argsort(idx, kind="stable")
    data, hdr = read(_as_slice(idx[order]))
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    if isinstance(data, dict):
        data = {k: v[back] for k, v in data.items()}
    else:
        data = data[back]
    return data, {k: v[back] for k, v in hdr.items()}


def _as_slice(idx: np.ndarray):
    """A slice when idx is a contiguous ascending run (much faster to read)."""
    if len(idx) and idx[-1] - idx[0] + 1 == len(idx) and np.all(idx[1:] > idx[:-1]):
        return slice(int(idx[0]), int(idx[-1]) + 1)
    return idx
