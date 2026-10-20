"""f-x rank reduction of a 2-D panel (traces x samples), numpy only.

For each window of the panel and each frequency slice in a band, the spatial
samples x[0..M-1] (one complex value per trace) form the Hankel matrix

    H[i, j] = x[i + j],   L = M // 2 + 1 rows, K = M - L + 1 columns

which has rank r for r linear events. Truncating its SVD to the first `rank`
singular values and averaging the anti-diagonals back to a vector removes
random noise:

    mssa  Oropeza & Sacchi (2011), Simultaneous seismic data denoising and
          reconstruction via multichannel singular spectrum analysis,
          Geophysics 76(3), V25-V32 (here with one spatial axis: f-x SSA)
    drr   Huang, Wang, Chen, Li & Gan (2016), Damped multichannel singular
          spectrum analysis for 3D random noise attenuation, Geophysics 81(4),
          V261-V270: the kept singular values are damped,
          s_i -> s_i * (1 - (s_{rank+1} / s_i) ** damping), which removes the
          noise TSVD leaves in the signal subspace; a large damping gives mssa

Consecutive traces are taken as equally spaced. Windows are processed
untapered, then merged with separable weights a(t) * b(x) normalized by their
sums, so the weights of all windows add up to exactly one at every sample
(any overlap, including the last window, which is anchored at the end).
Frequencies outside the band and all-zero (dead) traces are left unchanged.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

Ramp = Callable[[np.ndarray], np.ndarray]
BATCH_SAMPLES = 1 << 22   # windows run through one batched FFT + SVD: at most ~4M samples


def cosine(u: np.ndarray) -> np.ndarray:
    """sin^2 ramp: w(u) + w(1 - u) = 1."""
    return np.sin(0.5 * np.pi * u) ** 2


# -- the Hankel matrix ----------------------------------------------------------
def hankel(x: np.ndarray) -> np.ndarray:
    """(nf, M) -> (nf, L, K): one Hankel matrix per row, H[f, i, j] = x[f, i + j]."""
    m = x.shape[-1]
    k = m - (m // 2 + 1) + 1
    return sliding_window_view(x, k, axis=-1).copy()


def antidiag_mean(h: np.ndarray) -> np.ndarray:
    """(nf, L, K) -> (nf, L + K - 1): the mean of each anti-diagonal (inverse of hankel)."""
    nf, l, k = h.shape
    out = np.zeros((nf, l + k - 1), h.dtype)
    for i in range(l):
        out[:, i:i + k] += h[:, i, :]
    return out / np.convolve(np.ones(l), np.ones(k))


def reduce_rank(h: np.ndarray, rank: int, damping: float | None = None) -> np.ndarray:
    """Truncated (damping None) or damped truncated SVD of a stack of matrices.

    Unchanged when rank >= min(L, K) (nothing to truncate, and drr has no
    s_{rank+1} to estimate the noise from).
    """
    if rank >= min(h.shape[-2:]):
        return h
    u, s, vh = np.linalg.svd(h, full_matrices=False)
    kept = s[:, :rank]
    if damping is not None:
        noise = s[:, rank:rank + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(kept > 0, (noise / kept) ** damping, 0.0)
        kept = kept * (1.0 - ratio)
    return (u[:, :, :rank] * kept[:, None, :]) @ vh[:, :rank, :]


# -- windows --------------------------------------------------------------------
def window_starts(n: int, length: int, overlap: int) -> list[int]:
    """Starts of windows of `length` along n samples, hop length - overlap; the
    last one ends at n. One window of n samples when n <= length."""
    if n <= length:
        return [0]
    starts = list(range(0, n - length + 1, length - overlap))
    if starts[-1] != n - length:
        starts.append(n - length)
    return starts


def windows(n: int, length: int, overlap: int,
            ramp: Ramp = cosine) -> list[tuple[int, np.ndarray]]:
    """(start, weights) of each window along n samples.

    Each edge shared with a neighbour ramps over the actual overlap of the two
    (wider for the last window), at half-sample positions so no weight is 0;
    the ends of the axis are not ramped. With a complementary ramp
    (w(u) + w(1 - u) = 1, as cosine and linear) the raw weights already add up
    to one where only two windows overlap; merge() normalizes in any case.
    """
    starts = window_starts(n, length, overlap)
    size = min(length, n)
    out = []
    for i, s in enumerate(starts):
        w = np.ones(size)
        if i > 0:
            o = starts[i - 1] + size - s
            if o > 0:
                w[:o] *= ramp((np.arange(o) + 0.5) / o)
        if i + 1 < len(starts):
            o = s + size - starts[i + 1]
            if o > 0:
                w[size - o:] *= ramp((np.arange(o)[::-1] + 0.5) / o)
        out.append((s, w))
    return out


def weight_sum(n: int, wins: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Sum of the window weights at every sample (the merge normalizer)."""
    total = np.zeros(n)
    for s, w in wins:
        total[s:s + len(w)] += w
    return total


# -- the f-x operator -----------------------------------------------------------
def fast_length(n: int) -> int:
    """Smallest 5-smooth integer >= n (a fast FFT length)."""
    m = max(n, 1)
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def fx_windows(blocks: np.ndarray, dt: float, rank: int, damping: float | None = None,
               fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """Rank-reduce a stack of untapered windows (B, M traces, n samples; dt in ms)
    in f-x: one FFT, one batched SVD and one inverse FFT for the whole stack."""
    nb, m, n = blocks.shape
    nfft = fast_length(n)
    spec = np.fft.rfft(blocks, n=nfft, axis=2)
    freqs = np.fft.rfftfreq(nfft, dt / 1000.0)
    band = np.flatnonzero((freqs >= fmin) & (freqs <= (np.inf if fmax is None else fmax)))
    if not band.size:
        return blocks
    slices = spec[:, :, band].transpose(0, 2, 1).reshape(-1, m)   # (B * nf, M)
    live = np.any(slices != 0, axis=1)
    if live.any():
        slices[live] = antidiag_mean(reduce_rank(hankel(slices[live]), rank, damping))
    spec[:, :, band] = slices.reshape(nb, band.size, m).transpose(0, 2, 1)
    return np.fft.irfft(spec, n=nfft, axis=2)[:, :, :n]


def fx_window(block: np.ndarray, dt: float, rank: int, damping: float | None = None,
              fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """Rank-reduce one untapered window (M traces, n samples, dt in ms) in f-x."""
    return fx_windows(block[None], dt, rank, damping, fmin, fmax)[0]


def fx_rank_reduce(data: np.ndarray, dt: float, rank: int, damping: float | None = None,
                   fmin: float = 0.0, fmax: float | None = None,
                   nt_win: int = 125, nt_over: int = 25, nx_win: int = 40,
                   nx_over: int = 10, ramp: Ramp = cosine,
                   op: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """Rank-reduce a panel (ntr, nt) window by window; returns float32 (ntr, nt).

    Windows are nt_win samples by nx_win traces, overlapping by nt_over and
    nx_over. Windows of the same shape are processed together (fx_windows),
    BATCH_SAMPLES at a time, so most of the work runs in numpy without the GIL.
    op(block) -> block replaces the f-x operator, one window at a time (tests
    pass an identity to check the merge). Dead traces stay zero.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"expected a 2-D panel (ntr, nt), got shape {data.shape}")
    ntr, nt = data.shape
    t_wins = windows(nt, nt_win, nt_over, ramp)
    x_wins = windows(ntr, nx_win, nx_over, ramp)
    acc = np.zeros((ntr, nt))
    groups: dict[tuple[int, int], list] = {}       # windows by shape, live ones only
    for xs, b in x_wins:
        for ts, a in t_wins:
            block = data[xs:xs + len(b), ts:ts + len(a)]
            if block.any():
                groups.setdefault(block.shape, []).append((xs, b, ts, a))
    for (m, n), wins in groups.items():
        step = max(1, BATCH_SAMPLES // (m * fast_length(n)))
        for i in range(0, len(wins), step):
            part = wins[i:i + step]
            blocks = np.stack([data[xs:xs + m, ts:ts + n] for xs, _, ts, _ in part])
            blocks = blocks.astype(np.float64)
            if op is None:
                out = fx_windows(blocks, dt, rank, damping, fmin, fmax)
            else:
                out = np.stack([op(blk) for blk in blocks])
            for (xs, b, ts, a), o in zip(part, out):
                acc[xs:xs + m, ts:ts + n] += o * b[:, None] * a[None, :]
    acc /= weight_sum(ntr, x_wins)[:, None] * weight_sum(nt, t_wins)[None, :]
    acc[~np.any(data != 0, axis=1)] = 0.0
    return acc.astype(np.float32)
