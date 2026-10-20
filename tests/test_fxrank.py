"""wiz.fxrank: the f-x rank-reduction kernel, without a flow."""
import numpy as np
import pytest

from wiz import fxrank
from wiz.modules.mute import TAPER_SHAPES

DT, NT, NX = 4.0, 256, 48


def events(nx=NX, nt=NT, dips=(0.0, 1.5, -2.5), times=(200.0, 500.0, 800.0), f=25.0):
    """Linear events (Ricker, f Hz): time = t + dip * trace index, ms."""
    t = DT * np.arange(nt)
    out = np.zeros((nx, nt))
    for dip, t0 in zip(dips, times):
        for i in range(nx):
            a = (np.pi * f * (t - t0 - dip * i) / 1000) ** 2
            out[i] += (1 - 2 * a) * np.exp(-a)
    return out


def snr(clean, est):
    """10*log10(||clean||^2 / ||clean - est||^2), dB (the one SNR definition the
    tests share)."""
    clean, est = np.asarray(clean, np.float64), np.asarray(est, np.float64)
    return 10 * np.log10((clean ** 2).sum() / ((clean - est) ** 2).sum())


def test_snr_definition():
    clean = np.ones((2, 5))
    assert snr(clean, clean * 0.9) == pytest.approx(20.0)      # error 10% -> 20 dB


# ----------------------------------------------------------------------------
# Hankel matrix and SVD
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("m", [5, 6, 7, 40, 41])
def test_antidiagonal_mean_inverts_hankel(m):
    x = np.random.default_rng(m).standard_normal((3, m)) + 1j
    h = fxrank.hankel(x)
    assert h.shape == (3, m // 2 + 1, m - m // 2)
    assert h[1, 2, 1] == x[1, 3]
    np.testing.assert_allclose(fxrank.antidiag_mean(h), x, rtol=0, atol=1e-14)


def test_plane_waves_have_the_rank_of_their_count():
    """A frequency slice of r plane waves is a sum of r exponentials: rank r."""
    k = np.arange(30)
    x = (np.exp(0.3j * k) + 2 * np.exp(-1.1j * k) + 0.5 * np.exp(2.0j * k))[None]
    h = fxrank.hankel(x)
    np.testing.assert_allclose(fxrank.reduce_rank(h, 3), h, atol=1e-10)
    assert np.abs(fxrank.reduce_rank(h, 2) - h).max() > 0.1


def test_damping_formula_and_its_limit():
    h = fxrank.hankel(np.random.default_rng(1).standard_normal((4, 21)) + 0j)
    u, s, vh = np.linalg.svd(h, full_matrices=False)
    damped = s[:, :3] * (1 - (s[:, 3:4] / s[:, :3]) ** 2)
    expect = (u[:, :, :3] * damped[:, None, :]) @ vh[:, :3, :]
    np.testing.assert_allclose(fxrank.reduce_rank(h, 3, 2.0), expect, atol=1e-12)
    np.testing.assert_allclose(fxrank.reduce_rank(h, 3, 1e6), fxrank.reduce_rank(h, 3),
                               atol=1e-8)


def test_rank_too_high_or_zero_slices_change_nothing():
    h = fxrank.hankel(np.random.default_rng(2).standard_normal((2, 7)) + 0j)   # 4 x 4
    assert fxrank.reduce_rank(h, 4) is h
    z = np.zeros((2, 4, 4), complex)
    assert not np.isnan(fxrank.reduce_rank(z, 1, 3.0)).any()


# ----------------------------------------------------------------------------
# windows: the merged weights add up to one
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("n, length, overlap", [
    (100, 20, 0), (100, 20, 5), (101, 20, 5), (100, 20, 19), (10, 20, 5), (20, 20, 5),
    (21, 20, 5), (97, 13, 6), (3, 2, 1),
])
@pytest.mark.parametrize("shape", list(TAPER_SHAPES))
def test_window_weights_sum_to_unity(n, length, overlap, shape):
    wins = fxrank.windows(n, length, overlap, TAPER_SHAPES[shape])
    starts = [s for s, _ in wins]
    assert starts[0] == 0 and starts[-1] + len(wins[-1][1]) == n       # cover, none short
    assert all(len(w) == min(length, n) for _, w in wins)
    assert all((w > 0).all() for _, w in wins)                         # never divide by 0
    total = fxrank.weight_sum(n, wins)
    norm = [w / total[s:s + len(w)] for s, w in wins]
    np.testing.assert_allclose(fxrank.weight_sum(n, list(zip(starts, norm))), 1.0,
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("shape", ["cosine", "linear"])
def test_complementary_ramps_sum_to_one_unnormalized(shape):
    wins = fxrank.windows(100, 20, 5, TAPER_SHAPES[shape])     # hop 15: 0..75, then 80
    total = fxrank.weight_sum(100, wins)
    np.testing.assert_allclose(total, 1.0, atol=1e-12)


def test_identity_operator_reproduces_the_panel():
    data = np.random.default_rng(3).standard_normal((53, 301)).astype(np.float32)
    out = fxrank.fx_rank_reduce(data, DT, 2, nt_win=40, nt_over=12, nx_win=11, nx_over=4,
                                ramp=TAPER_SHAPES["blackman"], op=lambda b: b)
    np.testing.assert_allclose(out, data, rtol=0, atol=1e-6)


# ----------------------------------------------------------------------------
# the f-x operator
# ----------------------------------------------------------------------------
def naive(data, rank, damping=None, fmin=0.0, fmax=None):
    """One window, loops and an explicit Hankel matrix: the reference."""
    m, n = data.shape
    nfft = fxrank.fast_length(n)
    spec = np.fft.rfft(data, n=nfft, axis=1)
    freqs = np.fft.rfftfreq(nfft, DT / 1000)
    l = m // 2 + 1
    k = m - l + 1
    for f in range(len(freqs)):
        if not fmin <= freqs[f] <= (fmax or np.inf) or not spec[:, f].any():
            continue
        x = spec[:, f]
        h = np.array([[x[i + j] for j in range(k)] for i in range(l)])
        u, s, vh = np.linalg.svd(h, full_matrices=False)
        keep = s[:rank].copy()
        if damping is not None:
            keep *= 1 - (s[rank] / keep) ** damping
        h = (u[:, :rank] * keep) @ vh[:rank]
        y = np.zeros(m, complex)
        c = np.zeros(m)
        for i in range(l):
            for j in range(k):
                y[i + j] += h[i, j]
                c[i + j] += 1
        spec[:, f] = y / c
    return np.fft.irfft(spec, n=nfft, axis=1)[:, :n]


@pytest.mark.parametrize("damping", [None, 3.0])
def test_vectorized_equals_naive(damping):
    data = events(nx=21, nt=100) + 0.3 * np.random.default_rng(4).standard_normal((21, 100))
    got = fxrank.fx_window(data, DT, 3, damping, 5.0, 90.0)
    np.testing.assert_allclose(got, naive(data, 3, damping, 5.0, 90.0), atol=1e-10)


@pytest.mark.parametrize("batch", [fxrank.BATCH_SAMPLES, 1000, 1])
def test_batched_windows_equal_one_at_a_time(monkeypatch, batch):
    # 47 traces x 230 samples: four window shapes (the last window of each axis is
    # anchored at the end), a dead trace and a dead window; small batches split
    # the stacks into several chunks
    data = events(nx=47, nt=230) + 0.3 * np.random.default_rng(5).standard_normal((47, 230))
    data[9] = 0.0
    data[30:, 100:140] = 0.0
    kw = dict(nt_win=64, nt_over=16, nx_win=20, nx_over=6)
    expect = fxrank.fx_rank_reduce(
        data, DT, 3, 2.0, 5.0, 90.0, **kw,
        op=lambda b: fxrank.fx_window(b, DT, 3, 2.0, 5.0, 90.0))
    monkeypatch.setattr(fxrank, "BATCH_SAMPLES", batch)
    got = fxrank.fx_rank_reduce(data, DT, 3, 2.0, 5.0, 90.0, **kw)
    np.testing.assert_allclose(got, expect, rtol=0, atol=1e-6)


def test_noise_free_linear_events_pass():
    clean = events()
    out = fxrank.fx_rank_reduce(clean, DT, 3, nt_win=NT, nt_over=0, nx_win=NX, nx_over=0)
    assert snr(clean, out) > 40


def test_out_of_band_unchanged():
    """100 Hz sinusoids of random amplitude and phase (high rank across traces)
    above fmax=60 come back as they were; with fmax=Nyquist they do not."""
    t = DT * np.arange(250) / 1000                     # nfft 250: 100 Hz is a bin
    rng = np.random.default_rng(5)
    amp, phase = rng.uniform(0.5, 2, (15, 1)), rng.uniform(0, 2 * np.pi, (15, 1))
    data = amp * np.sin(2 * np.pi * 100 * t + phase)
    np.testing.assert_allclose(fxrank.fx_window(data, DT, 1, fmax=60.0), data, atol=1e-12)
    assert np.abs(fxrank.fx_window(data, DT, 1) - data).max() > 0.1


def test_dead_traces_stay_zero():
    data = events() + 0.2 * np.random.default_rng(7).standard_normal((NX, NT))
    data[[0, 17, 18]] = 0
    out = fxrank.fx_rank_reduce(data, DT, 3, nt_win=64, nt_over=16, nx_win=20, nx_over=6)
    assert not out[[0, 17, 18]].any()
    assert out[1].any()


def test_drr_removes_more_noise_than_mssa():
    clean = events()
    """Input SNR about 5.4 dB: mssa gains about 3 dB, drr damping=3 about 7 (more
    as damping decreases, tending to mssa as it grows)."""
    noisy = clean + 0.1 * np.random.default_rng(8).standard_normal(clean.shape)
    kw = dict(nt_win=64, nt_over=16, nx_win=24, nx_over=8)
    mssa = snr(clean, fxrank.fx_rank_reduce(noisy, DT, 3, **kw))
    drr = {k: snr(clean, fxrank.fx_rank_reduce(noisy, DT, 3, k, **kw)) for k in (2, 3, 8)}
    assert mssa > snr(clean, noisy) + 2
    assert drr[3] > mssa + 3
    assert drr[2] > drr[3] > drr[8] > mssa


# ----------------------------------------------------------------------------
# the kernel's contract and the cases the design names
# ----------------------------------------------------------------------------
KW = dict(nt_win=64, nt_over=16, nx_win=20, nx_over=6)


def test_float32_in_same_shape_float32_out():
    data = np.random.default_rng(10).standard_normal((33, 150)).astype(np.float32)
    out = fxrank.fx_rank_reduce(data, DT, 2, **KW)
    assert out.shape == data.shape and out.dtype == np.float32
    with pytest.raises(ValueError, match="expected a 2-D panel"):
        fxrank.fx_rank_reduce(data[0], DT, 2)


def test_single_noise_free_linear_event_rank_1_passes():
    """One event dipping a whole sample per trace is exactly one plane wave per
    frequency (rank 1), here over several spatial windows and one time window
    (an event cut by a time window edge is not a plane wave in that window)."""
    clean = events(dips=(DT,), times=(300.0,)).astype(np.float32)
    out = fxrank.fx_rank_reduce(clean, DT, 1, nt_win=NT, nt_over=0, nx_win=20, nx_over=6)
    np.testing.assert_allclose(out, clean, rtol=0, atol=1e-6 * np.abs(clean).max())


@pytest.mark.parametrize("damping", [None, 3.0])
def test_rank_at_least_the_hankel_size_is_the_identity(damping):
    """M = 20 traces per window: a 11 x 10 Hankel matrix, rank 10 keeps everything."""
    data = np.random.default_rng(11).standard_normal((53, 200)).astype(np.float32)
    for rank in (10, 25):
        out = fxrank.fx_rank_reduce(data, DT, rank, damping, **KW)
        np.testing.assert_allclose(out, data, rtol=0, atol=1e-5)


def test_merged_weights_sum_to_one_in_time_and_space():
    """The 2-D merge normalizer is the product of the two 1-D sums, so every
    sample of the panel, edges and corners included, gets total weight 1."""
    ntr, nt = 53, 301
    tw = fxrank.windows(nt, 40, 12, TAPER_SHAPES["blackman"])
    xw = fxrank.windows(ntr, 11, 4, TAPER_SHAPES["blackman"])
    norm = np.outer(fxrank.weight_sum(ntr, xw), fxrank.weight_sum(nt, tw))
    total = np.zeros((ntr, nt))
    for xs, b in xw:
        for ts, a in tw:
            total[xs:xs + len(b), ts:ts + len(a)] += np.outer(b, a) / norm[xs:xs + len(b),
                                                                          ts:ts + len(a)]
    np.testing.assert_allclose(total, 1.0, rtol=0, atol=1e-12)
    assert total[0, 0] == pytest.approx(1) and total[-1, -1] == pytest.approx(1)


def test_gather_narrower_than_xwin_is_one_spatial_window():
    data = (events(nx=15) + 0.1 * np.random.default_rng(12).standard_normal((15, NT)))
    data = data.astype(np.float32)
    out = fxrank.fx_rank_reduce(data, DT, 3, nt_win=NT, nt_over=0, nx_win=40, nx_over=10)
    np.testing.assert_allclose(out, fxrank.fx_window(data.astype(np.float64), DT, 3),
                               rtol=0, atol=1e-6)
    assert not np.allclose(out, data)


def test_single_trace_is_unchanged():
    data = np.random.default_rng(13).standard_normal((1, NT)).astype(np.float32)
    np.testing.assert_allclose(fxrank.fx_rank_reduce(data, DT, 1, **KW), data, atol=1e-6)


def test_all_zero_panel_stays_zero():
    out = fxrank.fx_rank_reduce(np.zeros((30, NT), np.float32), DT, 3, 2.0, **KW)
    assert not out.any() and out.dtype == np.float32


def test_band_limits_what_is_removed():
    """One time window: the removed part has no energy outside [fmin, fmax], and
    noise inside the band is reduced."""
    clean = events()
    noisy = (clean + 0.1 * np.random.default_rng(14).standard_normal(clean.shape))
    noisy = noisy.astype(np.float32)
    out = fxrank.fx_rank_reduce(noisy, DT, 3, None, 10.0, 60.0, nt_win=NT, nt_over=0,
                                nx_win=24, nx_over=8)
    spec = np.abs(np.fft.rfft((noisy - out).astype(np.float64), axis=1))
    freqs = np.fft.rfftfreq(NT, DT / 1000)
    outside = (freqs < 10) | (freqs > 60)
    assert spec[:, outside].max() < 1e-5 * spec[:, ~outside].max()
    assert snr(clean, out) > snr(clean, noisy)
