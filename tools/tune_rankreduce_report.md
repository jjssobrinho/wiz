# rankreduce tuning report

Generated 2026-10-17 02:54 by `tools/tune_rankreduce.py` in 188.1 min (10 processes). The module's defaults are unchanged.

## Dataset

- noisy: `/wizdata/marm_denoise/prod/000_su_to_wiz/p001_noised_input.wiz`
- clean: `/wizdata/marm_denoise/prod/000_su_to_wiz/p001_nonoise_ref.wiz`, merged as vector CLEAN by `in merge=vec(...)` with `match=fldr,tracf` (wiz checks the keys trace by trace); CLEAN is not all zeros
- 27360 traces (240 shots x 114 channels), nt 876, dt 4 ms (3500 ms), t0 0.0, stored sorted by ['channel', 'shot']
- domains tuned: channel (gathers by channel), shot (gathers by shot)

### Noise level estimate (TRACE - CLEAN)

- input SNR 12.9 dB overall; RMS signal 0.02701, noise 0.006127
- kurtosis 20.7 (Gaussian: 3): about 41% of the traces carry noise 12 times stronger (RMS) than the rest, so the noise is not stationary from trace to trace
- noise correlation between adjacent traces: 0.000 (channel gathers), 0.000 (shot gathers) (near 0: incoherent across traces, what f-x rank reduction removes)

| band Hz | share of noise energy | signal/noise in band dB |
|---|---|---|
| 0-5 | 47.9% | -0.1 |
| 5-10 | 40.4% | 8.6 |
| 10-20 | 11.0% | 19.4 |
| 20-40 | 0.7% | 29.3 |
| 40-60 | 0.0% | 20.3 |
| 60-125 | 0.0% | 6.5 |

## Domain comparison

Each set run over all traces in each domain, scored on the 2448 traces held out in both splits (a held-out shot and a held-out channel: no search saw them). Gain = 10 log10(input error energy / output error energy) over those traces; per-shot and per-channel medians over the same traces. Runtime: seconds in rankreduce for all 27360 traces.

| parameters | run in | gain dB | per shot median / p10 | per channel median / p10 | leakage | gain dB, all traces | s (all) |
|---|---|---|---|---|---|---|---|
| channel choice: `method=drr rank=3 damping=2 twin=200 tover=100 xwin=20 xover=10` | channel | 7.34 | 7.30 / -0.68 | 7.50 / 6.37 | 0.051 | 7.15 | 48.4 |
| channel choice: `method=drr rank=3 damping=2 twin=200 tover=100 xwin=20 xover=10` | shot | 5.98 | 6.06 / 1.04 | 6.38 / 4.12 | 0.091 | 5.91 | 48.3 |
| shot choice: `method=drr rank=3 damping=2 twin=750 tover=200 xwin=20 xover=10` | channel | 6.68 | 6.64 / -1.56 | 6.77 / 5.85 | 0.062 | 6.38 | 27.2 |
| shot choice: `method=drr rank=3 damping=2 twin=750 tover=200 xwin=20 xover=10` | shot | 6.19 | 6.23 / 1.76 | 6.47 / 5.16 | 0.062 | 6.19 | 26.8 |
| current placeholders: `method=drr rank=3 damping=4 twin=500 tover=100 xwin=30 xover=10` | channel | 5.97 | 5.65 / -2.67 | 5.90 / 5.44 | 0.050 | 5.64 | 28.9 |
| current placeholders: `method=drr rank=3 damping=4 twin=500 tover=100 xwin=30 xover=10` | shot | 3.19 | 3.27 / -4.01 | 5.13 / 1.49 | 0.094 | 2.95 | 29.5 |

"all traces" includes the tuning gathers, so it favours each domain's own choice.

## Search

Per domain: coarse grid rank [1, 2, 3, 4, 5, 6, 7, 8] x xwin [15, 20, 30, 40, 60] x twin ['250', '500', '1000'] ms x (mssa, drr damping ['2', '3', '4', '6']) with tover 100 ms and xover 10 (the placeholders; at most half the window, so xover 7 at xwin 15), 585 valid sets; then coordinate refinement (rank, xwin, twin, damping, method, tover, xover; a step must gain more than 0.02 dB) until no step helps. Not searched: xwin < 2*rank+1 (the module refuses it) and overlaps above half the window (cost: about 8x the windows at 80% overlap on each axis, for little gain).

## Channel domain (gathers by channel, `sort keys=channel,shot`)

114 gathers of 240..240 traces; 80 tuning, 34 held out (channel = 6, 9, 10, 11, 12, 14, 17, 20, 21, 23, 24, 28, 35, 37, 38, 45, 56, 65, 66, 72, 83, 84, 91, 93, 94, 95, 97, 101, 104, 105, 106, 108, 109, 112). Input SNR per gather: median 11.5 dB (min 10.8, max 20.4); noise correlation between adjacent traces 0.000. 622 parameter sets evaluated on the tuning gathers.

Choice (tuning gathers): 11 sets within 0.5 dB of the best median (7.18 dB); 2 of them within 0.1 dB of the best 10th percentile (6.57 dB); the fastest of those:

**`method=drr rank=3 damping=2 twin=200 tover=100 xwin=20 xover=10`**

- held out: median gain 7.13 dB, 10th percentile 6.47 dB (current placeholders: 5.55 / 5.33 dB); 34 of 34 gathers improved
- leakage corr(NOISE, CLEAN), held-out gathers: median 0.058, 90th percentile 0.068
- runtime on the held-out gathers: 15.3 s in rankreduce (8.6 s with the current placeholders)

| method | rank | damping | twin ms | tover ms | xwin | xover | tune median dB | tune p10 dB | held median dB | held p10 dB | leak (held median) | s (held) |  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| drr | 3 | 2.0 | 200 | 100 | 20 | 10 | 7.18 | 6.52 | 7.13 | 6.47 | 0.058 | 15.3 | **chosen** |
| drr | 3 | 4.0 | 500 | 100 | 30 | 10 | 5.62 | 5.36 | 5.55 | 5.33 | 0.060 | 8.6 | current placeholders |
| drr | 3 | 2.0 | 250 | 100 | 20 | 10 | 7.07 | 6.42 | 7.04 | 6.35 | 0.060 | 11.8 | coarse grid best |
| drr | 3 | 2.0 | 200 | 100 | 20 | 10 | 7.18 | 6.52 | 7.13 | 6.47 | 0.058 | 15.3 | refined best |

### Candidates within the band (best 12 by tuning median)

| method | rank | damping | twin ms | tover ms | xwin | xover | tune median dB | tune p10 dB | held median dB | held p10 dB | leak (held median) | s (held) |  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| drr | 3 | 2.0 | 200 | 100 | 20 | 10 | 7.18 | 6.52 | 7.13 | 6.47 | 0.058 | 15.3 | chosen |
| drr | 3 | 1.5 | 200 | 100 | 20 | 10 | 7.12 | 6.57 | 7.14 | 6.46 | 0.089 | 14.5 |  |
| drr | 3 | 2.0 | 250 | 100 | 20 | 10 | 7.07 | 6.42 | 7.04 | 6.35 | 0.060 | 11.8 |  |
| drr | 3 | 2.0 | 200 | 50 | 20 | 10 | 6.99 | 6.32 | 6.95 | 6.24 | 0.061 | 9.5 |  |
| drr | 3 | 2.5 | 200 | 100 | 20 | 10 | 6.97 | 6.28 | 6.91 | 6.29 | 0.045 | 14.4 |  |
| drr | 3 | 2.0 | 200 | 100 | 25 | 10 | 6.91 | 6.43 | 6.83 | 6.25 | 0.074 | 14.9 |  |
| drr | 2 | 2.0 | 250 | 100 | 15 | 7 | 6.86 | 6.34 | 6.87 | 6.22 | 0.074 | 10.8 |  |
| drr | 3 | 2.0 | 250 | 100 | 25 | 10 | 6.78 | 6.37 | 6.76 | 6.23 | 0.075 | 12.2 |  |
| drr | 4 | 2.0 | 250 | 100 | 30 | 10 | 6.73 | 6.21 | 6.67 | 6.14 | 0.066 | 12.2 |  |
| drr | 3 | 2.0 | 375 | 100 | 20 | 10 | 6.72 | 6.29 | 6.75 | 6.19 | 0.066 | 9.5 |  |
| drr | 3 | 2.0 | 200 | 100 | 20 | 5 | 6.68 | 6.15 | 6.60 | 6.05 | 0.057 | 10.1 |  |

### SNR surface around the choice

Median gain in dB on the tuning gathers, the other parameters as chosen (**\*** = the choice, — = not searched: xwin < 2*rank+1, which the module refuses, or an overlap above half the window).

#### rank x xwin

| rank \ xwin | 20 | 25 | 30 |
|---|---|---|---|
| 1 | 3.92 | 3.17 | 2.53 |
| 2 | 6.60 | 5.82 | 5.22 |
| **3** | **7.18\*** | 6.91 | 6.43 |
| 4 | 6.45 | 6.88 | 6.86 |
| 5 | 5.06 | 6.14 | 6.62 |

#### rank x damping

| rank \ damping | 1.5 | 2 | 2.5 | 3 |
|---|---|---|---|---|
| 1 | 3.40 | 3.92 | 4.21 | 4.43 |
| 2 | 6.11 | 6.60 | 6.79 | 6.81 |
| **3** | 7.12 | **7.18\*** | 6.97 | 6.67 |
| 4 | 6.91 | 6.45 | 5.84 | 5.31 |
| 5 | 5.92 | 5.06 | 4.38 | 3.87 |

#### twin x xwin

| twin \ xwin | 20 | 25 | 30 |
|---|---|---|---|
| **200** | **7.18\*** | 6.91 | 6.43 |
| 250 | 7.07 | 6.78 | 6.28 |
| 375 | 6.72 | 6.42 | 6.00 |

### Coarse grid, best 15 (tuning gathers)

| set | median dB | p10 dB | s |
|---|---|---|---|
| `method=drr rank=3 damping=2 twin=250 tover=100 xwin=20 xover=10` | 7.07 | 6.42 | 104.9 |
| `method=drr rank=2 damping=2 twin=250 tover=100 xwin=15 xover=7` | 6.86 | 6.34 | 94.7 |
| `method=drr rank=4 damping=2 twin=250 tover=100 xwin=30 xover=10` | 6.73 | 6.21 | 114.0 |
| `method=drr rank=2 damping=3 twin=250 tover=100 xwin=20 xover=10` | 6.66 | 6.27 | 109.8 |
| `method=drr rank=2 damping=3 twin=250 tover=100 xwin=15 xover=7` | 6.66 | 6.11 | 104.4 |
| `method=drr rank=3 damping=2 twin=500 tover=100 xwin=20 xover=10` | 6.57 | 6.09 | 38.6 |
| `method=drr rank=3 damping=3 twin=250 tover=100 xwin=20 xover=10` | 6.56 | 5.93 | 110.0 |
| `method=drr rank=2 damping=4 twin=250 tover=100 xwin=20 xover=10` | 6.55 | 6.13 | 72.3 |
| `method=drr rank=5 damping=2 twin=250 tover=100 xwin=30 xover=10` | 6.54 | 5.99 | 113.1 |
| `method=drr rank=5 damping=2 twin=250 tover=100 xwin=40 xover=10` | 6.47 | 6.01 | 65.5 |
| `method=drr rank=2 damping=2 twin=250 tover=100 xwin=20 xover=10` | 6.47 | 6.13 | 109.3 |
| `method=drr rank=6 damping=2 twin=250 tover=100 xwin=40 xover=10` | 6.45 | 5.98 | 66.0 |
| `method=drr rank=3 damping=3 twin=250 tover=100 xwin=30 xover=10` | 6.39 | 6.01 | 111.9 |
| `method=drr rank=4 damping=3 twin=250 tover=100 xwin=30 xover=10` | 6.34 | 5.85 | 113.6 |
| `method=drr rank=4 damping=2 twin=250 tover=100 xwin=20 xover=10` | 6.34 | 5.78 | 63.4 |

### Coordinate refinement

| step | set | median dB |
|---|---|---|
| coarse grid best | `method=drr rank=3 damping=2 twin=250 tover=100 xwin=20 xover=10` | 7.07 |
| twin -> 200.0 | `method=drr rank=3 damping=2 twin=200 tover=100 xwin=20 xover=10` | 7.18 |

## Shot domain (gathers by shot, `sort keys=shot,channel`)

240 gathers of 114..114 traces; 168 tuning, 72 held out (shot = 1, 6, 8, 11, 19, 21, 22, 25, 32, 34, 35, 37, 39, 40, 42, 45, 46, 48, 56, 57, 58, 64, 70, 71, 72, 76, 79, 80, 82, 85, 93, 94, 102, 108, 112, 115, 116, 122, 124, 127, 129, 135, 142, 146, 148, 156, 161, 163, 164, 165, 167, 170, 175, 177, 182, 183, 189, 192, 198, 199, 209, 210, 213, 214, 218, 219, 221, 222, 225, 227, 230, 240). Input SNR per gather: median 13.1 dB (min 8.0, max 31.4); noise correlation between adjacent traces 0.000. 636 parameter sets evaluated on the tuning gathers.

Choice (tuning gathers): 5 sets within 0.5 dB of the best median (6.40 dB); 1 of them within 0.1 dB of the best 10th percentile (3.52 dB); the fastest of those:

**`method=drr rank=3 damping=2 twin=750 tover=200 xwin=20 xover=10`**

- held out: median gain 6.30 dB, 10th percentile 2.74 dB (current placeholders: 3.24 / -2.97 dB); 68 of 72 gathers improved
- leakage corr(NOISE, CLEAN), held-out gathers: median 0.058, 90th percentile 0.099
- runtime on the held-out gathers: 8.1 s in rankreduce (8.9 s with the current placeholders)

| method | rank | damping | twin ms | tover ms | xwin | xover | tune median dB | tune p10 dB | held median dB | held p10 dB | leak (held median) | s (held) |  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| drr | 3 | 2.0 | 750 | 200 | 20 | 10 | 6.01 | 3.52 | 6.30 | 2.74 | 0.058 | 8.1 | **chosen** |
| drr | 3 | 4.0 | 500 | 100 | 30 | 10 | 2.57 | -1.72 | 3.24 | -2.97 | 0.095 | 8.9 | current placeholders |
| drr | 3 | 2.0 | 1000 | 100 | 20 | 10 | 5.61 | 2.60 | 5.92 | 2.45 | 0.073 | 6.7 | coarse grid best |
| drr | 3 | 1.5 | 750 | 200 | 20 | 10 | 6.40 | 3.11 | 6.79 | 2.79 | 0.103 | 8.1 | refined best |

### Candidates within the band (best 12 by tuning median)

| method | rank | damping | twin ms | tover ms | xwin | xover | tune median dB | tune p10 dB | held median dB | held p10 dB | leak (held median) | s (held) |  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| drr | 3 | 1.5 | 750 | 200 | 20 | 10 | 6.40 | 3.11 | 6.79 | 2.79 | 0.103 | 8.1 |  |
| drr | 3 | 2.0 | 750 | 200 | 20 | 10 | 6.01 | 3.52 | 6.30 | 2.74 | 0.058 | 8.1 | chosen |
| drr | 3 | 1.5 | 750 | 100 | 20 | 10 | 6.00 | 2.43 | 6.38 | 2.11 | 0.125 | 8.1 |  |
| drr | 3 | 1.5 | 750 | 200 | 20 | 5 | 5.91 | 2.97 | 6.33 | 2.79 | 0.106 | 5.9 |  |
| drr | 3 | 1.5 | 750 | 200 | 25 | 10 | 5.91 | 1.87 | 6.23 | 2.09 | 0.138 | 7.7 |  |

### SNR surface around the choice

Median gain in dB on the tuning gathers, the other parameters as chosen (**\*** = the choice, — = not searched: xwin < 2*rank+1, which the module refuses, or an overlap above half the window).

#### rank x xwin

| rank \ xwin | 20 | 25 | 30 |
|---|---|---|---|
| 1 | -3.10 | -3.82 | -4.27 |
| 2 | 5.91 | 4.72 | 3.82 |
| **3** | **6.01\*** | 5.92 | 5.48 |
| 4 | 5.00 | 5.48 | 5.65 |
| 5 | 3.79 | 4.67 | 5.14 |

#### rank x damping

| rank \ damping | 1.5 | 2 | 2.5 | 3 |
|---|---|---|---|---|
| 1 | -3.47 | -3.10 | -2.93 | -2.83 |
| 2 | 5.51 | 5.91 | 5.86 | 5.68 |
| **3** | 6.40 | **6.01\*** | 5.55 | 5.15 |
| 4 | 5.78 | 5.00 | 4.36 | 3.91 |
| 5 | 4.64 | 3.79 | 3.20 | 2.76 |

#### twin x xwin

| twin \ xwin | 20 | 25 | 30 |
|---|---|---|---|
| 500 | 5.70 | 3.81 | 2.31 |
| **750** | **6.01\*** | 5.92 | 5.48 |
| 1000 | 5.64 | 5.26 | 4.94 |
| 1500 | 5.07 | 4.53 | 3.88 |

### Coarse grid, best 15 (tuning gathers)

| set | median dB | p10 dB | s |
|---|---|---|---|
| `method=drr rank=3 damping=2 twin=1000 tover=100 xwin=20 xover=10` | 5.61 | 2.60 | 32.5 |
| `method=drr rank=3 damping=2 twin=500 tover=100 xwin=20 xover=10` | 5.43 | 2.56 | 70.5 |
| `method=drr rank=2 damping=2 twin=1000 tover=100 xwin=15 xover=7` | 5.39 | 1.41 | 50.2 |
| `method=drr rank=2 damping=2 twin=500 tover=100 xwin=15 xover=7` | 5.34 | 1.41 | 33.2 |
| `method=drr rank=3 damping=2 twin=250 tover=100 xwin=20 xover=10` | 5.29 | 2.32 | 104.9 |
| `method=drr rank=4 damping=2 twin=250 tover=100 xwin=30 xover=10` | 5.27 | 2.13 | 112.5 |
| `method=drr rank=5 damping=2 twin=250 tover=100 xwin=40 xover=10` | 5.11 | 2.02 | 123.3 |
| `method=drr rank=4 damping=2 twin=1000 tover=100 xwin=30 xover=10` | 5.08 | 1.64 | 54.3 |
| `method=drr rank=6 damping=2 twin=250 tover=100 xwin=40 xover=10` | 5.08 | 2.61 | 125.8 |
| `method=drr rank=3 damping=2 twin=250 tover=100 xwin=15 xover=7` | 5.00 | 2.98 | 100.5 |
| `method=drr rank=5 damping=2 twin=250 tover=100 xwin=30 xover=10` | 4.93 | 2.62 | 112.6 |
| `method=drr rank=2 damping=3 twin=1000 tover=100 xwin=15 xover=7` | 4.92 | 1.54 | 26.5 |
| `method=drr rank=2 damping=3 twin=1000 tover=100 xwin=20 xover=10` | 4.91 | 0.42 | 58.5 |
| `method=drr rank=3 damping=2 twin=1000 tover=100 xwin=15 xover=7` | 4.89 | 3.15 | 51.8 |
| `method=drr rank=2 damping=3 twin=500 tover=100 xwin=15 xover=7` | 4.87 | 1.65 | 62.5 |

### Coordinate refinement

| step | set | median dB |
|---|---|---|
| coarse grid best | `method=drr rank=3 damping=2 twin=1000 tover=100 xwin=20 xover=10` | 5.61 |
| twin -> 750.0 | `method=drr rank=3 damping=2 twin=750 tover=100 xwin=20 xover=10` | 5.77 |
| damping -> 1.5 | `method=drr rank=3 damping=1.5 twin=750 tover=100 xwin=20 xover=10` | 6.00 |
| tover -> 200.0 | `method=drr rank=3 damping=1.5 twin=750 tover=200 xwin=20 xover=10` | 6.40 |

Runtimes in the search tables are seconds inside rankreduce with 10 processes sharing the machine; the held-out and comparison runtimes were measured one run at a time.
