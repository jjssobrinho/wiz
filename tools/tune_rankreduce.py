#!/usr/bin/env python
"""Tune rankreduce's defaults on a controlled pair: noisy data and the same traces
without noise. Not part of the wiz package; needs only what wiz needs (numpy).

Every score comes from the real module run through a Flow:

    in file=NOISY merge=vec(CLEAN_FILE, TRACE, CLEAN) match=fldr,tracf select=...
    sort keys=...            the domain: channel gathers or shot gathers
    rankreduce <params> out=DEN noise=NOISE
    <score>                  per gather: SNR gain in dB, leakage corr(NOISE, CLEAN)

so the merge's match keys guarantee the alignment and the tuning measures what
users run. SNR is the tests' shared definition (tests/test_fxrank.py: snr).

In each domain: a coarse grid, then coordinate refinement around the best set,
scored on that domain's tuning gathers (about 70%). Choice, on the tuning
gathers: the sets within 0.5 dB of the best median gain, then the best 10th
percentile (within 0.1 dB), then the cheapest. Held-out gathers (about 30%) are
only reported, so they never steer the choice.

The domains are compared on the traces held out in both splits (a held-out
channel and a held-out shot), which neither search saw.

    python tools/tune_rankreduce.py [--domains channel,shot] [--jobs N] [--quick]

Writes tools/tune_rankreduce_report.md.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one BLAS thread per process
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse                                         # noqa: E402
import itertools                                        # noqa: E402
import multiprocessing as mp                            # noqa: E402
import sys                                              # noqa: E402
import time                                             # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime                           # noqa: E402
from pathlib import Path                                # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "src"), str(REPO / "tests")]

import numpy as np                                      # noqa: E402

import wiz                                              # noqa: E402
from test_fxrank import snr                             # noqa: E402  (the shared SNR)
from wiz.modules.io import In                           # noqa: E402
from wiz.modules.rankreduce import RankReduce           # noqa: E402
from wiz.modules.sort import Sort                       # noqa: E402
from wiz.runtime import Flow, Module                    # noqa: E402

DATA = Path("/wizdata/marm_denoise/prod/000_su_to_wiz")
NOISY = DATA / "p001_noised_input.wiz"
CLEAN = DATA / "p001_nonoise_ref.wiz"
REPORT = REPO / "tools" / "tune_rankreduce_report.md"
MATCH = "fldr,tracf"
# domain -> sort keys; the first key makes the gathers
DOMAINS = {"channel": "channel,shot", "shot": "shot,channel"}

# the module's placeholder defaults (TODO-TUNE), for comparison
CURRENT = dict(method="drr", rank=3, damping=4.0, twin=500.0, tover=100.0, xwin=30, xover=10)
GRID = dict(rank=range(1, 9), xwin=(15, 20, 30, 40, 60), twin=(250.0, 500.0, 1000.0),
            damping=(2.0, 3.0, 4.0, 6.0))
# refinement: the values each coordinate may step to (neighbours in these lists)
STEPS = dict(rank=list(range(1, 13)),
             xwin=[11, 15, 20, 25, 30, 35, 40, 50, 60, 80],
             twin=[200.0, 250.0, 375.0, 500.0, 750.0, 1000.0, 1500.0],
             damping=[1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0],
             tover=[50.0, 100.0, 200.0],
             xover=[5, 10, 15])
ORDER = ("method", "rank", "damping", "twin", "tover", "xwin", "xover")
BAND_DB, P10_TIE_DB, MIN_MOVE_DB = 0.5, 0.1, 0.02


# -- flows ------------------------------------------------------------------------
def make_flow(sort: str, select: str | None, params: dict | None, last: Module) -> Flow:
    mods = [In(file=str(NOISY), merge=f"vec({CLEAN}, TRACE, CLEAN)", match=MATCH,
               **({"select": select} if select else {})),
            Sort(keys=sort)]
    if params is not None:
        mods.append(RankReduce(**params, out="DEN", noise="NOISE"))
    return Flow([*mods, last])


def selector(key: str, values: list[float]) -> str:
    return f"list({key}, {', '.join(f'{v:g}' for v in values)})"


class Score(Module):
    """Per gather: input SNR, output SNR, leakage corr(NOISE, CLEAN); passes nothing on."""
    name = "score"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rows: dict[float, tuple[float, float, float]] = {}

    def process(self, g):
        clean = g.vectors["CLEAN"].astype(np.float64)
        if not clean.any():
            raise RuntimeError(f"CLEAN is all zeros in gather {g.key}")
        noise = g.vectors["NOISE"].astype(np.float64)
        nn = np.sqrt((noise ** 2).sum() * (clean ** 2).sum())
        leak = float((noise * clean).sum() / nn) if nn > 0 else 0.0
        self.rows[float(g.key[0])] = (snr(clean, g.vectors["TRACE"]),
                                      snr(clean, g.vectors["DEN"]), leak)
        return ()


def evaluate(params: dict, domain: str, keys: list[float]) -> dict:
    """rankreduce with params on the gathers of a domain with these key values."""
    sort = DOMAINS[domain]
    score = Score()
    t = time.perf_counter()
    stats = make_flow(sort, selector(sort.split(",")[0], keys), params, score).run(
        progress_interval=1e9)
    wall = time.perf_counter() - t
    rows = score.rows
    return {"gain": {k: r[1] - r[0] for k, r in rows.items()},
            "leak": {k: r[2] for k, r in rows.items()},
            "seconds": next(s for s in stats if s.name == "rankreduce").seconds,
            "wall": wall}


class TraceScore(Module):
    """Per trace energies, keyed by (shot, channel): clean, input error, output
    error, noise.clean, noise^2; any trace partition can be scored afterwards."""
    name = "tracescore"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.parts: list[np.ndarray] = []

    def process(self, g):
        c = g.vectors["CLEAN"].astype(np.float64)
        x = g.vectors["TRACE"].astype(np.float64)
        d = g.vectors["DEN"].astype(np.float64)
        n = g.vectors["NOISE"].astype(np.float64)
        self.parts.append(np.column_stack([
            g.headers["shot"], g.headers["channel"], (c ** 2).sum(1), ((x - c) ** 2).sum(1),
            ((d - c) ** 2).sum(1), (n * c).sum(1), (n ** 2).sum(1)]))
        return ()


def evaluate_traces(params: dict, domain: str) -> dict:
    """Every trace through rankreduce in a domain; per-trace energies and the runtime."""
    ts = TraceScore()
    stats = make_flow(DOMAINS[domain], None, params, ts).run(progress_interval=1e9)
    return {"rows": np.concatenate(ts.parts),
            "seconds": next(s for s in stats if s.name == "rankreduce").seconds}


def _quiet() -> None:
    """Worker processes: the flows' progress and summaries go nowhere."""
    sys.stderr = open(os.devnull, "w")


# -- parameter sets ---------------------------------------------------------------
def norm(p: dict) -> dict:
    p = dict(p)
    if p["method"] == "mssa":
        p["damping"] = None
    return p


def pkey(p: dict) -> tuple:
    return tuple(norm(p)[k] for k in ORDER)


def valid(p: dict) -> str | None:
    """Why p is not searched (None: fine): the module refuses xwin < 2*rank+1, and
    overlaps above half the window are left out (each extra window costs a full
    window's SVDs: 80% overlap is about 8 times the work of 0% on each axis)."""
    if p["xwin"] < 2 * p["rank"] + 1:
        return "xwin < 2*rank+1"
    if p["xover"] > p["xwin"] / 2:
        return "xover > xwin/2"
    if p["tover"] > p["twin"] / 2:
        return "tover > twin/2"
    return None


def coarse_grid() -> list[dict]:
    out = []
    for rank, xwin, twin in itertools.product(GRID["rank"], GRID["xwin"], GRID["twin"]):
        base = dict(rank=rank, xwin=xwin, twin=twin, tover=min(CURRENT["tover"], twin / 2),
                    xover=min(CURRENT["xover"], xwin // 2))
        out.append(norm({**base, "method": "mssa", "damping": None}))
        out += [{**base, "method": "drr", "damping": d} for d in GRID["damping"]]
    return [p for p in out if valid(p) is None]


def neighbours(p: dict, name: str, reach: int = 1) -> list[dict]:
    if name == "method":
        other = "mssa" if p["method"] == "drr" else "drr"
        return [norm({**p, "method": other,
                      "damping": None if other == "mssa" else CURRENT["damping"]})]
    if name == "damping" and p["method"] != "drr":
        return []
    steps, v = STEPS[name], p[name]
    i = min(range(len(steps)), key=lambda j: abs(steps[j] - v))
    out = []
    for j in range(i - reach, i + reach + 1):
        if 0 <= j < len(steps) and steps[j] != v:
            q = {**p, name: steps[j]}
            if valid(q) is None:
                out.append(q)
    return out


def stats_of(res: dict, keys: list[float]) -> tuple[float, float]:
    g = np.array([res["gain"][k] for k in keys])
    return float(np.median(g)), float(np.percentile(g, 10))


def label(p: dict) -> str:
    d = f" damping={p['damping']:g}" if p["method"] == "drr" else ""
    return (f"method={p['method']} rank={p['rank']}{d} twin={p['twin']:g} "
            f"tover={p['tover']:g} xwin={p['xwin']} xover={p['xover']}")


# -- one domain's search ------------------------------------------------------------
class Search:
    def __init__(self, domain: str, tune: list[float], pool: ProcessPoolExecutor):
        self.domain, self.tune, self.pool = domain, tune, pool
        self.results: dict[tuple, dict] = {}        # on the tuning gathers
        self.params: dict[tuple, dict] = {}

    def run(self, sets: list[dict], what: str) -> None:
        todo: dict[tuple, dict] = {}
        for p in sets:
            if pkey(p) not in self.results:
                todo.setdefault(pkey(p), norm(p))
        if not todo:
            return
        t = time.monotonic()
        futures = {self.pool.submit(evaluate, p, self.domain, self.tune): k
                   for k, p in todo.items()}
        for n, f in enumerate(as_completed(futures), 1):
            k = futures[f]
            self.results[k], self.params[k] = f.result(), todo[k]
            if n % 25 == 0 or n == len(todo):
                print(f"  [{self.domain}] {what}: {n}/{len(todo)} sets "
                      f"({time.monotonic() - t:.0f} s)", flush=True)

    def median(self, p) -> float:
        return stats_of(self.results[pkey(p)], self.tune)[0]

    def best(self) -> dict:
        return self.params[max(self.results,
                               key=lambda k: stats_of(self.results[k], self.tune)[0])]


def surface(search: Search, center: dict, a: str, b: str, reach=2) -> str:
    """Median gain on the tuning gathers over (a, b) around center; * marks it."""
    av = sorted({center[a], *(q[a] for q in neighbours(center, a, reach))})
    bv = sorted({center[b], *(q[b] for q in neighbours(center, b, reach))})
    sets = [{**center, a: x, b: y} for x in av for y in bv]
    search.run([s for s in sets if valid(s) is None], f"surface {a} x {b}")
    rows = []
    for x in av:
        row = [f"**{x:g}**" if x == center[a] else f"{x:g}"]
        for y in bv:
            s = {**center, a: x, b: y}
            if valid(s) is not None:
                row.append("—")
                continue
            m = search.median(s)
            row.append(f"**{m:.2f}\\***" if (x, y) == (center[a], center[b]) else f"{m:.2f}")
        rows.append(row)
    return table([f"{a} \\ {b}"] + [f"{y:g}" for y in bv], rows)


def tune_domain(domain: str, tune: list[float], held: list[float],
                pool: ProcessPoolExecutor) -> dict:
    search = Search(domain, tune, pool)
    grid = coarse_grid()
    print(f"[{domain}] coarse grid: {len(grid)} valid sets", flush=True)
    search.run(grid, "coarse grid")
    coarse_best = search.best()
    path = [("coarse grid best", label(coarse_best), search.median(coarse_best))]
    cur = coarse_best
    for _ in range(4):                                  # coordinate refinement passes
        moved = False
        for name in ("rank", "xwin", "twin", "damping", "method", "tover", "xover"):
            cands = neighbours(cur, name)
            search.run(cands, f"refine {name}")
            better = [q for q in cands if search.median(q) > search.median(cur) + MIN_MOVE_DB]
            if better:
                cur = max(better, key=search.median)
                path.append((f"{name} -> {cur[name] if cur[name] is not None else 'none'}",
                             label(cur), search.median(cur)))
                moved = True
        if not moved:
            break
    refined_best = cur
    search.run([CURRENT], "current placeholders")

    # the choice, on the tuning gathers: robust, then cheap
    scored = {k: (*stats_of(r, tune), r["seconds"]) for k, r in search.results.items()}
    top = max(v[0] for v in scored.values())
    band = [k for k, v in scored.items() if v[0] >= top - BAND_DB]
    top10 = max(scored[k][1] for k in band)
    robust = [k for k in band if scored[k][1] >= top10 - P10_TIE_DB]
    chosen_k = min(robust, key=lambda k: scored[k][2])
    chosen = search.params[chosen_k]

    print(f"[{domain}] surfaces around {label(chosen)}", flush=True)
    pairs = [("rank", "xwin")] + ([("rank", "damping")] if chosen["method"] == "drr" else []) \
        + [("twin", "xwin")]
    surfaces = [(a, b, surface(search, chosen, a, b)) for a, b in pairs]

    print(f"[{domain}] held-out gathers", flush=True)       # one at a time: fair runtimes
    report = {chosen_k: chosen, pkey(CURRENT): norm(CURRENT),
              pkey(coarse_best): coarse_best, pkey(refined_best): refined_best}
    for k in sorted(band, key=lambda k: -scored[k][0])[:12]:
        report.setdefault(k, search.params[k])
    held_res = {k: evaluate(p, domain, held) for k, p in report.items()}
    return dict(domain=domain, search=search, grid=grid, path=path, scored=scored, top=top,
                band=band, top10=top10, robust=robust, chosen_k=chosen_k, chosen=chosen,
                coarse_best=coarse_best, refined_best=refined_best, surfaces=surfaces,
                held_res=held_res, tune=tune, held=held, runs=len(search.results))


# -- dataset description ------------------------------------------------------------
class Describe(Module):
    """Noise (TRACE - CLEAN) statistics and per gather input SNR, in one domain."""
    name = "describe"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.snr: dict[float, float] = {}
        self.tr_rms, self.adj, self.ntr = [], [], []
        self.s2 = self.n2 = self.n4 = self.cnt = 0.0
        self.spec_n = self.spec_c = 0.0

    def process(self, g):
        clean = g.vectors["CLEAN"].astype(np.float64)
        n = g.vectors["TRACE"].astype(np.float64) - clean
        self.ntr.append(g.ntr)
        self.snr[float(g.key[0])] = snr(clean, g.vectors["TRACE"]) if clean.any() else np.nan
        self.s2 += (clean ** 2).sum()
        self.n2 += (n ** 2).sum()
        self.n4 += (n ** 4).sum()
        self.cnt += n.size
        self.tr_rms.append(np.sqrt((n ** 2).mean(axis=1)))
        self.spec_n = self.spec_n + (np.abs(np.fft.rfft(n, axis=1)) ** 2).sum(axis=0)
        self.spec_c = self.spec_c + (np.abs(np.fft.rfft(clean, axis=1)) ** 2).sum(axis=0)
        a, b = n[:-1], n[1:]
        den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
        ok = den > 0
        if ok.any():
            self.adj.append(float(np.mean((a * b).sum(axis=1)[ok] / den[ok])))
        return ()


def describe(domain: str, nt: int, dt: float) -> dict:
    d = Describe()
    make_flow(DOMAINS[domain], None, None, d).run(progress_interval=1e9)
    if d.s2 == 0:
        sys.exit("CLEAN is all zeros: the merge brought no signal")
    rms = np.concatenate(d.tr_rms)
    var = d.n2 / d.cnt
    split = 3 * np.median(rms)
    freqs = np.fft.rfftfreq(nt, dt / 1000)
    bands = []
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 60), (60, 500 / dt + 0.01)):
        m = (freqs >= lo) & (freqs < hi)
        bands.append((lo, min(hi, 500 / dt), d.spec_n[m].sum() / d.spec_n.sum(),
                      10 * np.log10(d.spec_c[m].sum() / d.spec_n[m].sum())))
    noisy = rms > split
    return {"snr": d.snr, "snr_all": 10 * np.log10(d.s2 / d.n2),
            "rms_signal": float(np.sqrt(d.s2 / d.cnt)), "rms_noise": float(np.sqrt(var)),
            "kurtosis": float(d.n4 / d.cnt / var ** 2), "noisy_frac": float(noisy.mean()),
            "noisy_ratio": float(np.median(rms[noisy]) / np.median(rms[~noisy]))
            if noisy.any() else 1.0,
            "adj": float(np.mean(d.adj)), "bands": bands, "ntr": d.ntr}


# -- comparison on common held-out traces ---------------------------------------------
def score_rows(rows: np.ndarray, mask: np.ndarray) -> dict:
    r = rows[mask]
    c2, e_in, e_out, nc, n2 = (r[:, i].sum() for i in range(2, 7))
    gain = 10 * np.log10(e_in / e_out)
    leak = nc / np.sqrt(n2 * c2) if n2 > 0 else 0.0

    def per(col):
        out = []
        for v in np.unique(r[:, col]):
            s = r[r[:, col] == v]
            if s[:, 3].sum() > 0 and s[:, 4].sum() > 0:
                out.append(10 * np.log10(s[:, 3].sum() / s[:, 4].sum()))
        return np.array(out)
    shots, chans = per(0), per(1)
    return {"gain": gain, "leak": leak, "ntr": int(mask.sum()),
            "shot_median": float(np.median(shots)), "shot_p10": float(np.percentile(shots, 10)),
            "chan_median": float(np.median(chans)), "chan_p10": float(np.percentile(chans, 10))}


# -- report helpers ------------------------------------------------------------------
def fmt(v, nd=2):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def domain_section(r: dict, desc: dict, key: str) -> list[str]:
    search, tune, held, held_res = r["search"], r["tune"], r["held"], r["held_res"]
    scored, chosen_k = r["scored"], r["chosen_k"]

    def row(k, note=""):
        p = search.params.get(k) or norm(CURRENT)
        tm, tp = stats_of(search.results[k], tune)
        hm, hp = stats_of(held_res[k], held) if k in held_res else (None, None)
        leak = float(np.median(list(held_res[k]["leak"].values()))) if k in held_res else None
        secs = held_res[k]["seconds"] if k in held_res else None
        return [p["method"], p["rank"], fmt(p["damping"], 1) if p["damping"] else "—",
                f"{p['twin']:g}", f"{p['tover']:g}", p["xwin"], p["xover"], fmt(tm), fmt(tp),
                fmt(hm), fmt(hp), fmt(leak, 3), fmt(secs, 1), note]

    head = ["method", "rank", "damping", "twin ms", "tover ms", "xwin", "xover",
            "tune median dB", "tune p10 dB", "held median dB", "held p10 dB",
            "leak (held median)", "s (held)", ""]
    ch = held_res[chosen_k]
    ch_leak, ch_gain = np.array(list(ch["leak"].values())), np.array(list(ch["gain"].values()))
    hm, hp = stats_of(ch, held)
    cm, cp = stats_of(held_res[pkey(CURRENT)], held)
    snr_in = np.array([desc["snr"][k] for k in tune + held])
    grid_keys = {pkey(p) for p in r["grid"]}
    top_grid = sorted(((k, scored[k]) for k in grid_keys), key=lambda kv: -kv[1][0])[:15]
    out = [f"## {r['domain'].capitalize()} domain (gathers by {key}, `sort keys="
           f"{DOMAINS[r['domain']]}`)",
           "",
           f"{len(tune) + len(held)} gathers of {min(desc['ntr'])}..{max(desc['ntr'])} traces; "
           f"{len(tune)} tuning, {len(held)} held out ({key} = "
           f"{', '.join(f'{k:g}' for k in held)}). Input SNR per gather: median "
           f"{np.median(snr_in):.1f} dB (min {snr_in.min():.1f}, max {snr_in.max():.1f}); "
           f"noise correlation between adjacent traces {desc['adj']:.3f}. "
           f"{r['runs']} parameter sets evaluated on the tuning gathers.",
           "",
           f"Choice (tuning gathers): {len(r['band'])} sets within {BAND_DB} dB of the best "
           f"median ({r['top']:.2f} dB); {len(r['robust'])} of them within {P10_TIE_DB} dB of "
           f"the best 10th percentile ({r['top10']:.2f} dB); the fastest of those:",
           "",
           f"**`{label(r['chosen'])}`**",
           "",
           f"- held out: median gain {hm:.2f} dB, 10th percentile {hp:.2f} dB (current "
           f"placeholders: {cm:.2f} / {cp:.2f} dB); {int((ch_gain > 0).sum())} of "
           f"{len(ch_gain)} gathers improved",
           f"- leakage corr(NOISE, CLEAN), held-out gathers: median {np.median(ch_leak):.3f}, "
           f"90th percentile {np.percentile(ch_leak, 90):.3f}",
           f"- runtime on the held-out gathers: {ch['seconds']:.1f} s in rankreduce "
           f"({held_res[pkey(CURRENT)]['seconds']:.1f} s with the current placeholders)",
           "",
           table(head, [row(chosen_k, "**chosen**"), row(pkey(CURRENT), "current placeholders"),
                        row(pkey(r["coarse_best"]), "coarse grid best"),
                        row(pkey(r["refined_best"]), "refined best")]),
           "",
           "### Candidates within the band (best 12 by tuning median)",
           "",
           table(head, [row(k, "chosen" if k == chosen_k else "")
                        for k in sorted(r["band"], key=lambda k: -scored[k][0])[:12]]),
           "",
           "### SNR surface around the choice",
           "",
           "Median gain in dB on the tuning gathers, the other parameters as chosen "
           "(**\\*** = the choice, — = not searched: xwin < 2*rank+1, which the module "
           "refuses, or an overlap above half the window).",
           ""]
    for a, b, s in r["surfaces"]:
        out += [f"#### {a} x {b}", "", s, ""]
    out += ["### Coarse grid, best 15 (tuning gathers)",
            "",
            table(["set", "median dB", "p10 dB", "s"],
                  [[f"`{label(search.params[k])}`", fmt(v[0]), fmt(v[1]), fmt(v[2], 1)]
                   for k, v in top_grid]),
            "",
            "### Coordinate refinement",
            "",
            table(["step", "set", "median dB"], [[s, f"`{lab}`", fmt(m)]
                                                for s, lab, m in r["path"]]),
            ""]
    return out


# -- main -------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domains", default="channel,shot",
                    help="comma-separated, from: " + ", ".join(DOMAINS))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="parameter sets evaluated at once (processes)")
    ap.add_argument("--holdout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true",
                    help="a tiny grid and few gathers, to check the tool itself")
    args = ap.parse_args(argv)
    domains = [d.strip() for d in args.domains.split(",")]
    bad = [d for d in domains if d not in DOMAINS]
    if bad:
        ap.error(f"unknown domain(s) {bad}")
    t_start = time.monotonic()

    ds = wiz.open(NOISY)
    rng = np.random.default_rng(args.seed)
    splits = {}
    for domain in DOMAINS:                     # both splits always: the common traces
        key = DOMAINS[domain].split(",")[0]
        values = rng.permutation(np.unique(ds.header(key)).astype(float))
        nheld = int(round(args.holdout * len(values)))
        held, tune = sorted(values[:nheld].tolist()), sorted(values[nheld:].tolist())
        if args.quick:
            held, tune = held[:4], tune[:6]
        splits[domain] = (key, tune, held)
    if args.quick:
        GRID.update(rank=range(2, 4), xwin=(20, 30), twin=(500.0,), damping=(4.0,))
    print(f"{NOISY.name}: {ds.ntr} traces, nt {ds.nt}, dt {ds.dt:g} ms", flush=True)

    descs, results = {}, {}
    pool = ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn"),
                               initializer=_quiet)
    try:
        for domain in domains:
            key, tune, held = splits[domain]
            print(f"[{domain}] {len(tune) + len(held)} gathers by {key}: describing the "
                  f"noise", flush=True)
            descs[domain] = describe(domain, ds.nt, ds.dt)
            results[domain] = tune_domain(domain, tune, held, pool)
    finally:
        pool.shutdown(cancel_futures=True)

    # every domain's choice (and the placeholders) over all traces, in every domain
    print("comparing the domains on the common held-out traces", flush=True)
    shot_held = np.isin(ds.header("shot"), splits["shot"][2])
    chan_held = np.isin(ds.header("channel"), splits["channel"][2])
    candidates = {f"{d} choice": results[d]["chosen"] for d in domains}
    candidates["current placeholders"] = norm(CURRENT)
    full = {}
    for name, p in candidates.items():
        for domain in domains:
            t = time.monotonic()
            full[name, domain] = evaluate_traces(p, domain)
            print(f"  {name} in the {domain} domain: {time.monotonic() - t:.0f} s", flush=True)
    rows0 = full[next(iter(full))]["rows"]
    common = np.isin(rows0[:, 0], splits["shot"][2]) & np.isin(rows0[:, 1],
                                                               splits["channel"][2])
    every = np.ones(len(rows0), bool)
    elapsed = time.monotonic() - t_start

    # -- markdown -----------------------------------------------------------------
    d0 = descs[domains[0]]
    md = ["# rankreduce tuning report",
          "",
          f"Generated {datetime.now():%Y-%m-%d %H:%M} by `tools/tune_rankreduce.py`"
          f"{' (--quick)' if args.quick else ''} in {elapsed / 60:.1f} min "
          f"({args.jobs} processes). The module's defaults are unchanged.",
          "",
          "## Dataset",
          "",
          f"- noisy: `{NOISY}`",
          f"- clean: `{CLEAN}`, merged as vector CLEAN by `in merge=vec(...)` with "
          f"`match={MATCH}` (wiz checks the keys trace by trace); CLEAN is not all zeros",
          f"- {ds.ntr} traces ({len(np.unique(ds.header('shot')))} shots x "
          f"{len(np.unique(ds.header('channel')))} channels), nt {ds.nt}, dt {ds.dt:g} ms "
          f"({(ds.nt - 1) * ds.dt:g} ms), t0 {ds.meta.get('t0')}, stored sorted by "
          f"{ds.meta['sorted_by']}",
          f"- domains tuned: {', '.join(f'{d} (gathers by {splits[d][0]})' for d in domains)}",
          "",
          "### Noise level estimate (TRACE - CLEAN)",
          "",
          f"- input SNR {d0['snr_all']:.1f} dB overall; RMS signal {d0['rms_signal']:.4g}, "
          f"noise {d0['rms_noise']:.4g}",
          f"- kurtosis {d0['kurtosis']:.1f} (Gaussian: 3): about "
          f"{100 * d0['noisy_frac']:.0f}% of the traces carry noise {d0['noisy_ratio']:.0f} "
          f"times stronger (RMS) than the rest, so the noise is not stationary from trace "
          f"to trace",
          "- noise correlation between adjacent traces: "
          + ", ".join(f"{descs[d]['adj']:.3f} ({d} gathers)" for d in domains)
          + " (near 0: incoherent across traces, what f-x rank reduction removes)",
          "",
          table(["band Hz", "share of noise energy", "signal/noise in band dB"],
                [[f"{lo:g}-{hi:g}", f"{100 * s:.1f}%", f"{rr:.1f}"]
                 for lo, hi, s, rr in d0["bands"]]),
          "",
          "## Domain comparison",
          "",
          f"Each set run over all traces in each domain, scored on the {int(common.sum())} "
          f"traces held out in both splits (a held-out shot and a held-out channel: no "
          f"search saw them). Gain = 10 log10(input error energy / output error energy) "
          f"over those traces; per-shot and per-channel medians over the same traces. "
          f"Runtime: seconds in rankreduce for all {ds.ntr} traces.",
          "",
          table(["parameters", "run in", "gain dB", "per shot median / p10",
                 "per channel median / p10", "leakage", "gain dB, all traces", "s (all)"],
                [[f"{name}: `{label(candidates[name])}`", domain,
                  fmt((s := score_rows(full[name, domain]["rows"], common))["gain"]),
                  f"{s['shot_median']:.2f} / {s['shot_p10']:.2f}",
                  f"{s['chan_median']:.2f} / {s['chan_p10']:.2f}", fmt(s["leak"], 3),
                  fmt(score_rows(full[name, domain]["rows"], every)["gain"]),
                  fmt(full[name, domain]["seconds"], 1)]
                 for name in candidates for domain in domains]),
          "",
          "\"all traces\" includes the tuning gathers, so it favours each domain's own choice.",
          "",
          "## Search",
          "",
          f"Per domain: coarse grid rank {list(GRID['rank'])} x xwin {list(GRID['xwin'])} "
          f"x twin {[f'{t:g}' for t in GRID['twin']]} ms x (mssa, drr damping "
          f"{[f'{d:g}' for d in GRID['damping']]}) with tover {CURRENT['tover']:g} ms and "
          f"xover {CURRENT['xover']} (the placeholders; at most half the window, so xover "
          f"{min(GRID['xwin']) // 2} at xwin {min(GRID['xwin'])}), {len(coarse_grid())} "
          f"valid sets; "
          f"then coordinate refinement (rank, xwin, twin, damping, method, tover, xover; "
          f"a step must gain more than {MIN_MOVE_DB} dB) until no step helps. Not searched: "
          f"xwin < 2*rank+1 (the module refuses it) and overlaps above half the window "
          f"(cost: about 8x the windows at 80% overlap on each axis, for little gain).",
          ""]
    for domain in domains:
        md += domain_section(results[domain], descs[domain], splits[domain][0])
    md += [f"Runtimes in the search tables are seconds inside rankreduce with {args.jobs} "
           "processes sharing the machine; the held-out and comparison runtimes were "
           "measured one run at a time.",
           ""]
    REPORT.write_text("\n".join(md))
    print(f"wrote {REPORT} ({elapsed / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
