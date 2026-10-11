# wiz

Seismic processing framework built around the **wiz** trace format: SU/SEG-Y-like
traces with a columnar header store, so attributes can be added or removed
without rewriting the data. Format details: [docs/SPEC.md](docs/SPEC.md).

Status: format library, SU conversion, flow runtime and job files and the `in`, `out`, `sort`, `attributes`, `list` and `qcamp` modules.

## Install

```bash
pip install -e ".[test]"
pytest                                   # synthetic tests
WIZ_TEST_SU=/path/to/shots.su pytest     # plus byte-identical round trip on real data
```

## Command line

```bash
wiz su2wiz marm.su marm.wiz
wiz info marm.wiz
wiz wiz2su marm.wiz marm_back.su      # --big-endian for XDR output
```

## Job files

A job (`*.job`) lists one module per line; `wiz run` validates the whole flow
before reading any data, then streams gathers through it.

```
# demo.job
in         file=marm.wiz select=range(tracf, 1, 120, 10)
sort       keys=fldr,offset
attributes add name=wb_twt units=ms expr="1000*sqrt((2*450)**2 + offset**2)/1500"
qcamp      from=wb_twt to=wb_twt+400 out=rms_wb
out        file=marm_qc.wiz
```

* `module [action] key=value ...`; the action word only for modules that declare actions.
* Values are bare (no spaces, except inside balanced parentheses) or `"quoted"`
  (`\"` and `\\` escape). `#` starts a comment; a trailing `\` continues the line.
* Relative file paths are resolved against the job file's directory.
* `expr` values are safe arithmetic over attributes: numbers, names, `+ - * / ** %`,
  comparisons, and `sqrt abs exp log sin cos tan arctan2 minimum maximum where
  floor ceil round`. Nothing else is evaluated.

```bash
wiz run demo.job --dry-run   # validate; print each step and the stream after it
wiz run demo.job             # run; progress on stderr, log in demo.log
wiz modules                  # list modules;  wiz modules NAME  prints its descriptor (JSON)
```

Modules so far:

* `in file=X [select=...] [chunk=1000]` reads a wiz dataset or an SU file (directly,
  no temporary dataset). `select` takes `list(key, v1, v2, ...)` and
  `range(key, min, max[, step])`; several selectors are ANDed (separate with `;` or
  repeat `select=`). A dataset with `sorted_by` yields gathers on its first key;
  otherwise fixed-size chunks.
* `out file=X [format=wiz|su] [drop=a,b] [overwrite=true]` writes the stream and
  passes it on. Keeps `wiz_id` and `sorted_by`, and records the job in the history.

* `sort keys=cdp,-offset [scope=all|gather] [tmpdir=DIR]` (stable; `-` = descending;
  the first key defines gathers). `scope=gather` reorders inside each gather, streaming.
  A full sort right after `in` is fused into it by the flow planner (traces are read
  in sorted order, nothing buffered); anywhere else it spills to a temporary dataset.

* `attributes add name=N [type=f32] [units=U] (expr=E | value=X | file=F key=K) [overwrite=true]`,
  `attributes delete names=a,b`, `attributes rename from=a to=b`. `file=` is a two-column
  text file (key value, `#` comments), interpolated linearly at each trace's `key`,
  constant beyond the ends.

* `list keys=a,b [every=N] [gathers=true] [file=F]` prints aligned columns per trace,
  or per gather (key, trace count, min/max of each key).
* `qcamp from=E to=E out=NAME [summary=F.csv]` stores the RMS amplitude between two
  times (ms; numbers, attributes or expressions, evaluated per trace) as an f32
  attribute. Empty or inverted windows give NaN and a warning; `summary` writes one
  CSV row per gather (key, ntr, mean/median RMS, NaN count).

The same attribute actions work in place on a dataset (headers only; traces are not rewritten):

```bash
wiz attr add marm.wiz name=wb_twt units=ms expr="1000*sqrt((2*450)**2 + offset**2)/1500"
wiz attr add marm.wiz name=wb_pick units=ms file=wb.txt key=offset
wiz attr rename marm.wiz from=wb_pick to=wb_file
wiz attr delete marm.wiz names=wb_file
wiz list marm.wiz keys=fldr,offset,wb_twt select="list(fldr, 1, 2)"   # headers only, fast
```

Errors point at the file position, e.g.
`demo.job:5:12: qcamp: unknown parameter 'form' (did you mean 'from'?)`.

## Python

```python
import numpy as np
import wiz

ds = wiz.open("marm.wiz", "r+")
off = ds.header("offset")                      # memmapped column
wb = np.sqrt(1300.0**2 + off**2) / 1500 * 1000  # e.g. water-bottom twt, ms
ds.add_attribute("wb_twt", wb, type="f32", units="ms")

order = np.lexsort((ds.header("offset"), ds.header("fldr")))  # sort by fldr, offset
data, hdr = ds.read(order[:240], names=["fldr", "offset", "wb_twt"])

with wiz.DatasetWriter("new.wiz", nt=ds.nt, dt=ds.dt, sorted_by=["fldr", "offset"]) as w:
    w.append(data, hdr)
```
