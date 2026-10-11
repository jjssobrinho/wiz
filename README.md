# wiz

Seismic processing framework built around the **wiz** trace format: SU/SEG-Y-like
traces with a columnar header store, so attributes can be added or removed
without rewriting the data. Format details: [docs/SPEC.md](docs/SPEC.md).

Status: **Phase 1** — format library and SU conversion.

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
