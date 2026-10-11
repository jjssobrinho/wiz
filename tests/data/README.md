# Test fixtures

## v01.wiz

A tiny dataset in **wiz format 0.1** (single `traces.f32`), written by wiz 0.2.0
(commit `2077909`, tag `v0.2.0-orig`) before the format moved to 0.2. It is used to test
that newer readers still open 0.1 datasets and that `wiz upgrade` migrates them.

**Never regenerate it with newer code** — that would silently turn it into a newer
format and the compatibility tests would test nothing.

Contents: 8 traces x 16 samples, dt 2 ms, t0 4 ms, `sorted_by = ["fldr", "-offset"]`.
Sample `i` of trace `k` is `100*k + i`. Two shots (`fldr` 1, 2) of four traces with
offsets 300, 200, 100, 0 m; `sx = 1000.5 + 25*fldr` (f64), `cdp = 10*fldr + 0..3`
(i64), `wb_twt = 600` ms (f32, `created_by`), `wiz_id = 0..7`; two history entries.

Built with:

```python
import numpy as np
import wiz

path = "tests/data/v01.wiz"
ntr, nt = 8, 16
fldr = np.repeat([1, 2], 4).astype(np.int32)
offset = np.tile([300.0, 200.0, 100.0, 0.0], 2).astype(np.float32)   # descending in each shot
data = (np.arange(ntr)[:, None] * 100 + np.arange(nt)[None, :]).astype(np.float32)
with wiz.DatasetWriter(path, nt=nt, dt=2.0, t0=4.0, sorted_by=["fldr", "-offset"]) as w:
    w.define("offset", "f32", units="m")
    w.define("sx", "f64", units="m")
    w.define("cdp", "i64")
    w.define("wb_twt", "f32", units="ms", created_by="attributes add")
    w.add_history(op="su2wiz", source="/data/tiny.su", endian="little")
    w.add_history(op="wiz attr", command="attributes add name=wb_twt units=ms value=600")
    w.append(data, {"fldr": fldr, "offset": offset,
                    "sx": (1000.5 + 25.0 * fldr).astype(np.float64),
                    "cdp": (fldr * 10 + np.tile(np.arange(4), 2)).astype(np.int64),
                    "wb_twt": np.full(ntr, 600.0, np.float32)})
```
