"""examples/marmousi_qc.job on real data: runs only when WIZ_TEST_SU points to an SU file."""
import csv
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import wiz
from wiz.cli import main
from wiz.su import SU_KEYS, detect_su, open_su, wiz2su

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "marmousi_qc.job"
REAL_SU = os.environ.get("WIZ_TEST_SU")

# "<step> <name>  <behavior>  gathers_in  gathers_out  traces_in  traces_out  seconds"
ROW = re.compile(r"^(\d+) (\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+[\d.]+$")


def summary_rows(log: str) -> list[tuple]:
    """(step, name, gathers_in, gathers_out, traces_in, traces_out) per summary row."""
    return [(int(m[1]), m[2], *map(int, m.groups()[3:]))
            for m in map(ROW.match, log.splitlines()) if m]


@pytest.mark.skipif(not REAL_SU, reason="set WIZ_TEST_SU to an SU file")
def test_marmousi_qc_example(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TMP", str(tmp_path))
    job = tmp_path / "marmousi_qc.job"       # run a copy so the log lands in tmp_path
    shutil.copy(EXAMPLE, job)

    # expected selection, straight from the SU headers
    tr, _, _ = open_su(REAL_SU)
    tracf = np.asarray(tr["hdr"]["tracf"])
    expected = int(np.count_nonzero((tracf >= 1) & (tracf <= 9999) & ((tracf - 1) % 10 == 0)))
    assert expected > 0, "the SU file has no traces with tracf = 1, 11, 21, ..."
    nshots = len(np.unique(np.asarray(tr["hdr"]["fldr"])[(tracf - 1) % 10 == 0]))

    assert main(["run", str(job)]) == 0
    listing = capsys.readouterr().out.splitlines()
    assert listing[0].split()[:4] == ["fldr", "ntr", "min(offset)", "max(offset)"]
    assert len(listing) == 1 + nshots

    # log summary: one row per step; trace counts consistent along the flow
    rows = summary_rows((tmp_path / "marmousi_qc.log").read_text())
    assert [r[1] for r in rows] == ["in+sort", "attributes", "qcamp", "list", "out"]
    assert rows[0][4] == 0 and rows[0][5] == expected            # source: traces out
    for prev, row in zip(rows, rows[1:]):
        assert row[4] == prev[5], (prev, row)                    # in == upstream out
        assert row[5] == row[4], row                             # 1:1 modules
        assert row[2] == prev[3]                                 # gathers too
    assert rows[0][3] == nshots

    out = wiz.open(tmp_path / "marm_qc.wiz")
    assert out.ntr == expected
    assert out.sorted_by == ["fldr", "offset"]
    for name in ("wb_twt", "rms_wb"):
        assert out.has(name)
    assert out.attributes()["wb_twt"]["units"] == "ms"
    rms = np.asarray(out.header("rms_wb"))
    assert not np.any(np.isnan(rms)), f"{np.count_nonzero(np.isnan(rms))} NaN RMS values"
    assert np.all(rms >= 0)
    fldr, off = np.asarray(out.header("fldr")), np.asarray(out.header("offset"))
    assert np.all(np.lexsort((off, fldr)) == np.arange(out.ntr))          # really sorted
    h = out.meta["history"][-1]
    assert h["op"] == "wiz run" and h["job"] == str(job.resolve())
    assert h["log"] == str((tmp_path / "marmousi_qc.log").resolve())
    assert h["flow"][0].startswith(f"in file={REAL_SU} select=")

    summary = list(csv.reader((tmp_path / "rms.csv").open()))
    assert summary[0] == ["fldr", "ntr", "mean_rms", "median_rms", "nan_count"]
    assert len(summary) == 1 + nshots
    assert sum(int(r[1]) for r in summary[1:]) == expected
    assert all(r[4] == "0" for r in summary[1:])

    # wiz2su of the output (custom attributes dropped) is a valid SU file
    back = tmp_path / "marm_qc.su"
    with pytest.warns(UserWarning, match="dropped: \\['rms_wb', 'wb_twt'\\]"):
        wiz2su(out.path, back)
    endian, ns = detect_su(back)
    assert ns == out.nt
    su, _, _ = open_su(back)
    assert len(su) == out.ntr
    assert np.all(su["hdr"]["ns"] == out.nt)
    assert np.all(su["hdr"]["dt"] == round(out.dt * 1000))
    np.testing.assert_array_equal(su["data"], out.traces)
    for name in ("fldr", "tracf", "offset"):
        np.testing.assert_array_equal(su["hdr"][name], out.header(name))
    assert not set(out.attributes()) - SU_KEYS - {"wb_twt", "rms_wb"}
