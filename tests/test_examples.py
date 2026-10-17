"""The example jobs on real data.

examples/marmousi_qc.job and examples/rankreduce_qc.job run when WIZ_TEST_SU
points to an SU file;
examples/demultiple.job also needs SRME_TEST_PRED (the SRME prediction of those
shots), the srme plugin, Madagascar and SU, and is opened in SeisVis when its
Python is found (SEISVIS_PYTHON).
"""
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import wiz
from wiz.cli import main
from wiz.su import SU_KEYS, detect_su, open_su, wiz2su

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "marmousi_qc.job"
REAL_SU = os.environ.get("WIZ_TEST_SU")

# "<step> <name>  <behavior>  <vectors>  gathers_in  gathers_out  traces_in  traces_out  seconds"
ROW = re.compile(r"^(\d+) (\S+)\s+(\S+)\s+\S+\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+[\d.]+$")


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


# ----------------------------------------------------------------------------
# examples/rankreduce_qc.job: rankreduce with noise=, qcamp on TRACE and NOISE
# ----------------------------------------------------------------------------
RANKREDUCE_QC = EXAMPLE.parent / "rankreduce_qc.job"


@pytest.mark.skipif(not REAL_SU, reason="set WIZ_TEST_SU to an SU file")
def test_rankreduce_qc_example(tmp_path, monkeypatch):
    monkeypatch.setenv("TMP", str(tmp_path))
    job = tmp_path / RANKREDUCE_QC.name     # a copy, so the log lands in tmp_path
    shutil.copy(RANKREDUCE_QC, job)
    assert main(["run", "--dry-run", str(job)]) == 0
    assert main(["run", str(job)]) == 0

    tr, _, _ = open_su(REAL_SU)
    nshots = len(np.unique(np.asarray(tr["hdr"]["fldr"])))
    rows = summary_rows((tmp_path / "rankreduce_qc.log").read_text())
    assert [r[1] for r in rows] == ["in+sort", "rankreduce", "qcamp", "qcamp", "out"]
    for row in rows[1:]:
        assert row[2:] == (nshots, nshots, len(tr), len(tr)), row          # 1:1
    out = wiz.open(tmp_path / "rankreduce_qc.wiz")
    assert out.ntr == len(tr) and out.sorted_by == ["fldr", "offset"]
    assert set(out.vectors()) == {"TRACE", "NOISE"}
    noise = np.asarray(out.vector("NOISE"))
    assert np.all(np.isfinite(noise)) and np.any(noise != 0)
    rms_trace, rms_noise = (np.asarray(out.header(n)) for n in ("rms_trace", "rms_noise"))
    assert np.all(np.isfinite(rms_trace)) and np.all(np.isfinite(rms_noise))
    assert (rms_noise.astype(np.float64) ** 2).sum() < (rms_trace.astype(np.float64) ** 2).sum()
    for name in ("rms_trace", "rms_noise"):
        summary = list(csv.reader((tmp_path / f"{name}.csv").open()))
        assert len(summary) == 1 + nshots


# ----------------------------------------------------------------------------
# examples/demultiple.job: srme + Madagascar + SU on real data
# ----------------------------------------------------------------------------
DEMULT = EXAMPLE.parent / "demultiple.job"
SRME_PRED = os.environ.get("SRME_TEST_PRED")
SEISVIS_PYTHON = Path(os.environ.get(
    "SEISVIS_PYTHON", Path.home() / "projects" / "seismic_view" / ".venv" / "bin" / "python"))
DEMULT_STEPS = ["in+sort", "sfbandpass", "sfbandpass", "adapt_l2_local", "sugain", "sort",
                "sunmo", "sustack", "out"]
DEMULT_VECTORS = ["TRACE", "MATCHED", "PRIM", "PRIM_G"]


@pytest.fixture(scope="module")
def demult(tmp_path_factory):
    """examples/demultiple.job run once on WIZ_TEST_SU + SRME_TEST_PRED (about 40 s)."""
    if not (REAL_SU and SRME_PRED):
        pytest.skip("set WIZ_TEST_SU and SRME_TEST_PRED")
    from wiz.runtime import get_module, load_modules
    load_modules(reload=True)
    try:
        for name in ("adapt_l2_local", "sfbandpass", "sugain", "sunmo", "sustack"):
            get_module(name)
    except wiz.WizError as e:
        pytest.skip(f"needs srme, Madagascar and SU: {e}")
    tmp = tmp_path_factory.mktemp("demult")
    job = tmp / "demultiple.job"            # a copy, so the log lands in tmp
    shutil.copy(DEMULT, job)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TMP", str(tmp))
        assert main(["run", str(job)]) == 0
    tr, _, _ = open_su(REAL_SU)
    cdp = np.asarray(tr["hdr"]["cdp"])
    return {"tmp": tmp, "job": job, "ntr": len(tr),
            "nshots": len(np.unique(np.asarray(tr["hdr"]["fldr"]))),
            "ncdp": len(np.unique(cdp)), "log": (tmp / "demultiple.log").read_text()}


def test_demultiple_trace_counts(demult):
    rows = summary_rows(demult["log"])
    assert [r[1] for r in rows] == DEMULT_STEPS
    by_step = dict(zip(DEMULT_STEPS[:5] + ["sort2", "sunmo", "sustack", "out"], rows))
    ntr, nshots, ncdp = demult["ntr"], demult["nshots"], demult["ncdp"]
    assert by_step["in+sort"][2:] == (0, nshots, 0, ntr)                # source
    for prev, row in zip(rows, rows[1:]):
        assert row[2] == prev[3] and row[4] == prev[5], (prev, row)     # in == upstream out
    for name in ("sfbandpass", "adapt_l2_local", "sugain", "sunmo", "out"):
        row = by_step[name]
        assert row[3] == row[2] and row[5] == row[4], row               # 1:1
    # the second sort is a barrier: same traces, regrouped into one gather per CDP
    assert by_step["sort2"][2:] == (nshots, ncdp, ntr, ntr)
    # sustack reduces every CDP gather to one trace
    assert by_step["sustack"][2:] == (ncdp, ncdp, ntr, ncdp)
    assert by_step["out"][4:] == (ncdp, ncdp)
    # seconds on the command line, ms in the job; one sustack process per vector
    assert "sunmo tnmo=0,0.6,0.8,1,1.4,1.8,2.2,2.6,3 vnmo=1500," in demult["log"]
    assert re.search(r"^\d+ sustack\s+4 external processes", demult["log"], re.M)
    assert re.search(r"^\d+ sfbandpass\s+%d external processes" % nshots, demult["log"], re.M)


def test_demultiple_stack(demult):
    out = wiz.open(demult["tmp"] / "demult_stack.wiz")
    ncdp = demult["ncdp"]
    assert out.ntr == ncdp and out.sorted_by == ["cdp"]
    # reducing rules: every vector was stacked along (MODEL was dropped before)
    assert list(out.vectors()) == DEMULT_VECTORS
    cdp = np.asarray(out.header("cdp"))
    assert np.all(np.diff(cdp) > 0)                                     # one trace per CDP
    nhs = np.asarray(out.header("nhs"))
    assert nhs.sum() == demult["ntr"] and nhs.min() >= 1                # fold adds up
    np.testing.assert_array_equal(out.header("offset"), 0)              # sustack key=cdp
    assert len(np.unique(out.header("wiz_id"))) == ncdp                 # first trace's id
    assert not set(out.attributes()) - SU_KEYS                          # SU fields only
    for v in DEMULT_VECTORS:
        a = np.asarray(out.vector(v))
        assert np.all(np.isfinite(a)) and np.any(a != 0), v
    assert out.meta["history"][-1]["job"] == str(demult["job"].resolve())


def test_demultiple_stack_opens_in_seisvis(demult):
    if not SEISVIS_PYTHON.exists():
        pytest.skip(f"no SeisVis Python at {SEISVIS_PYTHON} (set SEISVIS_PYTHON)")
    script = (
        "import json, sys\n"
        "import numpy as np\n"
        "from pathlib import Path\n"
        "from seisvis.io.loader import load_dataset\n"
        "ds = load_dataset(Path(sys.argv[1]))\n"
        "names = ds.vector_backend.names()\n"
        "block = ds.vector_backend.open('PRIM_G').read(np.arange(ds.n_traces), 0, ds.n_samples)\n"
        "print(json.dumps({'ntr': ds.n_traces, 'nt': ds.n_samples, 'dt': ds.sample_interval_ms,\n"
        "                  'vectors': list(names), 'rms': float(np.sqrt(np.mean(block ** 2)))}))\n")
    r = subprocess.run([str(SEISVIS_PYTHON), "-c", script,
                        str(demult["tmp"] / "demult_stack.wiz")],
                       capture_output=True, text=True, timeout=300, cwd=demult["tmp"],
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    out = wiz.open(demult["tmp"] / "demult_stack.wiz")
    assert (got["ntr"], got["nt"], got["dt"]) == (out.ntr, out.nt, out.dt)
    assert got["vectors"] == DEMULT_VECTORS
    expected = float(np.sqrt(np.mean(np.asarray(out.vector("PRIM_G"), np.float64) ** 2)))
    assert got["rms"] == pytest.approx(expected, rel=1e-5)
