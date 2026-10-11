from pathlib import Path

import numpy as np
import pytest

import wiz
from wiz import WizError
from wiz.cli import main
from wiz.formatting import format_number
from wiz.modules.io import In
from wiz.modules.listing import List
from wiz.runtime import Flow

from test_io import Capture, make_wiz     # 6 shots x 20 traces, offset 25..500, sorted fldr,offset
from test_wiz import make_su


def table(text: str) -> list[list[str]]:
    return [line.split() for line in text.strip("\n").splitlines()]


def run(*modules):
    flow = Flow(list(modules))
    flow.run(progress_interval=1e9)
    return flow


def test_format_number():
    assert format_number(np.int32(42)) == "42"
    assert format_number(np.float32(600.0)) == "600"
    assert format_number(np.float32(617.75)) == "617.75"
    assert format_number(np.float32(0.1)) == "0.1"           # float32 shortest form
    assert format_number(np.float64(523456.78)) == "523456.78"
    assert format_number(np.float64(-0.5)) == "-0.5"
    assert format_number(1.5e20) == "1.5e+20"
    assert format_number(2.5e-7) == "2.5e-07"
    assert format_number(float("nan")) == "nan" and format_number(0.0) == "0"
    assert format_number(-np.inf) == "-inf"


def test_format_number_significant_digits():
    assert format_number(np.float32(0.00234388), 5) == "0.0023439"
    assert format_number(np.float64(1.067312), 5) == "1.0673"
    assert format_number(np.float64(523456.78), 5) == "5.2346e+05"
    assert format_number(np.float64(523456.78), 8) == "523456.78"
    assert format_number(np.float32(600.0), 5) == "600"
    assert format_number(np.int64(123456789), 5) == "123456789"      # integers stay whole
    assert format_number(np.float64(-1.23456e-100), 5) == "-1.2346e-100"
    assert format_number(0.0, 5) == "0" and format_number(np.nan, 5) == "nan"


def test_list_per_trace(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    cap = Capture()
    run(In(file=ds.path, select="list(fldr, 2)"), List(keys="fldr,offset,wb_twt"), cap)
    out = capsys.readouterr().out
    lines = out.strip("\n").splitlines()
    assert lines[0].split() == ["fldr", "offset", "wb_twt"]
    assert len(lines) == 21
    assert len({len(line) for line in lines}) == 1             # aligned, right-justified
    rows = table(out)[1:]
    assert rows[0][:2] == ["2", "25"] and rows[-1][:2] == ["2", "500"]
    wb = ds.header("wb_twt")[20:40]
    assert [r[2] for r in rows] == [format_number(v, 5) for v in wb]
    # gathers pass through unchanged
    assert [g.key for g in cap.gathers] == [(2,)]
    np.testing.assert_array_equal(cap.gathers[0].vectors["TRACE"], ds.traces[20:40])


def test_list_every_counts_across_gathers(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    run(In(file=ds.path), List(keys="wiz_id", every=7))
    rows = table(capsys.readouterr().out)[1:]
    ids = ds.header("wiz_id")
    assert [int(r[0]) for r in rows] == list(ids[::7])


def test_list_gathers(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    run(In(file=ds.path), List(keys="offset,wb_twt", gathers=True))
    out = capsys.readouterr().out
    rows = table(out)
    assert rows[0] == ["fldr", "ntr", "min(offset)", "max(offset)", "min(wb_twt)", "max(wb_twt)"]
    assert len(rows) == 7
    wb = ds.header("wb_twt")
    for shot, r in enumerate(rows[1:]):
        sl = slice(20 * shot, 20 * shot + 20)
        assert r[:4] == [str(shot + 1), "20", "25", "500"]
        assert r[4:] == [format_number(wb[sl].min(), 5), format_number(wb[sl].max(), 5)]
    assert len({len(line) for line in out.strip("\n").splitlines()}) == 1


def test_list_gathers_every(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    run(In(file=ds.path), List(keys="offset", gathers=True, every=2))
    assert [r[0] for r in table(capsys.readouterr().out)[1:]] == ["1", "3", "5"]


def test_list_gathers_needs_gathers(tmp_path):
    ds = make_wiz(tmp_path / "a.wiz", sorted_by=None)
    with pytest.raises(WizError, match="requires gathers"):
        Flow([In(file=ds.path), List(keys="offset", gathers=True)]).validate()


def test_list_to_file(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    run(In(file=ds.path), List(keys="fldr,tracf", file=tmp_path / "l.txt"))
    assert capsys.readouterr().out == ""
    rows = table((tmp_path / "l.txt").read_text())
    assert rows[0] == ["fldr", "tracf"] and len(rows) == 121


def test_list_empty_stream_prints_header(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    run(In(file=ds.path, select="list(fldr, 99)"), List(keys="fldr"))
    assert table(capsys.readouterr().out) == [["fldr"]]


@pytest.mark.parametrize("params, msg", [
    ({"keys": "fldr,cdp"}, "parameter 'keys': unknown attribute\\(s\\) cdp"),
    ({"keys": "-fldr"}, "a '-' prefix has no meaning"),
    ({"keys": "fldr", "every": 0}, "must be at least 1"),
    ({"keys": "fldr", "file": "/nonexistent/dir/x.txt"}, "does not exist"),
])
def test_list_validation_errors(tmp_path, params, msg):
    ds = make_wiz(tmp_path / "a.wiz")
    with pytest.raises(WizError, match=msg):
        Flow([In(file=ds.path), List(**params)]).validate()


# ----------------------------------------------------------------------------
# wiz list
# ----------------------------------------------------------------------------
def test_cli_list_reads_no_traces(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    expected_wb = np.array(ds.header("wb_twt"))
    (ds.path / "vectors" / "TRACE.f32").write_bytes(b"")     # any trace read would now fail
    assert main(["list", str(ds.path), "keys=fldr,offset,wb_twt",
                 "select=list(fldr, 3)", "select=range(offset, 100, 200)"]) == 0
    rows = table(capsys.readouterr().out)
    assert rows[0] == ["fldr", "offset", "wb_twt"]
    assert [r[1] for r in rows[1:]] == ["100", "125", "150", "175", "200"]
    assert rows[1][2] == format_number(expected_wb[40 + 3], 5)


def test_cli_list_gathers_and_every(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    assert main(["list", str(ds.path), "keys=offset", "gathers=true",
                 "select=range(fldr, 2, 4)"]) == 0
    rows = table(capsys.readouterr().out)
    assert [r[:2] for r in rows[1:]] == [["2", "20"], ["3", "20"], ["4", "20"]]
    assert main(["list", str(ds.path), "keys=wiz_id", "every=40"]) == 0
    assert [r[0] for r in table(capsys.readouterr().out)[1:]] == ["1000", "1280", "1560"]


def test_cli_list_su_file(tmp_path, capsys):
    tr = make_su(tmp_path / "a.su")
    assert main(["list", str(tmp_path / "a.su"), "keys=fldr,tracf,sx",
                 "select=list(tracf, 7)", "file=" + str(tmp_path / "l.txt")]) == 0
    rows = table((tmp_path / "l.txt").read_text())
    assert len(rows) == 11
    assert rows[1] == ["1", "7", format_number(tr["hdr"]["sx"][6] / 100, 5)]


def test_cli_list_errors(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz", sorted_by=None)
    for args, msg in [(["keys=cdp"], "unknown attribute(s) cdp"),
                      (["keys=fldr", "gathers=true"], "requires gathers"),
                      (["keys=fldr", "select=range(cdp, 1, 2)"], "parameter 'select'"),
                      (["keys=fldr", "kyes=x"], "unknown parameter 'kyes'"),
                      (["fldr"], "expected key=value")]:
        assert main(["list", str(ds.path), *args]) == 1
        assert msg in capsys.readouterr().err
    assert main(["list", str(tmp_path / "nope.wiz"), "keys=fldr"]) == 1
    assert "does not exist" in capsys.readouterr().err


# ----------------------------------------------------------------------------
# a QC job: attributes -> qcamp -> list
# ----------------------------------------------------------------------------
def test_qc_job(tmp_path, capsys):
    make_wiz(tmp_path / "a.wiz", nt=400)
    job = tmp_path / "qc.job"
    job.write_text(
        "in         file=a.wiz select=range(tracf, 1, 20, 5)\n"
        'attributes add name=wb2 units=ms expr="100*sqrt(9 + (offset/100)**2)"\n'
        "qcamp      from=wb2 to=wb2+400 out=rms_wb summary=qc.csv\n"
        "list       keys=fldr,offset,wb2,rms_wb every=2\n")
    assert main(["run", str(job)]) == 0
    rows = table(capsys.readouterr().out)
    assert rows[0] == ["fldr", "offset", "wb2", "rms_wb"]
    assert len(rows) == 1 + 12                          # 6 shots x 4 traces, every 2nd
    assert all(float(r[3]) > 0 for r in rows[1:])
    assert (tmp_path / "qc.csv").read_text().splitlines()[0] == \
        "fldr,ntr,mean_rms,median_rms,nan_count"


def test_list_gathers_skip_range_of_the_gather_key(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    run(In(file=ds.path), List(keys="fldr,offset", gathers=True))
    rows = table(capsys.readouterr().out)
    assert rows[0] == ["fldr", "ntr", "min(offset)", "max(offset)"]
    assert rows[1] == ["1", "20", "25", "500"]


def test_list_digits_and_alignment(tmp_path, capsys):
    ds = make_wiz(tmp_path / "a.wiz")
    wb = ds.header("wb_twt")
    run(In(file=ds.path), List(keys="fldr,wb_twt", digits=3))
    out = capsys.readouterr().out
    lines = out.strip("\n").splitlines()
    assert len({len(line) for line in lines}) == 1
    assert [r[1] for r in table(out)[1:]] == [f"{float(v):.3g}" for v in wb]
    with pytest.raises(WizError, match="parameter 'digits': must be between 1 and 17"):
        run(In(file=ds.path), List(keys="fldr", digits=0))


def test_cli_list_into_closed_pipe_exits_quietly(tmp_path):
    import os
    import subprocess
    import sys

    make_wiz(tmp_path / "a.wiz", ntr=4000, nt=4)       # ~1 MB of listing, more than a pipe holds
    src = str(Path(__file__).resolve().parent.parent / "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    cmd = (f"{sys.executable} -m wiz.cli list {tmp_path / 'a.wiz'} keys=fldr,offset,wb_twt"
           f" | head -3")
    r = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], capture_output=True,
                       text=True, env=env, timeout=120)
    assert len(r.stdout.splitlines()) == 3
    assert "Traceback" not in r.stderr and "BrokenPipe" not in r.stderr, r.stderr
    assert r.returncode == 141
