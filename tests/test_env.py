"""wiz.env: KEY=VALUE variables next to a job; the process environment wins."""
import pytest

from wiz.cli import main
from wiz.job import job_env, load_job, read_env_file

from test_io import make_wiz       # 6 shots x 20 traces, sorted fldr,offset


def test_read_env_file_is_literal(tmp_path):
    f = tmp_path / "wiz.env"
    f.write_text("# data locations\n"
                 "\n"
                 "DATA = /data/marm  \n"
                 "  OPTS=a=b c\n"
                 "HOME_REF=$HOME/x\n"
                 "QUOTED=\"q\"\n"
                 "EMPTY=\n"
                 "    # indented comment\n")
    assert read_env_file(f) == {"DATA": "/data/marm", "OPTS": "a=b c", "HOME_REF": "$HOME/x",
                                "QUOTED": '"q"', "EMPTY": ""}


def test_process_environment_wins(tmp_path, monkeypatch):
    (tmp_path / "wiz.env").write_text("A=from_file\nB=from_file\n")
    job = tmp_path / "x.job"
    job.write_text("in file=$A/a.wiz\nout file=$B/b.wiz\n")
    monkeypatch.delenv("A", raising=False)
    monkeypatch.setenv("B", "from_env")
    flow = load_job(job)
    assert flow.modules[0].values["file"] == tmp_path / "from_file" / "a.wiz"
    assert flow.modules[1].values["file"] == tmp_path / "from_env" / "b.wiz"
    env = job_env(job, {"A": "given"})
    assert env["A"] == "given" and env["B"] == "from_file"


def test_no_env_file(tmp_path):
    job = tmp_path / "x.job"
    job.write_text("in file=a.wiz\n")
    assert job_env(job, {"X": "1"}) == {"X": "1"}
    assert load_job(job, environ={}).modules[0].values["file"] == tmp_path / "a.wiz"


def test_env_file_is_found_next_to_the_job_not_the_cwd(tmp_path, monkeypatch):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "wiz.env").write_text("D=near\n")
    (tmp_path / "wiz.env").write_text("D=cwd\n")
    job = tmp_path / "jobs" / "x.job"
    job.write_text("in file=/$D/a.wiz\n")
    monkeypatch.chdir(tmp_path)
    assert load_job("jobs/x.job", environ={}).modules[0].values["file"].parts[1] == "near"


def test_cli_run_uses_env_file(tmp_path, capsys, monkeypatch):
    make_wiz(tmp_path / "data" / "a.wiz")
    (tmp_path / "wiz.env").write_text("DATA=data\n")
    (tmp_path / "x.job").write_text("in file=$DATA/a.wiz\nsort keys=offset\n")
    monkeypatch.delenv("DATA", raising=False)
    assert main(["run", "--dry-run", str(tmp_path / "x.job")]) == 0
    assert "2 steps, valid" in capsys.readouterr().out


def test_cli_reports_bad_env_file_lines(tmp_path, capsys):
    (tmp_path / "wiz.env").write_text("A=1\nnot a pair\n")
    (tmp_path / "x.job").write_text("in file=a.wiz\n")
    assert main(["run", "--dry-run", str(tmp_path / "x.job")]) == 1
    err = capsys.readouterr().err
    assert f"{tmp_path / 'wiz.env'}:2:1: expected KEY=VALUE, got 'not a pair'" in err
    assert "    not a pair\n    ^" in err


@pytest.mark.parametrize("missing", [True, False])
def test_undefined_variable_still_an_error(tmp_path, missing, monkeypatch):
    from wiz.runtime import JobError
    if not missing:
        (tmp_path / "wiz.env").write_text("OTHER=1\n")
    job = tmp_path / "x.job"
    job.write_text("in file=$NOPE/a.wiz\n")
    monkeypatch.delenv("NOPE", raising=False)
    with pytest.raises(JobError, match="environment variable 'NOPE' is not defined"):
        load_job(job)
