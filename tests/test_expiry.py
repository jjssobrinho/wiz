import datetime as dt

import pytest

import wiz
from wiz import WizError
from wiz.cli import main
from wiz.expiry import expires, find_expired, set_expiry
from wiz.modules.io import In, Out
from wiz.runtime import Flow

from test_io import make_wiz, run

PAST = "2020-01-01T00:00:00"


def expire_now(path):
    wiz.open(path, "r+").add_history(op="wiz expire", expires=PAST)


def test_out_expire_days_tags_the_dataset(tmp_path, capsys):
    a = make_wiz(tmp_path / "a.wiz")
    before = dt.datetime.now().replace(microsecond=0)
    run(In(file=a.path), Out(file=tmp_path / "b.wiz", expire_days=7))
    b = wiz.open(tmp_path / "b.wiz")
    h = b.meta["history"][-1]
    assert h["op"] == "wiz run" and h["flow"][1].endswith("expire_days=7.0")
    when = expires(b.meta)
    assert before + dt.timedelta(days=7) <= when <= dt.datetime.now() + dt.timedelta(days=7)
    assert main(["info", str(b.path)]) == 0
    assert "expires   " in capsys.readouterr().out
    # without the option nothing expires, and info says nothing about it
    assert expires(a.meta) is None
    run(In(file=a.path), Out(file=tmp_path / "b.wiz"))
    assert expires(wiz.open(tmp_path / "b.wiz").meta) is None
    assert main(["info", str(tmp_path / "b.wiz")]) == 0
    assert "expires" not in capsys.readouterr().out


def test_out_expire_days_validation(tmp_path):
    a = make_wiz(tmp_path / "a.wiz")
    with pytest.raises(WizError, match="only wiz datasets can carry an expiry"):
        Flow([In(file=a.path), Out(file=tmp_path / "b.su", expire_days=3)]).validate()
    with pytest.raises(WizError, match="'expire_days': must be > 0"):
        Flow([In(file=a.path), Out(file=tmp_path / "b.wiz", expire_days=0)]).validate()


def test_last_expiry_wins(tmp_path):
    a = make_wiz(tmp_path / "a.wiz")
    assert set_expiry(a.path, 2) > dt.datetime.now() + dt.timedelta(days=1.9)
    expire_now(a.path)
    assert expires(wiz.open(a.path).meta) == dt.datetime.fromisoformat(PAST)
    assert set_expiry(a.path, None) is None
    assert expires(wiz.open(a.path).meta) is None
    with pytest.raises(WizError, match="positive number of days"):
        set_expiry(a.path, -1)


def test_wiz_expire_command(tmp_path, capsys):
    a = make_wiz(tmp_path / "a.wiz")
    assert main(["expire", str(a.path), "--days", "1.5"]) == 0
    assert "expires" in capsys.readouterr().out
    assert expires(wiz.open(a.path).meta) is not None
    assert main(["expire", str(a.path), "--never"]) == 0
    assert "never expires" in capsys.readouterr().out
    assert expires(wiz.open(a.path).meta) is None
    assert main(["expire", str(a.path)]) == 1
    assert "give either --days N or --never" in capsys.readouterr().err


def test_clean_lists_then_deletes_only_expired(tmp_path, capsys):
    root = tmp_path / "work"
    (root / "line1").mkdir(parents=True)
    old = make_wiz(root / "line1" / "old.wiz")
    keep = make_wiz(root / "line1" / "keep.wiz")           # tagged, not yet expired
    plain = make_wiz(root / "plain.wiz")                   # never tagged
    expire_now(old.path)
    set_expiry(keep.path, 30)
    # an expired dataset outside the tree, reachable through a symbolic link
    outside = make_wiz(tmp_path / "outside.wiz")
    expire_now(outside.path)
    (root / "link.wiz").symlink_to(outside.path)

    assert [p for p, _ in find_expired([root])] == [old.path]

    assert main(["clean", str(root)]) == 0                 # lists, deletes nothing
    out = capsys.readouterr().out
    assert str(old.path) in out and "run with --delete" in out
    assert old.path.exists()

    assert main(["clean", str(root), "--delete"]) == 0
    out = capsys.readouterr().out
    assert f"deleted {old.path}" in out and "1 dataset(s) deleted" in out
    assert not old.path.exists()
    assert keep.path.exists() and plain.path.exists() and outside.path.exists()
    assert sorted(p.name for p in (root / "line1").iterdir()) == ["keep.wiz"]  # no temp

    assert main(["clean", str(root), "--delete"]) == 0
    assert "no expired datasets" in capsys.readouterr().out


def test_clean_accepts_a_dataset_and_rejects_missing_dirs(tmp_path, capsys):
    a = make_wiz(tmp_path / "a.wiz")
    expire_now(a.path)
    assert [p for p, _ in find_expired([a.path])] == [a.path]
    assert main(["clean", str(tmp_path / "nope")]) == 1
    assert "not a directory" in capsys.readouterr().err
