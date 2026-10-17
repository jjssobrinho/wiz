"""Dataset expiry: datasets tagged to be deleted after a number of days.

A dataset's expiry is the `expires` key of the last history entry that has
one (an ISO 8601 local time, or null for "never"); `out expire_days=N` sets it
in the `wiz run` entry and `wiz expire` appends a `wiz expire` entry. Nothing
is deleted by itself: `wiz clean` finds expired datasets and, with
`delete=True`, removes them.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
from pathlib import Path
from typing import Iterable, Iterator

from .dataset import META_FILE, Dataset, WizError, _tmp_sibling


def expiry_time(days: float, now: _dt.datetime | None = None) -> str:
    """The `expires` value for a dataset written now that should live `days` days."""
    if not days > 0:
        raise WizError(f"expiry must be a positive number of days, got {days:g}")
    now = now or _dt.datetime.now()
    return (now + _dt.timedelta(days=days)).isoformat(timespec="seconds")


def expires(meta: dict) -> _dt.datetime | None:
    """When a dataset expires (from its meta.json), or None if it never does."""
    for entry in reversed(meta.get("history") or []):
        if "expires" in entry:
            value = entry["expires"]
            return None if value is None else _dt.datetime.fromisoformat(value)
    return None


def set_expiry(path, days: float | None) -> _dt.datetime | None:
    """Make the dataset at `path` expire `days` days from now (None: never)."""
    ds = Dataset.open(path, "r+")
    value = None if days is None else expiry_time(days)
    ds.add_history(op="wiz expire", expires=value)
    return expires(ds.meta)


def _read_meta(path: Path) -> dict | None:
    try:
        meta = json.loads((path / META_FILE).read_text())
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) and "wiz_version" in meta else None


def _datasets(roots: Iterable) -> Iterator[tuple[Path, dict]]:
    """Every dataset at or below the roots, without following symbolic links and
    without looking inside datasets."""
    for root in map(Path, roots):
        if root.is_symlink() or not root.is_dir():
            raise WizError(f"{root}: not a directory")
        meta = _read_meta(root)
        if meta is not None:
            yield root, meta
            continue
        for top, dirs, _ in os.walk(root):
            keep = []
            for d in sorted(dirs):
                p = Path(top) / d
                if d.startswith(".") or p.is_symlink():   # temp dirs, links
                    continue
                meta = _read_meta(p)
                if meta is not None:
                    yield p, meta
                else:
                    keep.append(d)
            dirs[:] = keep


def find_expired(roots: Iterable, now: _dt.datetime | None = None) \
        -> list[tuple[Path, _dt.datetime]]:
    """(path, expiry) of every expired dataset at or below the roots."""
    now = now or _dt.datetime.now()
    found = []
    for path, meta in _datasets(roots):
        when = expires(meta)
        if when is not None and when <= now:
            found.append((path, when))
    return found


def disk_usage(path: Path) -> int:
    """Bytes used by the files of a dataset directory."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def delete_dataset(path: Path) -> None:
    """Remove a dataset: renamed to a hidden temp name first, so it is never seen
    half deleted, then removed."""
    tmp = _tmp_sibling(path)
    os.replace(path, tmp)
    shutil.rmtree(tmp)
