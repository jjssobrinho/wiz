"""External-program adapters: SU and Madagascar programs as flow modules.

Each program is described by a YAML file (docs/adapter.schema.json, docs/ADAPTERS.md).
Descriptors are read from the built-in descriptors/ directory and from every
directory in $WIZ_ADAPTER_PATH. A program's module is registered only if its
executable is found on PATH, or in $CWPROOT/bin (SU) or $RSFROOT/bin
(Madagascar); the others are listed by `wiz modules --all` with the reason.
"""
from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..dataset import WizError
from ..runtime import module as _registry
from ..runtime.module import register_module
from .descriptor import Descriptor, DescriptorError, load_descriptor
from .module import AdapterModule, make_module_class

__all__ = ["AdapterModule", "Unavailable", "UNAVAILABLE", "load_adapters", "find_executable",
           "descriptor_dirs"]

log = logging.getLogger("wiz.adapters")
BUILTIN_DIR = Path(__file__).parent / "descriptors"
PATH_VAR = "WIZ_ADAPTER_PATH"
ROOT_VARS = {"su": "CWPROOT", "madagascar": "RSFROOT"}


@dataclass(frozen=True)
class Unavailable:
    name: str
    package: str | None     # None: the descriptor itself is invalid
    path: str
    reason: str


UNAVAILABLE: dict[str, Unavailable] = {}
_registered: set[str] = set()


def descriptor_dirs() -> list[Path]:
    dirs = [BUILTIN_DIR]
    for d in os.environ.get(PATH_VAR, "").split(os.pathsep):
        if d:
            dirs.append(Path(d))
    return dirs


def find_executable(d: Descriptor) -> tuple[str | None, str]:
    """(absolute path, '') of a descriptor's program, or (None, reason)."""
    found = shutil.which(d.program)
    if found:
        return str(Path(found).resolve()), ""
    var = ROOT_VARS[d.package]
    root = os.environ.get(var)
    if root:
        found = shutil.which(d.program, path=str(Path(root) / "bin"))
        if found:
            return str(Path(found).resolve()), ""
        where = f"${var}/bin ({var}={root})"
    else:
        where = f"${var}/bin ({var} is not set)"
    return None, f"{d.program} not found on PATH or in {where}"


def load_adapters() -> None:
    """(Re)scan the descriptor directories and register the available programs."""
    for name in _registered:
        if isinstance(_registry._REGISTRY.get(name), type) and \
                issubclass(_registry._REGISTRY[name], AdapterModule):
            del _registry._REGISTRY[name]
    _registered.clear()
    UNAVAILABLE.clear()
    seen: dict[str, str] = {}
    for directory in descriptor_dirs():
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.yaml")):
            _load_one(path, seen)


def _load_one(path: Path, seen: dict[str, str]) -> None:
    try:
        d = load_descriptor(path)
    except DescriptorError as e:
        log.warning("adapter descriptor skipped: %s", e)
        UNAVAILABLE[path.stem] = Unavailable(path.stem, None, str(path), str(e))
        return
    if d.program in seen:
        log.warning("adapter descriptor %s skipped: %s is already described by %s",
                    path, d.program, seen[d.program])
        return
    seen[d.program] = str(path)
    exe, reason = find_executable(d)
    if exe is None:
        UNAVAILABLE[d.program] = Unavailable(d.program, d.package, str(path), reason)
        return
    try:
        register_module(make_module_class(d, exe))
    except WizError as e:
        log.warning("adapter %s (%s) skipped: %s", d.program, path, e)
        UNAVAILABLE[d.program] = Unavailable(d.program, d.package, str(path), str(e))
        return
    _registered.add(d.program)
