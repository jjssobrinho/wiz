"""External-program adapters: SU and Madagascar programs as flow modules.

Each program is described by a YAML file (docs/adapter.schema.json, docs/ADAPTERS.md).
Descriptors are read from every directory in $WIZ_ADAPTER_PATH, then from the
built-in su/ and rsf/ (Madagascar) directories; the first descriptor of a program wins,
so a local descriptor overrides a built-in one (a draft never does).
A program's module is registered only if its executable is found on PATH, or in
$CWPROOT/bin (SU) or $RSFROOT/bin (Madagascar); the others, and drafts
(review: true, see draft.py), are listed by `wiz modules --all` with the reason.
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
           "find_program", "descriptor_dirs"]

log = logging.getLogger("wiz.adapters")
BUILTIN_DIRS = [Path(__file__).parent / "su", Path(__file__).parent / "rsf"]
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
    """$WIZ_ADAPTER_PATH directories first (they override), then the built-in ones."""
    dirs = [Path(d) for d in os.environ.get(PATH_VAR, "").split(os.pathsep) if d]
    return dirs + list(BUILTIN_DIRS)


def find_executable(d: Descriptor) -> tuple[str | None, str]:
    """(absolute path, '') of a descriptor's program, or (None, reason)."""
    return find_program(d.program, d.package)


def find_program(program: str, package: str) -> tuple[str | None, str]:
    """(absolute path, '') of an SU ("su") or Madagascar ("madagascar") program
    on PATH or in $CWPROOT/bin / $RSFROOT/bin, or (None, reason)."""
    found = shutil.which(program)
    if found:
        return str(Path(found).resolve()), ""
    var = ROOT_VARS[package]
    root = os.environ.get(var)
    if root:
        found = shutil.which(program, path=str(Path(root) / "bin"))
        if found:
            return str(Path(found).resolve()), ""
        where = f"${var}/bin ({var}={root})"
    else:
        where = f"${var}/bin ({var} is not set)"
    return None, f"{program} not found on PATH or in {where}"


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
    for name in _registered:            # a draft of a program described elsewhere
        UNAVAILABLE.pop(name, None)


def _load_one(path: Path, seen: dict[str, str]) -> None:
    try:
        d = load_descriptor(path)
    except DescriptorError as e:
        log.warning("adapter descriptor skipped: %s", e)
        UNAVAILABLE[path.stem] = Unavailable(path.stem, None, str(path), str(e))
        return
    if d.program in seen:
        log.debug("adapter descriptor %s not used: %s is described by %s",
                  path, d.program, seen[d.program])
        return
    if d.review:                        # never registered, never shadows another
        UNAVAILABLE.setdefault(d.program, Unavailable(
            d.program, d.package, str(path),
            "draft descriptor (review: true): check it, then remove the flag"))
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
