"""Plugins: modules contributed by other packages through entry points.

A package registers modules by declaring an entry point in the "wiz.modules"
group (see README, "Writing a plugin"):

    [project.entry-points."wiz.modules"]
    mypkg = "mypkg.wiz_modules"

The entry point names either a Python module, whose import registers modules
with @register_module, or a callable (`"mypkg.wiz_modules:register"`) that
registers them when called; a Module subclass is registered directly.
load_modules() loads the built-in modules, then every plugin, then the
external-program adapters (wiz.adapters), once. A
plugin that fails to load is skipped with a warning naming it and the error;
modules it registered before failing are unregistered again.
"""
from __future__ import annotations

import inspect
import logging
from importlib import metadata

from . import module as _module
from .module import Module, register_module

ENTRY_POINT_GROUP = "wiz.modules"
log = logging.getLogger("wiz.plugins")
_loaded = False


def load_modules(reload: bool = False) -> None:
    """Register the built-in modules and those of every installed plugin (once)."""
    global _loaded
    from .. import modules as _builtin  # noqa: F401  (registers the built-in modules)

    if _loaded and not reload:
        return
    _loaded = True
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        load_plugin(ep)
    from ..adapters import load_adapters

    load_adapters()


def plugin_source(ep) -> str:
    """Distribution name of an entry point (its top-level package if unknown)."""
    dist = getattr(ep, "dist", None)
    if dist is not None and dist.name:
        return dist.name
    return ep.value.split(":")[0].split(".")[0]


def load_plugin(ep) -> bool:
    """Load one entry point; on failure warn, undo its registrations, return False."""
    source = plugin_source(ep)
    before = set(_module._REGISTRY)
    _module._loading_source.append(source)
    try:
        obj = ep.load()
        if inspect.isclass(obj) and issubclass(obj, Module):
            register_module(obj)
        elif callable(obj) and not inspect.ismodule(obj):
            obj()
    except Exception as e:
        for name in set(_module._REGISTRY) - before:
            del _module._REGISTRY[name]
        log.warning("plugin %r (%s, from %s) failed to load, skipped: %s: %s",
                    ep.name, ep.value, source, type(e).__name__, e)
        return False
    finally:
        _module._loading_source.pop()
    return True
