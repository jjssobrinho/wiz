"""Stream effects the runtime applies around every module: the universal drop=,
and recording where attributes and vectors entered the stream (StreamInfo.origins)."""
from __future__ import annotations

from .errors import ParamError
from .gather import StreamInfo


def module_label(m) -> str:
    """Where a module sits, for messages: 'demo.job:4 (qcamp)' or 'step 4 (qcamp)'."""
    if m.origin is not None:
        return f"{m.origin.path}:{m.origin.line} ({m.name})"
    return f"step {(m.step or 0) + 1} ({m.name})"


def module_origin(m) -> dict:
    """StreamInfo.origins entry for names a module creates."""
    label = getattr(m, "label", m.name)
    if m.origin is not None:
        return {"module": label, "path": m.origin.path, "line": m.origin.line}
    return {"module": label, "step": (m.step or 0) + 1}


def apply_effects(m, before: StreamInfo | None, after: StreamInfo) -> StreamInfo:
    """Apply m's drop= to its output StreamInfo and record removed vectors.

    Every vector present before m but not after it (dropped, deleted, renamed)
    is remembered in removed, so a later reference can name the module. Every
    attribute or vector that is new after m, or whose spec m changed, gets m as
    its origin (unless m set one itself, as `in` does with its input file). A
    module that rewrites a name without changing its spec (e.g. overwrite=true)
    removes it from out.origins to be recorded as its origin.
    """
    drop = m.values.get("drop") or []
    for v in drop:
        if v not in after.vectors:
            raise ParamError(m.name, "drop", f"parameter 'drop': {after.vector_problem(v)}",
                             at_value=True)
    out = after.replace()
    for v in drop:
        del out.vectors[v]
    if not out.vectors:
        raise ParamError(m.name, "drop" if drop else None,
                         ("parameter 'drop': " if drop else "")
                         + "this would remove the last vector; a stream needs at least one",
                         at_value=bool(drop))
    label = module_label(m)
    gone = set(drop) | ({v for v in before.vectors if v not in out.vectors} if before else set())
    for v in gone:
        out.removed[v] = label
    for v in out.vectors:
        out.removed.pop(v, None)
    _record_origins(m, before, out)
    return out


def _record_origins(m, before: StreamInfo | None, out: StreamInfo) -> None:
    prev = before.origins if before is not None else {}
    origins = {}
    for kind in ("attributes", "vectors"):
        old = getattr(before, kind) if before is not None else {}
        for name, spec in getattr(out, kind).items():
            if name not in out.origins:
                origins[name] = module_origin(m)    # new, or rewritten (the module dropped it)
            elif out.origins[name] != prev.get(name):
                origins[name] = out.origins[name]   # set by the module itself
            elif name in old and old[name] == spec:
                origins[name] = prev[name]          # passed through unchanged
            else:
                origins[name] = module_origin(m)    # its spec changed
    out.origins = origins

