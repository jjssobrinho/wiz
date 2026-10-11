"""Stream effects the runtime applies around every module: the universal drop=."""
from __future__ import annotations

from .errors import ParamError
from .gather import StreamInfo


def module_label(m) -> str:
    """Where a module sits, for messages: 'demo.job:4 (qcamp)' or 'step 4 (qcamp)'."""
    if m.origin is not None:
        return f"{m.origin.path}:{m.origin.line} ({m.name})"
    return f"step {(m.step or 0) + 1} ({m.name})"


def apply_effects(m, before: StreamInfo | None, after: StreamInfo) -> StreamInfo:
    """Apply m's drop= to its output StreamInfo and record removed vectors.

    Every vector present before m but not after it (dropped, deleted, renamed)
    is remembered in removed, so a later reference can name the module.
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
    return out
