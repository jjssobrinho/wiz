"""Semantic tokens for job files: what each name is, from static validation.

Two layers. The lexical one scans the raw lines with context.tokenize (which
never raises), so a line with an error still gets its module, action and key
tokens, and $VAR positions are the file's own. The name layer reads the
validated streams of analysis.analyze (the analysis diagnostics use): a name is
a vector or an attribute exactly when it is one in the stream the module sees,
which is what completion offers there. Unknown names get no token.

Positions: 1-based lines, 0-based character offsets [start, end). The server
(server.py) converts to UTF-16 and LSP's relative encoding.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

from ..dataset import is_vector_name
from ..expr import FUNCTIONS as EXPR_FUNCTIONS
from ..runtime import Module, StreamInfo
from ..runtime.effects import module_origin
from ..runtime.module import BUILTIN, module_source
from ..select import FUNCTIONS as SELECT_FUNCTIONS
from .analysis import _modules, _params_for, _visible, analyze
from .context import Tok, blocks, tokenize

# The legend: append only, never reorder (clients cache it by index).
# module, action, vector, attribute and dropped are not LSP standard names;
# editors/vscode/package.json declares them (tests/test_lsp_semantic.py checks).
LEGEND_TYPES = ("module", "action", "parameter", "vector", "attribute", "function", "macro")
LEGEND_MODIFIERS = ("declaration", "modification", "defaultLibrary", "dropped")

_SELECT_FUNCTIONS = frozenset(f["name"] for f in SELECT_FUNCTIONS)
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MACRO = re.compile(r"\$\$|\$\{[A-Za-z_][A-Za-z0-9_]*\}|\$[A-Za-z_][A-Za-z0-9_]*")
_MERGE = re.compile(r"\s*(vec)\s*\(([^()]*)\)\s*$")


@dataclass(frozen=True)
class SemTok:
    line: int
    start: int
    end: int
    type: str
    mods: frozenset[str] = frozenset()


def tokens(text: str, path: str, env: Mapping[str, str] | None = None) -> list[SemTok]:
    """Semantic tokens of a job, sorted by position."""
    a = analyze(text, path, env)
    lines = text.splitlines()
    mods = _modules()
    by_line = {m.origin.line: i for i, m in enumerate(a.modules) if m.origin is not None}
    out: list[SemTok] = []
    for first, last in blocks(lines):
        toks = [t for n in range(first, last + 1) for t in tokenize(lines[n - 1], n)]
        i = by_line.get(first)
        module = a.modules[i] if i is not None else None
        if i is None or i >= len(a.streams):
            names = _Names(None, None, None, a.last)       # past the first failure
        else:
            names = _Names(module, *a.streams[i], None)
        out += _block(toks, mods, module, names)
    out.sort(key=lambda t: (t.line, t.start))
    return out


class _Names:
    """Classifies the names in one module's values.

    module   the configured module, with before/after its streams (after None:
             validation stopped at this module); module None: validation did
             not reach the block, and only references to vectors removed
             earlier (in last.removed) get a token
    """

    def __init__(self, module: Module | None, before: StreamInfo | None,
                 after: StreamInfo | None, last: StreamInfo | None):
        self.module, self.before, self.after, self.last = module, before, after, last
        self.ref = before if before is not None else after     # a source sees its output

    def dropping(self, key: str) -> bool:
        """True for the parameters whose names leave the stream here: drop= and
        `traces delete names=`."""
        m = self.module
        return key == "drop" or (m is not None and m.name == "traces"
                                 and m.action == "delete" and key == "names")

    def reference(self, name: str, drop: bool = False,
                  rewrite: bool = False) -> tuple[str, frozenset[str]] | None:
        """(type, modifiers) of a name a value refers to, or None if unknown.
        drop: the value removes it (see dropping); rewrite: a vector/vectors
        parameter, whose vectors the module may rewrite in place (e.g. mute)."""
        vector = is_vector_name(name)
        if self.module is None:
            if vector and self.last is not None and name in self.last.removed:
                return "vector", frozenset({"dropped"})
            return None
        if self.ref is None:
            return None
        if vector:
            if name in self.ref.vectors:
                if drop:
                    return "vector", frozenset({"dropped"})
                return "vector", frozenset({"modification"} if rewrite and self.rewrote(name)
                                           else ())
            if name in self.ref.removed:
                return "vector", frozenset({"dropped"})
            return None
        if name in _visible(self.ref):
            return "attribute", frozenset()
        return None

    def rewrote(self, name: str) -> bool:
        """True if this module rewrote an existing vector (it is the origin after it)."""
        return (self.module is not None and self.before is not None and self.after is not None
                and name in self.before.vectors and name in self.after.vectors
                and self.after.origins.get(name) == module_origin(self.module))

    def target(self, name: str) -> tuple[str, frozenset[str]] | None:
        """A name a str parameter gives (name=, out=, to=, ...): a token only if
        this module created it (declaration) or rewrote it (modification)."""
        if self.module is None or self.after is None:
            return None
        vector = is_vector_name(name)
        specs = self.after.vectors if vector else self.after.attributes
        if name not in specs or self.after.origins.get(name) != module_origin(self.module):
            return None
        had = self.before is not None and name in (
            self.before.vectors if vector else self.before.attributes)
        return ("vector" if vector else "attribute",
                frozenset({"modification" if had else "declaration"}))


def _block(toks: list[Tok], mods: dict, module: Module | None, names: _Names) -> list[SemTok]:
    out: list[SemTok] = []
    words = []
    for t in toks:
        if t.kind != "word":
            break
        words.append(t)
    cls = mods.get(words[0].text) if words and words[0].start == 0 else None
    if cls is not None:
        m = frozenset({"defaultLibrary"}) if module_source(cls) == BUILTIN else frozenset()
        w = words[0]
        out.append(SemTok(w.line, w.start, w.end, "module", m))
        if len(words) > 1 and words[1].text in cls.actions:
            out.append(SemTok(words[1].line, words[1].start, words[1].end, "action"))
    action = module.action if module is not None else (
        words[1].text if cls is not None and len(words) > 1 else None)
    params = _params_for(cls, action) if cls is not None else {}
    for t in toks:
        if t.kind != "param" or not t.text.isidentifier():
            continue
        out.append(SemTok(t.line, t.start, t.key_end, "parameter"))
        for m in _MACRO.finditer(t.value):
            if m.group() != "$$":
                out.append(SemTok(t.line, t.value_start + m.start(),
                                  t.value_start + m.end(), "macro"))
        p = params.get(t.text)
        if p is not None:
            out += _value_names(t, p, names)
    return out


def _value_names(t: Tok, p: dict, names: _Names) -> list[SemTok]:
    """Tokens for the names in one key=value, by the parameter's type."""
    value, base = t.value, t.value_start
    kind = p["type"]
    out: list[SemTok] = []

    def add(start: int, end: int, found) -> None:
        if found is not None:
            out.append(SemTok(t.line, base + start, base + end, *found))

    if t.text == "merge" and kind == "str":
        inner = value[1:-1] if t.quoted and len(value) > 1 else value
        shift = 1 if t.quoted else 0
        m = _MERGE.match(inner)
        if m is None:
            return out
        add(m.start(1) + shift, m.end(1) + shift, ("function", frozenset()))
        args, pos = [], m.start(2)
        for part in m.group(2).split(","):
            lead = len(part) - len(part.lstrip())
            args.append((part.strip(), pos + lead + shift))
            pos += len(part) + 1
        if len(args) == 3 and names.after is not None:
            (source, s_at), (new, n_at) = args[1], args[2]
            if is_vector_name(source):
                add(s_at, s_at + len(source), ("vector", frozenset()))
            if is_vector_name(new) and new in names.after.vectors:
                add(n_at, n_at + len(new), ("vector", frozenset({"declaration"})))
        return out
    if kind in ("vector", "vectors", "keys", "selector", "expr") or p["refers"]:
        drop = names.dropping(t.text)
        functions = (_SELECT_FUNCTIONS if kind == "selector"
                     else EXPR_FUNCTIONS if kind == "expr" else ())
        for m in _NAME.finditer(value):
            a, b = m.span()
            before = value[:a]
            if before.endswith(("$", "${")) or (a and (value[a - 1].isdigit()
                                                         or value[a - 1] in ".:")):
                continue                # a macro, part of a number, or a :suffix
            if value[b:].lstrip().startswith("("):
                if m.group() in functions:
                    add(a, b, ("function", frozenset()))
                continue
            add(a, b, names.reference(m.group(), drop, rewrite=kind in ("vector", "vectors")))
        return out
    if kind == "str":
        inner = value[1:-1] if t.quoted and len(value) > 1 else value
        if inner.isidentifier():
            shift = 1 if t.quoted else 0
            add(shift, shift + len(inner), names.target(inner))
    return out
