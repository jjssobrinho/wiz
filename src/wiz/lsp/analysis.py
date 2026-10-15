"""Diagnostics, completion and hover for job files, independent of any LSP library.

Positions: lines are 1-based; columns in Diag are 1-based with an exclusive end
(like wiz.runtime.Span); completion ranges and cursors are 0-based character
offsets within a line. The server (server.py) converts to LSP's UTF-16 units.

Nothing here reads trace samples: flows are validated with
Flow.validate(static=True, header_checks=True).
"""
from __future__ import annotations

import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from ..dataset import META_FILE, WizError, is_vector_name
from ..expr import FUNCTIONS as EXPR_FUNCTIONS
from ..job import build_flow, expand_vars, job_env, parse_job
from ..runtime import Flow, JobError, Module, StreamInfo, list_modules, load_modules
from ..runtime.module import NONE_WORD, format_value
from ..select import FUNCTIONS as SELECT_FUNCTIONS
from .context import NAME_CHARS, Context, blocks, context_at, tokenize, word_around


# ----------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------
@dataclass
class Diag:
    line: int
    col: int
    end_col: int
    message: str
    severity: str = "error"             # "error" | "warning"
    related: list[tuple[str, int, int, int, str]] = field(default_factory=list)
    # (path, line, col, end_col, message), positions as above
    fix: tuple[str, int, int, int, str] | None = None
    # a quick fix: (title, line, col, end_col, replacement), positions as above


@dataclass
class Item:
    label: str
    kind: str               # module action param value attribute vector function file folder
    #                         variable snippet
    insert: str
    line: int
    start: int              # replaced range on the cursor line, 0-based [start, end)
    end: int
    detail: str = ""
    doc: str = ""           # Markdown
    snippet: bool = False
    sort: str = ""
    filter: str | None = None


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _modules() -> dict[str, type[Module]]:
    load_modules()
    return {c.name: c for c in list_modules()}


def _base_dir(path: str) -> Path:
    return Path(path).resolve().parent


def environment(path: str, env: Mapping[str, str] | None = None
                ) -> tuple[dict[str, str], JobError | None]:
    """$VAR values for a job (wiz.env + process environment) and a wiz.env error."""
    if env is not None:
        return dict(env), None
    try:
        return job_env(path), None
    except JobError as e:
        return dict(os.environ), e
    except WizError:
        return dict(os.environ), None


_STREAMS: OrderedDict = OrderedDict()
_UNAVAILABLE = object()


def stream_before(text: str, path: str, line: int, env: Mapping[str, str]):
    """The stream entering the module that starts at line, validated statically
    from the lines above only. None at the source; _UNAVAILABLE if those lines
    do not build or validate."""
    prefix = "\n".join(text.splitlines()[:line - 1])
    return _validated(prefix, path, env)


def stream_through(text: str, path: str, end_line: int, env: Mapping[str, str]):
    """The stream after the module whose block ends at end_line."""
    return _validated("\n".join(text.splitlines()[:end_line]), path, env)


def _validated(prefix: str, path: str, env: Mapping[str, str]):
    key = (path, prefix, tuple(sorted(env.items())))
    if key in _STREAMS:
        _STREAMS.move_to_end(key)
        return _STREAMS[key]
    try:
        steps = parse_job(prefix, path, env)
        if not steps:
            result = None
        else:
            flow = build_flow(steps, path, base_dir=_base_dir(path))
            result = flow.validate(static=True)[-1]
    except Exception:       # noqa: BLE001 - any failure: no stream here
        result = _UNAVAILABLE
    _STREAMS[key] = result
    if len(_STREAMS) > 64:
        _STREAMS.popitem(last=False)
    return result


def source_stream(ctx: Context, cls: type[Module], path: str, env) -> StreamInfo | None:
    """For a source module (no stream above it): the stream of the input its
    path parameter names, read statically (meta.json or the first SU header)."""
    if not cls.is_source:
        return None
    names = {p.name for p in cls.params if p.type == "path"}
    for tok in ctx.params:
        if tok.text not in names:
            continue
        value = tok.value[1:-1] if tok.quoted and tok.value.endswith('"') else tok.value
        info = _static_stream(value, path, env)
        if info is not None:
            return info
    return None


def _static_stream(value: str, path: str, env) -> StreamInfo | None:
    """The stream of the dataset or SU file at `value` (relative to the job),
    read statically; None if it cannot be read."""
    from ..modules.io import open_source, source_info

    try:
        if "$" in value:
            value = expand_vars(value, env)[0]
        f = Path(value).expanduser()
        if not f.is_absolute():
            f = _base_dir(path) / f
        info = source_info(open_source(f, static=True))
    except Exception:       # noqa: BLE001 - not there (yet): no stream
        return None
    info.origins = {n: {"file": str(f)} for n in [*info.attributes, *info.vectors]}
    return info


def _param_doc(p: dict) -> str:
    lines = [f"`{p['name']}` — {p['type']}" + (" (required)" if p["required"] else "")]
    if p["default"] is not None:
        lines.append(f"default `{format_value(p['default'])}`")
    if p["units"]:
        lines.append(f"units {p['units']}")
    if p["choices"]:
        lines.append("one of " + ", ".join(f"`{c}`" for c in p["choices"]))
    if p["multiple"]:
        lines.append("repeatable")
    if p["table"]:
        lines.append(f"table `{p['table']}`: one row per line")
    if p["allow_none"]:
        lines.append(f"`{NONE_WORD}`: no value")
    out = "  \n".join(lines)
    return out + (f"\n\n{p['help']}" if p["help"] else "")


def _param_line(p: dict) -> str:
    """`key=default` [units] — help (required, choices, ...), one list item."""
    head = f"`{p['name']}=`" if p["default"] is None else \
        f"`{p['name']}={format_value(p['default'])}`"
    notes = []
    if p["required"]:
        notes.append("**required**")
    if p["units"]:
        notes.append(p["units"])
    tail = []
    if p["choices"]:
        tail.append("one of " + ", ".join(f"`{c}`" for c in p["choices"]))
    if p["multiple"]:
        tail.append("repeatable")
    if p["table"]:
        tail.append("table column: one row per line")
    text = p["help"] + (f" ({'; '.join(tail)})" if tail else "")
    return f"- {head}{' ' + ' · '.join(notes) if notes else ''} — {text}"


def _examples_md(examples: list[str]) -> str:
    if not examples:
        return ""
    label = "Example" if len(examples) == 1 else "Examples"
    return f"\n\n{label}:\n```\n" + "\n".join(examples) + "\n```"


def _module_doc(cls: type[Module], action: str | None = None) -> str:
    """Hover and completion help: a plain list (it reads well as raw Markdown,
    as Neovim shows it) and the module's examples."""
    d = cls.describe()
    title = f"{d['name']} {action}" if action else d["name"]
    head = f"**{title}** — {cls._help_text(action)}"
    facts = ["source" if d["is_source"] else f"trace behavior `{d['trace_behavior']}`",
             f"from `{d['source']}`"]
    parts = [head, " · ".join(facts)]
    if d["actions"] and not action:
        parts.append("\n".join(f"- `{d['name']} {a}` — {d['action_help'][a]}"
                                for a in d["actions"]))
    params = d["action_params"].get(action, d["params"]) if action else d["params"]
    lines = [_param_line(p) for p in params if not p["common"] and (action or not p["actions"])]
    if lines:
        parts.append("Parameters:\n" + "\n".join(lines))
    return "\n\n".join(parts) + _examples_md(cls.examples_for(action))


def _params_for(cls: type[Module], action: str | None) -> dict[str, dict]:
    d = cls.describe()
    params = d["action_params"].get(action, d["params"]) if cls.actions else d["params"]
    if cls.actions and action not in cls.actions:
        params = d["params"]
    return {p["name"]: p for p in params}


def _origin_text(origin: dict | None, path: str) -> str:
    if not origin:
        return ""
    if "file" in origin:
        f = Path(origin["file"])
        try:
            f = f.relative_to(_base_dir(path))
        except ValueError:
            pass
        return f"from input `{f}`"
    if "line" in origin:
        where = (f"line {origin['line']}" if origin.get("path") == path
                 else f"{origin['path']}:{origin['line']}")
        return f"created on {where} by `{origin['module']}`"
    return f"created by step {origin.get('step')} (`{origin['module']}`)"


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------
def _diag(e: JobError, severity: str = "error") -> Diag:
    s = e.span
    fix = None
    if getattr(e, "fix", None) is not None:
        span, text = e.fix
        fix = (f"Replace with: {text}", span.line, span.col, span.end_col, text)
    return Diag(s.line, s.col, s.end_col, e.msg if not e.module else f"{e.module}: {e.msg}",
                severity, fix=fix)


@dataclass
class Analysis:
    """What the server knows about one version of a job: its diagnostics and,
    for every module validation reached, the streams around it.

    modules  the configured modules, in job order, up to the first one that
             failed to parse or configure
    streams  per module of modules: (stream entering it, stream leaving it), for
             the modules validation got through; the module validation stopped
             at gets (stream entering it, None)
    last     the last stream validation produced (None if it produced none)
    """
    env: dict[str, str]
    diags: list[Diag] = field(default_factory=list)
    modules: list[Module] = field(default_factory=list)
    streams: list[tuple[StreamInfo | None, StreamInfo | None]] = field(default_factory=list)
    last: StreamInfo | None = None


_ANALYSES: OrderedDict = OrderedDict()     # key -> (time.monotonic(), Analysis)
FRESH = 1.0             # seconds an analysis is reused for diagnostics


def analyze(text: str, path: str, env: Mapping[str, str] | None = None,
            max_age: float | None = None) -> Analysis:
    """Parse, configure and statically validate a job, cached by text, path and
    environment so diagnostics and semantic tokens share one validation.

    max_age  reuse a cached analysis only if it is at most this many seconds old
             (files the job reads may have changed since); None: any age
    """
    env, env_error = environment(path, env)
    key = (path, text, tuple(sorted(env.items())))
    hit = _ANALYSES.get(key)
    if hit is not None and (max_age is None or time.monotonic() - hit[0] <= max_age):
        _ANALYSES.move_to_end(key)
        return hit[1]
    result = _analyze(text, path, env, env_error)
    _ANALYSES[key] = (time.monotonic(), result)
    _ANALYSES.move_to_end(key)
    if len(_ANALYSES) > 16:
        _ANALYSES.popitem(last=False)
    return result


def diagnostics(text: str, path: str, env: Mapping[str, str] | None = None) -> list[Diag]:
    """Every syntax and configuration error, the first validation error, and
    validation warnings. Static: no trace sample is read. Reuses an analysis
    only from the last second (e.g. the one semantic tokens just made)."""
    return list(analyze(text, path, env, max_age=FRESH).diags)


def _analyze(text: str, path: str, env: dict[str, str], env_error: JobError | None) -> Analysis:
    result = Analysis(env)
    out = result.diags
    if env_error is not None:
        s = env_error.span
        out.append(Diag(1, 1, 1, f"{Path(env_error.path).name}: {env_error.msg}", "error",
                        [(env_error.path, s.line, s.col, s.end_col, env_error.msg)]))
    base = _base_dir(path)
    lines = text.splitlines()
    try:
        steps = [(st, None) for st in parse_job(text, path, env)]
    except JobError:
        steps = []
        for a, b in blocks(lines):
            chunk = "\n" * (a - 1) + "\n".join(lines[a - 1:b])
            try:
                steps += [(st, None) for st in parse_job(chunk, path, env)]
            except JobError as e:
                steps.append((None, e))
    modules: list[Module | None] = []
    for st, err in steps:
        if err is None:
            try:
                modules.append(build_flow([st], path, base_dir=base).modules[0])
                continue
            except JobError as e:
                err = e
            except Exception as e:      # noqa: BLE001 - a broken plugin must not kill the server
                err = JobError(path, st.line, st.col, st.module,
                               f"internal error: {type(e).__name__}: {e}", st.name_span)
        out.append(_diag(err))
        modules.append(None)
    good = []
    for m in modules:
        if m is None:
            break
        good.append(m)
    result.modules = good
    if good:
        flow = Flow(good)
        try:
            flow.validate(static=True, header_checks=True)
        except JobError as e:
            out.append(_diag(e))
        except WizError as e:
            out.append(Diag(good[0].origin.line, 1, 2, str(e)))
        except Exception as e:          # noqa: BLE001
            out.append(Diag(good[0].origin.line, 1, 2,
                            f"internal error: {type(e).__name__}: {e}"))
        for w in flow.warnings:
            if w.span is not None:
                out.append(Diag(w.span.line, w.span.col, w.span.end_col,
                                f"{w.module}: {w.msg}", "warning"))
        result.streams, result.last = _module_streams(flow)
    out.sort(key=lambda d: (d.line, d.col))
    return result


def _module_streams(flow: Flow):
    """(before, after) per user module from a (possibly failed) validation: a
    fused step contributes one entry per part. The module validation stopped at
    gets (before, None); modules after it get nothing."""
    streams: list[tuple[StreamInfo | None, StreamInfo | None]] = []
    before: StreamInfo | None = None
    infos = flow.infos or []
    for i, step in enumerate(flow.steps or []):
        done = i < len(infos)
        parts = getattr(step, "parts", None)
        if parts is None:
            streams.append((before, infos[i] if done else None))
            if not done:
                break
            before = infos[i]
            continue
        part_infos = getattr(step, "part_infos", [])
        for j, _ in enumerate(parts):
            if j < len(part_infos):
                streams.append((before, part_infos[j]))
                before = part_infos[j]
            else:
                streams.append((before, None))
                break
        if not done:
            break
    return streams, before


# ----------------------------------------------------------------------------
# completion
# ----------------------------------------------------------------------------
def complete(text: str, path: str, line: int, col: int,
             env: Mapping[str, str] | None = None) -> list[Item]:
    """Completion items at 1-based line, 0-based character col."""
    env, _ = environment(path, env)
    lines = text.splitlines() or [""]
    if line > len(lines):
        lines += [""] * (line - len(lines))
    ctx = context_at(lines, line, col)
    mods = _modules()
    if ctx.kind == "module":
        return _complete_modules(ctx, mods)
    cls = mods.get(ctx.module or "")
    if cls is None or ctx.kind in ("comment", "none"):
        return []
    if ctx.kind == "action":
        if cls.actions:
            return [Item(a, "action", a, line, ctx.start, ctx.end, detail=cls._help_text(),
                         doc=_module_doc(cls, a)) for a in cls.actions]
        ctx.kind = "key"
    action = ctx.action if ctx.action in cls.actions else None
    if ctx.kind == "key":
        return _complete_keys(ctx, cls, action)
    return _complete_value(ctx, cls, action, text, path, env, lines)


@dataclass
class _P:
    name: str


def _snippet_for(cls: type[Module], action: str | None) -> tuple[str, str]:
    """(label, snippet) inserting the module with the parameters of its first
    example as tab stops, each holding the example's value (selected, so typing
    replaces it); the required parameters only if there is no example, or it
    lacks one of them."""
    label = f"{cls.name} {action}" if action else cls.name
    example = cls.examples_for(action)[:1]
    shown = {t.text: t.value for t in tokenize(example[0].splitlines()[0], 1)
             if t.kind == "param"} if example else {}
    names = [p.name for p in cls.all_params() if p.required and p.applies_to(action)]
    params = [_P(n) for n in (list(shown) if shown and set(names) <= set(shown) else names)]

    def stop(i: int, name: str) -> str:
        value = shown.get(name, "")
        value = value.replace("\\", "\\\\").replace("$", "\\$").replace("}", "\\}")
        return f"{name}=${{{i}:{value}}}" if value else f"{name}=${{{i}}}"

    stops = " ".join(stop(i, p.name) for i, p in enumerate(params, 1))
    return label, (f"{label} {stops}" if stops else label)


def _complete_modules(ctx: Context, mods: dict) -> list[Item]:
    items = []
    for cls in mods.values():
        help_ = cls._help_text().split(". ")[0].rstrip(".")
        detail = f"{help_} · {cls.describe()['source']}"
        for action in (cls.actions or (None,)):
            label, snippet = _snippet_for(cls, action)
            items.append(Item(label, "module", snippet, ctx.line, ctx.start, ctx.end,
                              detail=detail, doc=_module_doc(cls, action), snippet=True,
                              sort=f"{'0' if cls.is_source else '1'}{label}",
                              filter=label))
    return items


def _complete_keys(ctx: Context, cls: type[Module], action: str | None) -> list[Item]:
    params = _params_for(cls, action)
    used_block = {k for _, k in ctx.keys_in_block}
    used_line = ctx.keys_on_line()
    items = []
    for name, p in params.items():
        if p["multiple"]:
            pass
        elif p["table"]:
            if name in used_line:
                continue
        elif name in used_block:
            continue
        detail = p["type"] + (f" [{p['units']}]" if p["units"] else "")
        if p["default"] is not None:
            detail += f" = {format_value(p['default'])}"
        sort = ("0" if p["required"] else "2" if p["common"] else "1") + name
        items.append(Item(name, "param", f"{name}=", ctx.line, ctx.start, ctx.end,
                          detail=detail, doc=_param_doc(p), sort=sort))
    return items


_VAR_RE = re.compile(r"\$(\{?)([A-Za-z0-9_]*)$")


def _complete_value(ctx: Context, cls, action, text, path, env, lines) -> list[Item]:
    p = _params_for(cls, action).get(ctx.key or "")
    if p is None:
        return []
    prefix = ctx.prefix
    m = _VAR_RE.search(prefix)
    if m:
        start = ctx.start + m.start()
        brace = m.group(1)
        end = ctx.word_end + (1 if brace and ctx.prefix[-1:] != "}" and
                              lines[ctx.line - 1][ctx.word_end:ctx.word_end + 1] == "}" else 0)
        return [Item(f"${name}", "variable", f"${{{name}}}" if brace else f"${name}",
                     ctx.line, start, end, detail=value[:80], filter=f"${brace}{name}")
                for name, value in sorted(env.items())]
    item_start = ctx.start + max(prefix.rfind(","), prefix.rfind(";")) + 1

    if p["choices"] or p["type"] == "bool":
        choices = [format_value(c) for c in (p["choices"] or [True, False])]
        if p["allow_none"]:
            choices.append(NONE_WORD)
        return [Item(c, "value", c, ctx.line, ctx.start, ctx.end) for c in choices]
    if p["type"] == "path":
        return _complete_path(ctx, path, env)
    if ctx.key == "merge" and p["type"] == "str":
        return _complete_merge(ctx, path, env)

    info = stream_before(text, path, ctx.block_start, env)
    if info is None:
        info = source_stream(ctx, cls, path, env)
    if ctx.key == "drop" and ctx.block_end is not None:
        after = stream_through(_without_token(lines, ctx), path, ctx.block_end, env)
        if isinstance(after, StreamInfo):
            info = after
    if not isinstance(info, StreamInfo):
        info = None
    if p["type"] == "selector":
        return _complete_selector(ctx, info, path)
    if p["type"] == "expr":
        return _complete_expr(ctx, info, path)
    if info is None:
        return []
    if p["type"] in ("vector", "vectors") or p["refers"] == "vector":
        cur = prefix[item_start - ctx.start:]
        if ":" in cur:
            return []
        return _names(ctx, info, path, info.vectors, "vector", item_start)
    if p["type"] == "keys" or p["refers"] == "attribute":
        start = item_start
        if prefix[start - ctx.start:start - ctx.start + 1] == "-":
            start += 1
        return _names(ctx, info, path, _visible(info), "attribute", start)
    return []


def _without_token(lines: list[str], ctx: Context) -> str:
    """The job text with the key=value under the cursor removed (it is being typed)."""
    out = list(lines)
    t = ctx.token
    text = out[ctx.line - 1]
    out[ctx.line - 1] = text[:t.start] + " " * (t.end - t.start) + text[t.end:]
    return "\n".join(out)


def _visible(info: StreamInfo) -> dict:

    return {k: v for k, v in info.attributes.items() if not v.get("hidden")}


def _names(ctx, info, path, specs: dict, kind: str, start: int, end: int | None = None):
    out = []
    for name, spec in specs.items():
        detail = spec.get("type", "") + (f" [{spec['units']}]" if spec.get("units") else "")
        out.append(Item(name, kind, name, ctx.line, start, ctx.word_end if end is None else end,
                        detail=detail, doc=_origin_text(info.origins.get(name), path),
                        sort=("0" if kind == "attribute" else "1") + name))
    return out


def _ident_start(ctx: Context) -> int:
    a = len(ctx.prefix)
    while a > 0 and ctx.prefix[a - 1] in NAME_CHARS:
        a -= 1
    return ctx.start + a


def _complete_selector(ctx: Context, info, path) -> list[Item]:
    part_off = ctx.prefix.rfind(";") + 1
    part = ctx.prefix[part_off:]
    open_ = part.rfind("(")
    if open_ < 0:
        lead = len(part) - len(part.lstrip())
        start = ctx.start + part_off + lead
        out = []
        for f in SELECT_FUNCTIONS:
            args = [a for a in f["args"] if not a["optional"]]
            stops = ", ".join(f"${{{i}:{a['name']}}}" for i, a in enumerate(args, 1))
            out.append(Item(f["name"], "snippet", f"{f['name']}({stops})", ctx.line, start,
                            ctx.col, detail=f["signature"], doc=f["help"], snippet=True))
        return out
    if "," in part[open_:] or info is None:
        return []
    return _names(ctx, info, path, _visible(info), "attribute", _ident_start(ctx))


def _complete_expr(ctx: Context, info, path) -> list[Item]:
    start = _ident_start(ctx)
    out = []
    if info is not None:
        out += _names(ctx, info, path, _visible(info), "attribute", start)
        out += _names(ctx, info, path, info.vectors, "vector", start)
    for name, (_, lo, hi) in EXPR_FUNCTIONS.items():
        nargs = str(lo) if lo == hi else f"{lo}-{hi}"
        out.append(Item(name, "function", f"{name}(${{1}})", ctx.line, start, ctx.word_end,
                        detail=f"function, {nargs} argument{'s' * (hi != 1)}",
                        snippet=True, sort="2" + name))
    return out


_MERGE_SNIPPET = "vec(${1:path}, ${2:SOURCE}, ${3:NEW})"


def _complete_merge(ctx: Context, path: str, env) -> list[Item]:
    """merge=vec(path, SOURCE, NEW): the snippet, then paths, then the vectors
    of the dataset the path names. NEW is a new name: nothing to offer."""
    open_ = ctx.prefix.find("(")
    if open_ < 0:
        return [Item("vec", "snippet", _MERGE_SNIPPET, ctx.line, ctx.start, ctx.end,
                     detail="vec(path, SOURCE_VECTOR, NEW_NAME)", snippet=True)]
    args = ctx.prefix[open_ + 1:].split(",")
    arg_start = ctx.start + len(ctx.prefix) - len(args[-1])
    typed = args[-1].lstrip()
    start = arg_start + len(args[-1]) - len(typed)
    if len(args) == 1:
        return _complete_path(ctx, path, env, typed, start)
    if len(args) == 2:
        info = _static_stream(args[0].strip(), path, env)
        if info is not None:
            return _names(ctx, info, path, info.vectors, "vector", start)
    return []


def _complete_path(ctx: Context, path: str, env, typed: str | None = None,
                   start: int | None = None) -> list[Item]:
    """Files and folders for the path typed so far (default: the whole value),
    replacing from `start` to the cursor."""
    if typed is None:
        typed, start = ctx.prefix, ctx.start
    head, sep, partial = typed.rpartition("/")
    head_text = head + sep
    shown = head_text
    if "$" in shown:
        try:
            shown = expand_vars(shown, env)[0]
        except JobError:
            return []
    d = Path(shown).expanduser() if shown else Path(".")
    if not d.is_absolute():
        d = _base_dir(path) / d
    try:
        entries = list(os.scandir(d))
    except OSError:
        return []
    out = []
    for e in entries[:2000]:
        name = e.name
        if not name.startswith(partial) or (name.startswith(".") and not partial.startswith(".")):
            continue
        try:
            is_dir = e.is_dir()
        except OSError:
            continue
        if is_dir and (Path(e.path) / META_FILE).is_file():
            rank, kind, label, detail = "0", "folder", name, "wiz dataset"
        elif not is_dir and name.lower().endswith(".su"):
            rank, kind, label, detail = "1", "file", name, "SU file"
        elif is_dir:
            rank, kind, label, detail = "2", "folder", name + "/", "directory"
        else:
            rank, kind, label, detail = "3", "file", name, ""
        out.append(Item(label, kind, head_text + label, ctx.line, start, ctx.col,
                        detail=detail, sort=rank + name.lower(), filter=head_text + label))
    return out


# ----------------------------------------------------------------------------
# hover
# ----------------------------------------------------------------------------
def hover(text: str, path: str, line: int, col: int,
          env: Mapping[str, str] | None = None) -> str | None:
    """Markdown for what is under the cursor, or None."""
    env, _ = environment(path, env)
    lines = text.splitlines()
    if not 0 < line <= len(lines):
        return None
    ctx = context_at(lines, line, col)
    mods = _modules()
    cls = mods.get(ctx.module or "")
    if ctx.kind == "module" and ctx.token is not None and cls is not None:
        return _module_doc(cls, ctx.action if ctx.action in cls.actions else None)
    if cls is None:
        return None
    action = ctx.action if ctx.action in cls.actions else None
    if ctx.kind == "action" and ctx.token is not None and ctx.token.text in cls.actions:
        return _module_doc(cls, ctx.token.text)
    if ctx.kind == "key" and ctx.token is not None and ctx.token.kind == "param":
        p = _params_for(cls, action).get(ctx.token.text)
        return _param_doc(p) if p else None
    if ctx.kind != "value":
        return None
    a, b = word_around(lines[line - 1], col)
    name = lines[line - 1][a:b]
    if not name or name[0].isdigit():
        return None
    p = _params_for(cls, action).get(ctx.key or "")
    if p is not None and p["type"] == "selector" and lines[line - 1][b:b + 1] == "(":
        f = next((f for f in SELECT_FUNCTIONS if f["name"] == name), None)
        if f:
            return f"`{f['signature']}` — {f['help']}"
    if p is not None and p["type"] == "expr" and name in EXPR_FUNCTIONS:
        _, lo, hi = EXPR_FUNCTIONS[name]
        return f"`{name}` — expression function, {lo if lo == hi else f'{lo} to {hi}'} " \
               f"argument{'s' * (hi != 1)}"
    for info in (stream_before(text, path, ctx.block_start, env),
                 stream_through(text, path, ctx.block_end or line, env),
                 source_stream(ctx, cls, path, env)):

        if not isinstance(info, StreamInfo):
            continue
        kind = "vector" if is_vector_name(name) else "attribute"
        spec = (info.vectors if kind == "vector" else info.attributes).get(name)
        if spec is None:
            continue
        units = f" · {spec['units']}" if spec.get("units") else ""
        where = _origin_text(info.origins.get(name), path)
        return f"**{name}** — {kind} · {spec.get('type', '?')}{units}" + (
            f"\n\n{where}" if where else "")
    return None
