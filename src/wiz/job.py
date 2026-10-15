"""Job files: a list of modules, compiled to a Flow.

    # demo.job
    in         file=marm.wiz select=range(tracf, 1, 120, 10)
    sort       keys=fldr,offset
    attributes add name=wb_twt units=ms
        expr="1000*sqrt((2*450)**2 + offset**2)/1500"
    gain                  # (a module with time-varying parameters time, scale)
        time=0     scale=1
        time=1500  scale=4

Grammar:
    module    := MODULE [ACTION] {KEY=VALUE}       starts at column 1
                 {indented line of [ACTION] {KEY=VALUE}}
    VALUE     := "quoted"  (escapes: \\" and \\\\)
               | bare      (no spaces, except inside balanced parentheses)
    A module starts on a line beginning at column 1; every following indented
    line continues it (blank and comment lines in between are ignored).
    '#' starts a comment (outside quotes); a trailing '\\' continues the line.
    $VAR and ${VAR} are replaced by environment variables before tokenizing
    (not inside comments); $$ is a literal '$'; an undefined variable is an error.
    load_job() also reads KEY=VALUE lines from a file named wiz.env next to the
    job (see read_env_file); the process environment wins on conflicts.
    ACTION is allowed only for modules that declare actions. A key may be
    repeated only if its parameter is declared multiple=True, or once per line
    for table parameters (Param(table=...)): each line of the module's block is
    one row of the table, so time-varying values are written one time per line.

parse_job() handles syntax only; build_flow() looks modules up and configures
them; load_job() does both for a file. All errors are JobErrors pointing at
file:line:col, with the span of the token at fault (JobError.span).
"""
from __future__ import annotations

import difflib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from .dataset import WizError
from .runtime import Flow, Module, list_modules, load_modules
from .runtime.errors import JobError, Origin, ParamError, RawValue, Span

ENV_FILE = "wiz.env"
_BLANK = " \t"
_NAME_START = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_"
_NAME_CHARS = _NAME_START + "0123456789"


@dataclass
class Step:
    """One parsed statement. Positions are 1-based (line, col)."""
    module: str
    line: int
    col: int
    action: str | None = None
    action_pos: tuple[int, int] | None = None
    params: dict[str, list[RawValue]] = field(default_factory=dict)  # every occurrence
    name_span: Span | None = None
    action_span: Span | None = None
    end_line: int | None = None     # last line holding a token of the statement


# ----------------------------------------------------------------------------
# syntax
# ----------------------------------------------------------------------------
def expand_vars(line: str, env: Mapping[str, str], path: str = "<job>",
                lineno: int = 1, ends: list[int] | None = None) -> tuple[str, list[int]]:
    """Replace $VAR / ${VAR} in one physical line (comments are left alone).

    Returns the expanded text and, for every expanded character, the 0-based
    column it came from in the original line (characters of a substituted
    value map to its '$'), so errors can still point into the file.
    If ends is given, it receives for every expanded character the 0-based
    exclusive end of what it came from (for a substituted value, the end of
    the whole $VAR reference), so token spans can be mapped back too.
    """
    out: list[str] = []
    cols: list[int] = []
    stops: list[int] = [] if ends is None else ends
    i, n, quoted = 0, len(line), False

    def error(start: int, end: int, msg: str) -> JobError:
        return JobError(path, lineno, start + 1, None, msg, Span(lineno, start + 1, end + 1))

    while i < n:
        c = line[i]
        if c == '"' and (i == 0 or line[i - 1] != "\\"):
            quoted = not quoted
        if c == "#" and not quoted:
            out.append(line[i:])
            cols.extend(range(i, n))
            stops.extend(range(i + 1, n + 1))
            break
        if c != "$":
            out.append(c)
            cols.append(i)
            stops.append(i + 1)
            i += 1
            continue
        start = i
        if i + 1 < n and line[i + 1] == "$":
            out.append("$")
            cols.append(start)
            stops.append(start + 2)
            i += 2
            continue
        if i + 1 < n and line[i + 1] == "{":
            close = line.find("}", i + 2)
            if close < 0:
                raise error(start, n, "unterminated '${'")
            name, i = line[i + 2:close], close + 1
        else:
            j = i + 1
            while j < n and line[j] in _NAME_CHARS:
                j += 1
            name, i = line[i + 1:j], j
        if not name or name[0] not in _NAME_START or any(ch not in _NAME_CHARS for ch in name):
            raise error(start, max(i, start + 1),
                        f"invalid variable reference {line[start:i] or '$'!r} "
                        f"(write $$ for a literal '$')")
        if name not in env:
            raise error(start, i, f"environment variable {name!r} is not defined")
        value = env[name]
        out.append(value)
        cols.extend([start] * len(value))
        stops.extend([i] * len(value))
    return "".join(out), cols


class _Line:
    """Scanner over one physical line; appends tokens for the current statement."""

    def __init__(self, text: str, lineno: int, path: str, module: str | None,
                 colmap: list[int] | None = None, row: int = 0,
                 endmap: list[int] | None = None):
        self.s, self.n, self.lineno, self.path = text, len(text), lineno, path
        self.module = module
        self.colmap = colmap
        self.endmap = endmap
        self.row = row

    def col(self, pos: int) -> int:
        """1-based column in the original line for position pos of the scanned text."""
        if self.colmap is None:
            return pos + 1
        if pos < len(self.colmap):
            return self.colmap[pos] + 1
        return (self.colmap[-1] + 2) if self.colmap else 1

    def end_col(self, end: int) -> int:
        """1-based exclusive end column in the original line of a token ending
        (exclusively) at position end of the scanned text."""
        if self.endmap is None or end <= 0:
            return end + 1
        if end - 1 < len(self.endmap):
            return self.endmap[end - 1] + 1
        return (self.endmap[-1] + 1 + end - len(self.endmap)) if self.endmap else end + 1

    def span(self, start: int, end: int) -> Span:
        return Span(self.lineno, self.col(start), max(self.end_col(end), self.col(start) + 1))

    def error(self, pos: int, msg: str, end: int | None = None) -> JobError:
        """Error at pos; its span runs to end (default: the one character at pos)."""
        return JobError(self.path, self.lineno, self.col(pos), self.module, msg,
                        self.span(pos, pos + 1 if end is None else end))

    def rest_is_blank(self, pos: int) -> bool:
        """True if only blanks or a comment follow pos."""
        rest = self.s[pos:].lstrip(_BLANK)
        return not rest or rest.startswith("#")

    def scan(self, tokens: list) -> bool:
        """Tokenize the line into tokens; return True if it ends with a continuation."""
        s, n, i = self.s, self.n, 0
        while True:
            while i < n and s[i] in _BLANK:
                i += 1
            if i >= n or s[i] == "#":
                return False
            if s[i] == "\\":
                if self.rest_is_blank(i + 1):
                    return True
                raise self.error(i, "unexpected '\\' (only allowed at the end of a line)")
            if s[i] == '"':
                raise self.error(i, 'unexpected quoted string; values are written key="..."')
            if s[i] == "=":
                raise self.error(i, "missing parameter name before '='")
            start = i
            while i < n and s[i] not in _BLANK and s[i] not in '=#"\\':
                i += 1
            word = s[start:i]
            if i < n and s[i] == "=":
                if not word.isidentifier():
                    raise self.error(start, f"invalid parameter name {word!r}", i)
                i = self.value(word, start, i + 1, tokens)
                continue
            if i < n and s[i] in '"\\' and not (s[i] == "\\" and self.rest_is_blank(i + 1)):
                raise self.error(i, f"unexpected {s[i]!r} after {word!r}")
            j = i
            while j < n and s[j] in _BLANK:
                j += 1
            if j < n and s[j] == "=":
                raise self.error(j, f"space before '=': write {word}=value with no spaces")
            if not word.isidentifier():
                raise self.error(start, f"unexpected {word!r}; expected a name or key=value", i)
            tokens.append(("word", word, self.lineno, self.col(start), self.row,
                           self.span(start, i)))
            if self.module is None:
                self.module = word

    def value(self, key: str, key_pos: int, i: int, tokens: list) -> int:
        """Read the value starting at i; return the position after it."""
        s, n = self.s, self.n
        key_end = i - 1                     # the '='
        if i >= n or s[i] in _BLANK or s[i] == "#":
            hint = ""
            if i < n and s[i] in _BLANK and not self.rest_is_blank(i):
                hint = f"; write {key}=value with no spaces"
            raise self.error(key_pos, f"missing value for {key!r}{hint}", i - 1)
        if s[i] == '"':
            start, i, buf = i, i + 1, []
            while i < n:
                c = s[i]
                if c == "\\" and i + 1 < n and s[i + 1] in '"\\':
                    buf.append(s[i + 1])
                    i += 2
                elif c == '"':
                    break
                else:
                    buf.append(c)
                    i += 1
            else:
                raise self.error(start, "unterminated string (quoted values cannot "
                                        "span lines)", n)
            i += 1
            if i < n and s[i] not in _BLANK and s[i] != "#" and not (
                    s[i] == "\\" and self.rest_is_blank(i + 1)):
                raise self.error(i, "unexpected text after closing quote; "
                                    "quote the whole value")
            text, quoted = "".join(buf), True
        else:
            start, opened = i, []
            while i < n:
                c = s[i]
                if c in _BLANK and not opened:
                    break
                if c == "#" or (c == "\\" and not opened and self.rest_is_blank(i + 1)):
                    break
                if c == '"':
                    raise self.error(i, "quote inside an unquoted value; quote the whole value")
                if c == "(":
                    opened.append(i)
                elif c == ")":
                    if not opened:
                        raise self.error(i, "unbalanced ')'")
                    opened.pop()
                i += 1
            if opened:
                raise self.error(opened[-1], "unclosed '(' (values cannot span lines)")
            text, quoted = s[start:i], False
        tokens.append(("param", key, RawValue(text, self.lineno, self.col(start), quoted,
                                              self.lineno, self.col(key_pos), self.row,
                                              self.end_col(i), self.end_col(key_end))))
        return i


def parse_job(text: str, path: str = "<job>",
              env: Mapping[str, str] | None = None) -> list[Step]:
    """Parse job text into Steps (syntax only; modules are not looked up).

    env supplies $VAR values (default: os.environ).
    """
    env = os.environ if env is None else env
    steps: list[Step] = []
    tokens: list = []          # tokens of the module being read
    row, cont = 0, False
    for lineno, line in enumerate(text.splitlines(), 1):
        if not cont:
            content = line.lstrip(_BLANK)
            if not content or content.startswith("#"):
                continue
            if len(content) < len(line):        # indented: continues the module
                if not tokens:
                    col = len(line) - len(content) + 1
                    word = content.split(None, 1)[0]
                    raise JobError(path, lineno, col, None,
                                   "indented line with no module above it; a module "
                                   "starts at column 1", Span(lineno, col, col + len(word)))
                row += 1
            else:
                if tokens:
                    steps.append(_statement(tokens, path))
                tokens, row = [], 0
        colmap = endmap = None
        if "$" in line:
            endmap = []
            line, colmap = expand_vars(line, env, path, lineno, endmap)
        module = next((t[1] for t in tokens if t[0] == "word"), None)
        cont = _Line(line, lineno, path, module, colmap, row, endmap).scan(tokens)
    if tokens:
        steps.append(_statement(tokens, path))
    return steps


def _statement(tokens: list, path: str) -> Step:
    first = tokens[0]
    if first[0] != "word":
        rv = first[2]
        raise JobError(path, rv.key_line, rv.key_col, None,
                       "a statement must start with a module name", rv.key_span)
    step = Step(first[1], first[2], first[3], name_span=first[5])
    step.end_line = max(t[2] if t[0] == "word" else t[2].line for t in tokens)
    for tok in tokens[1:]:
        if tok[0] == "word":
            if step.action is None and not step.params:
                step.action, step.action_pos, step.action_span = tok[1], (tok[2], tok[3]), tok[5]
                continue
            hint, fix = "", None
            if tok[4] > 0:
                hint = (f" (indented lines continue {step.module!r} from line {step.line}; "
                        f"start a new module at column 1)")
            else:
                hint, fix = _word_hint(step.module, step.action, tok[1], tok[5],
                                       {t[1] for t in tokens if t[0] == "param"})
            raise JobError(path, tok[2], tok[3], step.module,
                           f"unexpected word {tok[1]!r}; parameters are written "
                           f"key=value{hint}", tok[5], fix)
        step.params.setdefault(tok[1], []).append(tok[2])
    return step


# ----------------------------------------------------------------------------
# building flows
# ----------------------------------------------------------------------------
def _word_hint(module: str, action: str | None, word: str, span: Span, given,
               cls: type[Module] | None = None) -> tuple[str, tuple[Span, str] | None]:
    """(' (did you mean names=MODEL?)', fix) for a bare word where key=value
    belongs, if the module (looked up in the registry unless given) knows and
    that key is not given already."""
    if cls is None:
        load_modules()
        cls = next((c for c in list_modules() if c.name == module), None)
    if cls is None or (cls.actions and action not in cls.actions):
        return "", None
    meant = cls.suggest_word(action if cls.actions else None, word)
    if meant is None or meant.partition("=")[0] in given:
        return "", None
    return f" (did you mean {meant}?)", (span, meant)


def build_flow(steps: list[Step], path: str = "<job>",
               modules: Mapping[str, type[Module]] | None = None,
               base_dir=None) -> Flow:
    """Configure a Flow from parsed steps.

    modules  name -> Module class; defaults to the global registry
    base_dir directory that relative path parameters are resolved against
    """
    if modules is None:
        load_modules()          # built-in modules and plugins
        modules = {cls.name: cls for cls in list_modules()}
    flow = Flow()
    for st in steps:
        cls = modules.get(st.module)
        if cls is None:
            close = difflib.get_close_matches(st.module, modules, n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise JobError(path, st.line, st.col, None, f"unknown module {st.module!r}{hint}",
                           st.name_span)
        _check_action(cls, st, path)
        declared = {p.name: p for p in cls.all_params()}
        for key, occ in st.params.items():
            p = declared.get(key)
            if len(occ) > 1 and p is not None and not p.multiple and p.table is None:
                first, again = occ[0], occ[1]
                raise JobError(path, again.key_line, again.key_col, st.module,
                               f"parameter {key!r} given twice (first at line "
                               f"{first.key_line}, col {first.key_col})", again.key_span)
        occurrences = {k: list(v) for k, v in st.params.items()}
        occurrences.update(_table_rows(st, declared, path))
        origin = Origin(path, st.line, st.col, occurrences, st.name_span, st.end_line)
        values = {}
        for k, occ in occurrences.items():
            p = declared.get(k)
            if p is not None and p.table is not None:
                values[k] = [rv.text if rv is not None else None for rv in occ]
            else:
                values[k] = occ[0].text if len(occ) == 1 else [x.text for x in occ]
        try:
            m = cls(st.action, base_dir=base_dir, **values)
        except ParamError as e:
            raise origin.error(st.module, e.msg, e) from None
        except WizError as e:
            msg = str(e)
            if msg.startswith(f"{st.module}: "):
                msg = msg[len(st.module) + 2:]
            raise origin.error(st.module, msg) from None
        m.origin = origin
        flow.add(m)
    return flow


def _table_rows(st: Step, declared: dict, path: str) -> dict[str, list[RawValue | None]]:
    """Table columns of one module, aligned by row: {column: [value or None per row]}.

    A row is a line of the module's block that has a value of any column of
    the table; it must have each column at most once and every required one.
    """
    tables: dict[str, list] = {}
    for p in declared.values():
        if p.table is not None:
            tables.setdefault(p.table, []).append(p)
    out: dict[str, list[RawValue | None]] = {}
    for table, cols in tables.items():
        by_row: dict[int, dict[str, RawValue]] = {}
        for p in cols:
            for rv in st.params.get(p.name, ()):
                row = by_row.setdefault(rv.row, {})
                if p.name in row:
                    first = row[p.name]
                    raise JobError(path, rv.key_line, rv.key_col, st.module,
                                   f"parameter {p.name!r} given twice in one row of table "
                                   f"{table!r} (first at col {first.key_col}); write one "
                                   f"row per line", rv.key_span)
                row[p.name] = rv
        if not by_row:
            continue
        names = ", ".join(p.name for p in cols)
        rows = [by_row[r] for r in sorted(by_row)]
        for row in rows:
            for p in cols:
                if p.required and p.name not in row:
                    first = min(row.values(), key=lambda rv: (rv.key_line, rv.key_col))
                    raise JobError(path, first.key_line, first.key_col, st.module,
                                   f"missing {p.name!r} in this row of table {table!r} "
                                   f"({names}; one row per line)", first.key_span)
        for p in cols:
            if any(p.name in row for row in rows):
                out[p.name] = [row.get(p.name) for row in rows]
    return out


def _check_action(cls: type[Module], st: Step, path: str) -> None:
    if not cls.actions:
        if st.action is not None:
            line, col = st.action_pos
            hint, fix = _word_hint(st.module, None, st.action, st.action_span, st.params, cls)
            raise JobError(path, line, col, st.module,
                           f"unexpected word {st.action!r}; parameters are written "
                           f"key=value{hint}", st.action_span, fix)
        return
    choices = ", ".join(cls.actions)
    if st.action is None:
        raise JobError(path, st.line, st.col, st.module,
                       f"missing action, expected one of {choices}", st.name_span)
    if st.action not in cls.actions:
        close = difflib.get_close_matches(st.action, cls.actions, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        line, col = st.action_pos
        raise JobError(path, line, col, st.module,
                       f"unknown action {st.action!r}{hint}; actions are: {choices}",
                       st.action_span)



def read_env_file(path) -> dict[str, str]:
    """Variables of a wiz.env file: one KEY=VALUE per line.

    Blank lines and lines starting with '#' are ignored. KEY is a variable name;
    VALUE is everything after the first '=', with surrounding blanks removed and
    taken literally (no quotes are removed, nothing is expanded). A malformed line
    is a JobError pointing into the file.
    """
    path = Path(path)
    try:
        text = path.read_text()
    except OSError as e:
        raise WizError(f"cannot read {path}: {e.strerror or e}") from None
    out: dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        content = line.strip(_BLANK)
        if not content or content.startswith("#"):
            continue
        col = len(line) - len(line.lstrip(_BLANK)) + 1
        key, sep, value = content.partition("=")
        if not sep:
            raise JobError(str(path), lineno, col, None,
                           f"expected KEY=VALUE, got {content!r}",
                           Span(lineno, col, col + len(content)))
        name = key.rstrip(_BLANK)
        if not name or name[0] not in _NAME_START or any(c not in _NAME_CHARS for c in name):
            raise JobError(str(path), lineno, col, None,
                           f"invalid variable name {name!r} (expected KEY=VALUE)",
                           Span(lineno, col, col + max(len(name), 1)))
        out[name] = value.strip(_BLANK)
    return out


def job_env(job_path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Variables for a job: those of wiz.env next to it (if any), overridden by
    environ (default: the process environment)."""
    environ = os.environ if environ is None else environ
    env_file = Path(job_path).resolve().parent / ENV_FILE
    file_vars = read_env_file(env_file) if env_file.is_file() else {}
    return {**file_vars, **environ}


def load_job(path, modules: Mapping[str, type[Module]] | None = None,
             environ: Mapping[str, str] | None = None) -> Flow:
    """Read, parse and configure a job file. Relative paths resolve against its directory.

    $VAR values come from environ (default: the process environment), falling
    back to a wiz.env file next to the job.
    """
    p = Path(path)
    try:
        text = p.read_text()
    except OSError as e:
        raise WizError(f"cannot read job file {p}: {e.strerror or e}") from None
    return build_flow(parse_job(text, str(path), job_env(p, environ)), str(path), modules,
                      base_dir=p.resolve().parent)

