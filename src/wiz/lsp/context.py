"""Where the cursor is in a job file, worked out without ever raising.

The job parser (wiz.job) stops at the first error, which is useless on the line
being typed. This scanner follows the same grammar loosely: a module starts at
column 1, indented lines continue it, values are bare (balanced parentheses) or
quoted, '#' starts a comment, a trailing '\\' continues the line. Positions are
1-based lines and 0-based character offsets within a line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

_BLANK = " \t"
NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789")


@dataclass
class Tok:
    """A word or a key=value on one line (character offsets, end exclusive)."""
    kind: str                   # "word" | "param"
    line: int
    start: int
    end: int
    text: str = ""              # word text, or the key
    value_start: int = -1       # param: offset of the value (of its opening quote)
    value: str = ""             # param: the value as written (quotes included)
    quoted: bool = False

    @property
    def key_end(self) -> int:
        return self.value_start - 1     # the '='


@dataclass
class Context:
    """What the cursor is on.

    kind     "module" (line start or the module word), "action", "key", "value",
             "comment" or "none"
    prefix   text from the start of the token to the cursor (for a value: inside
             the quotes)
    start    offset where the replaced text starts (for a value: after the quote)
    """
    kind: str
    line: int
    col: int
    block_start: int | None = None      # line of the module the cursor is in
    block_end: int | None = None
    module: str | None = None
    action: str | None = None
    token: Tok | None = None
    prefix: str = ""
    start: int = 0
    end: int = 0                        # end of the token under the cursor
    keys_in_block: list[tuple[int, str]] = field(default_factory=list)  # (line, key)
    params: list[Tok] = field(default_factory=list)     # every key=value of the block
    word_end: int = 0                   # end of the name characters after the cursor

    @property
    def key(self) -> str | None:
        return self.token.text if self.token is not None and self.token.kind == "param" else None

    def keys_on_line(self) -> set[str]:
        return {k for ln, k in self.keys_in_block if ln == self.line}


def code_part(line: str) -> str:
    """The line without its comment ('#' outside quotes)."""
    quoted = False
    for i, c in enumerate(line):
        if c == '"' and (i == 0 or line[i - 1] != "\\"):
            quoted = not quoted
        elif c == "#" and not quoted:
            return line[:i]
    return line


def continues(line: str) -> bool:
    """True if a line ends with a continuation backslash."""
    return code_part(line).rstrip(_BLANK).endswith("\\")


def blocks(lines: list[str]) -> list[tuple[int, int]]:
    """(first, last) 1-based lines of each module's block, comment and blank lines
    at its end excluded."""
    out: list[list[int]] = []
    cont = False
    for n, line in enumerate(lines, 1):
        code = code_part(line).strip(_BLANK)
        if not code:
            continue
        if not cont and line[:1] not in _BLANK:
            out.append([n, n])
        elif out:
            out[-1][1] = n
        cont = continues(line)
    return [(a, b) for a, b in out]


def tokenize(line: str, lineno: int) -> list[Tok]:
    """Words and key=value tokens of one line; never raises."""
    s, n, i = line, len(line), 0
    toks: list[Tok] = []
    quoted = False
    while i < n:
        while i < n and s[i] in _BLANK:
            i += 1
        if i >= n or s[i] == "#":
            break
        start = i
        while i < n and s[i] not in _BLANK and s[i] not in '="#':
            i += 1
        word = s[start:i]
        if i < n and s[i] == "=":
            i += 1
            vstart = i
            if i < n and s[i] == '"':
                i += 1
                while i < n and not (s[i] == '"' and s[i - 1] != "\\"):
                    i += 1
                i = min(i + 1, n)
                quoted = True
            else:
                depth = 0
                while i < n:
                    c = s[i]
                    if (c in _BLANK and depth == 0) or c == "#":
                        break
                    depth += (c == "(") - (c == ")")
                    i += 1
                quoted = False
            toks.append(Tok("param", lineno, start, i, word, vstart, s[vstart:i], quoted))
        else:
            if i < n and s[i] == '"':           # stray quote: skip to the next blank
                while i < n and s[i] not in _BLANK:
                    i += 1
            if word:
                toks.append(Tok("word", lineno, start, i, word))
            elif i == start:
                i += 1
    return toks


def _is_comment_at(line: str, col: int) -> bool:
    return len(code_part(line)) < col and "#" in line[:col]


def context_at(lines: list[str], line: int, col: int) -> Context:
    """The cursor context at 1-based line, 0-based character col."""
    text = lines[line - 1] if 0 < line <= len(lines) else ""
    col = min(col, len(text))
    ctx = _context_at(lines, text, line, col)
    ctx.word_end = word_around(text, col)[1]
    if ctx.kind == "value":
        ctx.word_end = min(ctx.word_end, ctx.end)
    return ctx


def _context_at(lines: list[str], text: str, line: int, col: int) -> Context:

    if _is_comment_at(text, col):
        return Context("comment", line, col)
    start = _block_start(lines, line)
    ctx = Context("none", line, col, block_start=start)
    if start is None:
        ctx.kind = "module" if not text[:col].strip(_BLANK) or text[:1] not in _BLANK else "none"
        if ctx.kind == "module":
            _word_at(ctx, text, col)
        return ctx

    end = start
    toks: list[Tok] = []
    for n in range(start, len(lines) + 1):
        ln = lines[n - 1]
        if n > start and n > line and ln[:1] not in _BLANK and code_part(ln).strip(_BLANK) \
                and not continues(lines[n - 2]):
            break
        if code_part(ln).strip(_BLANK):
            end = n
        toks += tokenize(ln, n)
    ctx.block_end = end
    words = []
    for t in toks:
        if t.kind != "word":
            break
        words.append(t)
    if words:
        ctx.module = words[0].text
    if len(words) > 1:
        ctx.action = words[1].text
    ctx.keys_in_block = [(t.line, t.text) for t in toks if t.kind == "param"]
    ctx.params = [t for t in toks if t.kind == "param"]


    here = next((t for t in toks if t.line == line and t.start <= col <= t.end), None)
    before = [t for t in toks if (t.line, t.end) < (line, col + 1) and t is not here]
    if here is not None and here.kind == "param" and col >= here.value_start:
        ctx.kind, ctx.token = "value", here
        vs = here.value_start + (1 if here.quoted else 0)
        ctx.start = min(vs, col)
        ctx.prefix = text[ctx.start:col]
        ctx.end = here.end - (1 if here.quoted and here.value.endswith('"')
                              and len(here.value) > 1 else 0)
        ctx.keys_in_block = [(ln, k) for ln, k in ctx.keys_in_block
                             if not (ln == line and k == here.text)] + [(line, here.text)]
        return ctx
    if here is not None:
        ctx.token, ctx.start, ctx.end = here, here.start, (
            here.key_end if here.kind == "param" else here.end)
        ctx.prefix = text[here.start:col]
        ctx.keys_in_block = [(ln, k) for ln, k in ctx.keys_in_block
                             if not (ln == line and k == here.text and here.kind == "param")]
        if words and here is words[0]:
            ctx.kind = "module"
        elif len(words) > 1 and here is words[1]:
            ctx.kind = "action"
        else:
            ctx.kind = "key"
        return ctx
    ctx.start = ctx.end = col
    if line == start and not before:
        ctx.kind = "module"
    elif len(words) == 1 and before and before[-1] is words[0] and not any(
            t.kind == "param" for t in before):
        ctx.kind = "action"
    else:
        ctx.kind = "key"
    return ctx


def _word_at(ctx: Context, text: str, col: int) -> None:
    a = col
    while a > 0 and text[a - 1] in NAME_CHARS:
        a -= 1
    b = col
    while b < len(text) and text[b] in NAME_CHARS:
        b += 1
    ctx.start, ctx.end, ctx.prefix = a, b, text[a:col]


def _block_start(lines: list[str], line: int) -> int | None:
    """First line of the module the cursor line belongs to (None: a new module).

    A line at column 1 starts a module (unless the line above continues); an
    indented, blank or comment line belongs to the module above it.
    """
    text = lines[line - 1] if 0 < line <= len(lines) else ""
    prev_cont = line > 1 and continues(lines[line - 2])
    if text[:1] not in _BLANK and not prev_cont:
        return line if code_part(text).strip(_BLANK) else None
    if not text[:1] and not prev_cont:
        return None                     # an empty line: a new module may start here
    for n in range(line - 1, 0, -1):
        ln = lines[n - 1]
        if not code_part(ln).strip(_BLANK):
            continue
        if ln[:1] not in _BLANK and not (n > 1 and continues(lines[n - 2])):
            return n
    return None


def word_around(text: str, col: int) -> tuple[int, int]:
    """[start, end) of the name characters around col."""
    a = col
    while a > 0 and text[a - 1] in NAME_CHARS:
        a -= 1
    b = col
    while b < len(text) and text[b] in NAME_CHARS:
        b += 1
    return a, b
