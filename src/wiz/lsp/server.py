"""`wiz lsp`: the language server for job files (language id wizjob, *.job), over stdio.

A thin pygls layer over analysis.py and semantic.py: it converts positions (LSP
uses 0-based lines and UTF-16 code units) and result types, and debounces
diagnostics.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from lsprotocol import types as T
from pygls.lsp.server import LanguageServer
from pygls.uris import to_fs_path

from .. import __version__
from . import analysis, semantic

LANGUAGE_ID = "wizjob"
DEBOUNCE = 0.3          # seconds between the last change and diagnostics
TRIGGERS = ["=", ",", "$", "(", "{", "/", " ", ";"]

_KINDS = {
    "module": T.CompletionItemKind.Module, "action": T.CompletionItemKind.Method,
    "param": T.CompletionItemKind.Property, "value": T.CompletionItemKind.EnumMember,
    "attribute": T.CompletionItemKind.Field, "vector": T.CompletionItemKind.Variable,
    "function": T.CompletionItemKind.Function, "snippet": T.CompletionItemKind.Snippet,
    "file": T.CompletionItemKind.File, "folder": T.CompletionItemKind.Folder,
    "variable": T.CompletionItemKind.Constant,
}


def u16(text: str, index: int) -> int:
    """UTF-16 offset of a character index in a line."""
    return len(text[:index].encode("utf-16-le")) // 2


def from_u16(text: str, offset: int) -> int:
    """Character index of a UTF-16 offset in a line."""
    units = 0
    for i, c in enumerate(text):
        if units >= offset:
            return i
        units += 2 if ord(c) > 0xFFFF else 1
    return len(text)


class WizLanguageServer(LanguageServer):
    def __init__(self):
        super().__init__("wiz", __version__,
                         text_document_sync_kind=T.TextDocumentSyncKind.Incremental)
        self.pending: dict[str, asyncio.Task] = {}

    def document(self, uri: str) -> tuple[str, str, list[str]]:
        """(text, file system path, lines) of an open document."""
        doc = self.workspace.get_text_document(uri)
        path = to_fs_path(uri) or os.path.join(os.getcwd(), "untitled.job")
        return doc.source, path, doc.source.splitlines()

    def schedule(self, uri: str, delay: float = DEBOUNCE) -> None:
        task = self.pending.pop(uri, None)
        if task is not None:
            task.cancel()
        self.pending[uri] = asyncio.ensure_future(self._publish_later(uri, delay))

    async def _publish_later(self, uri: str, delay: float) -> None:
        await asyncio.sleep(delay)
        self.publish(uri)

    def publish(self, uri: str) -> None:
        text, path, lines = self.document(uri)
        diags = [to_diagnostic(d, lines) for d in analysis.diagnostics(text, path)]
        self.text_document_publish_diagnostics(
            T.PublishDiagnosticsParams(uri=uri, diagnostics=diags))


def _range(lines: list[str], line: int, start: int, end: int) -> T.Range:
    """LSP range from a 1-based line and 0-based character offsets."""
    text = lines[line - 1] if 0 < line <= len(lines) else ""
    return T.Range(T.Position(line - 1, u16(text, start)), T.Position(line - 1, u16(text, end)))


LEGEND = T.SemanticTokensLegend(token_types=list(semantic.LEGEND_TYPES),
                                token_modifiers=list(semantic.LEGEND_MODIFIERS))
_TYPE_INDEX = {t: i for i, t in enumerate(semantic.LEGEND_TYPES)}
_MOD_BIT = {m: 1 << i for i, m in enumerate(semantic.LEGEND_MODIFIERS)}


def encode(toks: list[semantic.SemTok], lines: list[str],
           within: T.Range | None = None) -> list[int]:
    """LSP's relative encoding of semantic tokens (UTF-16 columns); with within,
    only the tokens that overlap that range."""
    data: list[int] = []
    prev_line = prev_col = 0
    for t in toks:
        text = lines[t.line - 1] if 0 < t.line <= len(lines) else ""
        line, start, end = t.line - 1, u16(text, t.start), u16(text, t.end)
        if within is not None and not (
                (line, start) < (within.end.line, within.end.character)
                and (line, end) > (within.start.line, within.start.character)):
            continue
        col = start - prev_col if line == prev_line else start
        mods = 0
        for m in t.mods:
            mods |= _MOD_BIT[m]
        data += [line - prev_line, col, end - start, _TYPE_INDEX[t.type], mods]
        prev_line, prev_col = line, start
    return data


def to_diagnostic(d: analysis.Diag, lines: list[str]) -> T.Diagnostic:
    related = None
    if d.related:
        related = []
        for path, line, col, end, msg in d.related:
            try:
                rel_lines = Path(path).read_text().splitlines()
            except OSError:
                rel_lines = []
            related.append(T.DiagnosticRelatedInformation(
                T.Location(Path(path).resolve().as_uri(),
                           _range(rel_lines, line, col - 1, end - 1)), msg))
    return T.Diagnostic(
        range=_range(lines, d.line, d.col - 1, d.end_col - 1), message=d.message,
        severity=(T.DiagnosticSeverity.Warning if d.severity == "warning"
                  else T.DiagnosticSeverity.Error),
        source="wiz", related_information=related)


def code_actions(uri: str, diags: list[analysis.Diag], lines: list[str],
                 within: T.Range) -> list[T.CodeAction]:
    """Quick fixes of the diagnostics that touch the requested lines."""
    out = []
    for d in diags:
        if d.fix is None or not within.start.line <= d.line - 1 <= within.end.line:
            continue
        title, line, col, end_col, text = d.fix
        edit = T.TextEdit(_range(lines, line, col - 1, end_col - 1), text)
        out.append(T.CodeAction(title=title, kind=T.CodeActionKind.QuickFix,
                                diagnostics=[to_diagnostic(d, lines)], is_preferred=True,
                                edit=T.WorkspaceEdit(changes={uri: [edit]})))
    return out


def to_completion(item: analysis.Item, lines: list[str]) -> T.CompletionItem:
    return T.CompletionItem(
        label=item.label, kind=_KINDS.get(item.kind), detail=item.detail or None,
        documentation=(T.MarkupContent(T.MarkupKind.Markdown, item.doc) if item.doc else None),
        sort_text=item.sort or None, filter_text=item.filter,
        insert_text_format=(T.InsertTextFormat.Snippet if item.snippet
                            else T.InsertTextFormat.PlainText),
        text_edit=T.TextEdit(_range(lines, item.line, item.start, item.end), item.insert))


def create_server() -> WizLanguageServer:
    server = WizLanguageServer()

    @server.feature(T.TEXT_DOCUMENT_DID_OPEN)
    def did_open(ls: WizLanguageServer, params: T.DidOpenTextDocumentParams):
        ls.schedule(params.text_document.uri)

    @server.feature(T.TEXT_DOCUMENT_DID_CHANGE)
    def did_change(ls: WizLanguageServer, params: T.DidChangeTextDocumentParams):
        ls.schedule(params.text_document.uri)

    @server.feature(T.TEXT_DOCUMENT_DID_SAVE)
    def did_save(ls: WizLanguageServer, params: T.DidSaveTextDocumentParams):
        ls.schedule(params.text_document.uri)

    @server.feature(T.TEXT_DOCUMENT_DID_CLOSE)
    def did_close(ls: WizLanguageServer, params: T.DidCloseTextDocumentParams):
        uri = params.text_document.uri
        task = ls.pending.pop(uri, None)
        if task is not None:
            task.cancel()
        ls.text_document_publish_diagnostics(T.PublishDiagnosticsParams(uri=uri, diagnostics=[]))

    @server.feature(T.TEXT_DOCUMENT_COMPLETION, T.CompletionOptions(trigger_characters=TRIGGERS))
    def completion(ls: WizLanguageServer, params: T.CompletionParams):
        text, path, lines = ls.document(params.text_document.uri)
        pos = params.position
        line_text = lines[pos.line] if pos.line < len(lines) else ""
        col = from_u16(line_text, pos.character)
        items = analysis.complete(text, path, pos.line + 1, col)
        return T.CompletionList(is_incomplete=False,
                                items=[to_completion(i, lines) for i in items])

    @server.feature(T.TEXT_DOCUMENT_HOVER)
    def hover(ls: WizLanguageServer, params: T.HoverParams):
        text, path, lines = ls.document(params.text_document.uri)
        pos = params.position
        line_text = lines[pos.line] if pos.line < len(lines) else ""
        md = analysis.hover(text, path, pos.line + 1, from_u16(line_text, pos.character))
        if md is None:
            return None
        return T.Hover(contents=T.MarkupContent(T.MarkupKind.Markdown, md))

    @server.feature(T.TEXT_DOCUMENT_CODE_ACTION,
                    T.CodeActionOptions(code_action_kinds=[T.CodeActionKind.QuickFix]))
    def code_action(ls: WizLanguageServer, params: T.CodeActionParams):
        uri = params.text_document.uri
        text, path, lines = ls.document(uri)
        return code_actions(uri, analysis.diagnostics(text, path), lines, params.range)

    @server.feature(T.TEXT_DOCUMENT_SEMANTIC_TOKENS_FULL, LEGEND)
    def semantic_tokens_full(ls: WizLanguageServer, params: T.SemanticTokensParams):
        text, path, lines = ls.document(params.text_document.uri)
        return T.SemanticTokens(data=encode(semantic.tokens(text, path), lines))

    @server.feature(T.TEXT_DOCUMENT_SEMANTIC_TOKENS_RANGE, LEGEND)
    def semantic_tokens_range(ls: WizLanguageServer, params: T.SemanticTokensRangeParams):
        text, path, lines = ls.document(params.text_document.uri)
        return T.SemanticTokens(data=encode(semantic.tokens(text, path), lines, params.range))

    return server


def main() -> None:
    create_server().start_io()
