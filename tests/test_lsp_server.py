"""`wiz lsp` end to end: a pygls client talking to the server over stdio."""
import asyncio
import sys

import pytest

pytest.importorskip("pygls")

from lsprotocol import types as T                       # noqa: E402
from pygls.lsp.client import LanguageClient              # noqa: E402

from wiz.lsp.semantic import LEGEND_MODIFIERS, LEGEND_TYPES   # noqa: E402
from wiz.lsp.server import from_u16, u16                 # noqa: E402

from test_io import make_wiz                             # noqa: E402

TIMEOUT = 20


def test_utf16_positions():
    line = 'list keys=fldr  # 𝄞 é x'
    i = line.index("x")
    assert u16(line, i) == i + 1                         # 𝄞 is two UTF-16 units
    assert from_u16(line, u16(line, i)) == i
    assert u16(line, line.index("é")) == line.index("é") + 1


async def _session(tmp_path):
    make_wiz(tmp_path / "a.wiz")
    job = tmp_path / "t.job"
    text = "in file=a.wiz\nsort keyz=fldr\n"
    job.write_text(text)
    uri = job.as_uri()

    client = LanguageClient("wiz-test", "1")
    published: asyncio.Queue = asyncio.Queue()

    @client.feature(T.TEXT_DOCUMENT_PUBLISH_DIAGNOSTICS)
    def on_diagnostics(params: T.PublishDiagnosticsParams):
        published.put_nowait(params)

    # "--stdio": what many editors pass (vscode-languageclient with TransportKind.stdio)
    await client.start_io(sys.executable, "-m", "wiz.cli", "lsp", "--stdio")
    try:
        result = await asyncio.wait_for(client.initialize_async(T.InitializeParams(
            capabilities=T.ClientCapabilities(), root_uri=tmp_path.as_uri())), TIMEOUT)
        assert result.server_info.name == "wiz"
        assert "=" in result.capabilities.completion_provider.trigger_characters
        client.initialized(T.InitializedParams())

        client.text_document_did_open(T.DidOpenTextDocumentParams(
            T.TextDocumentItem(uri=uri, language_id="wizjob", version=1, text=text)))
        diag = await asyncio.wait_for(published.get(), TIMEOUT)
        assert diag.uri == uri and len(diag.diagnostics) == 1
        d = diag.diagnostics[0]
        assert d.range == T.Range(T.Position(1, 5), T.Position(1, 9))   # "keyz"
        assert d.severity == T.DiagnosticSeverity.Error and d.source == "wiz"
        assert "unknown parameter 'keyz'" in d.message

        # two quick edits: one debounced publish, for the latest text
        for version, new in ((2, "in file=a.wiz\nsort keys=nop\n"),
                             (3, "in file=a.wiz\nsort keys=fldr\n")):
            client.text_document_did_change(T.DidChangeTextDocumentParams(
                T.VersionedTextDocumentIdentifier(uri=uri, version=version),
                [T.TextDocumentContentChangeWholeDocument(text=new)]))
        diag = await asyncio.wait_for(published.get(), TIMEOUT)
        assert list(diag.diagnostics) == []
        await asyncio.sleep(0.5)
        assert published.empty()

        comp = await asyncio.wait_for(client.text_document_completion_async(T.CompletionParams(
            T.TextDocumentIdentifier(uri), T.Position(1, len("sort keys=")))), TIMEOUT)
        items = {i.label: i for i in comp.items}
        assert {"fldr", "offset"} <= set(items)
        assert items["offset"].text_edit.range == T.Range(T.Position(1, 10), T.Position(1, 14))
        assert items["offset"].kind == T.CompletionItemKind.Field

        comp = await asyncio.wait_for(client.text_document_completion_async(T.CompletionParams(
            T.TextDocumentIdentifier(uri), T.Position(2, 0))), TIMEOUT)
        traces = next(i for i in comp.items if i.label == "traces compute")
        assert traces.insert_text_format == T.InsertTextFormat.Snippet
        assert traces.text_edit.new_text == "traces compute name=${1:PRIM} expr=${2:TRACE-MODEL}"

        hov = await asyncio.wait_for(client.text_document_hover_async(T.HoverParams(
            T.TextDocumentIdentifier(uri), T.Position(1, len("sort keys=fl")))), TIMEOUT)
        assert hov.contents.kind == T.MarkupKind.Markdown
        assert hov.contents.value.startswith("**fldr** — attribute · i32")

        sem = result.capabilities.semantic_tokens_provider
        assert sem.full and sem.range
        assert list(sem.legend.token_types) == list(LEGEND_TYPES)
        assert list(sem.legend.token_modifiers) == list(LEGEND_MODIFIERS)
        tokens = await asyncio.wait_for(client.text_document_semantic_tokens_full_async(
            T.SemanticTokensParams(T.TextDocumentIdentifier(uri))), TIMEOUT)
        # in (module, defaultLibrary), file (parameter), sort, keys, fldr (attribute)
        assert list(tokens.data) == [0, 0, 2, 0, 4, 0, 3, 4, 2, 0, 1, 0, 4, 0, 4,
                               0, 5, 4, 2, 0, 0, 5, 4, 4, 0]

        # a quick fix: traces compute PRIM=... -> name=PRIM expr=...
        assert list(result.capabilities.code_action_provider.code_action_kinds) == [
            T.CodeActionKind.QuickFix]
        fixme = "in file=a.wiz\ntraces compute PRIM=TRACE*2\n"
        client.text_document_did_change(T.DidChangeTextDocumentParams(
            T.VersionedTextDocumentIdentifier(uri=uri, version=4),
            [T.TextDocumentContentChangeWholeDocument(text=fixme)]))
        diag = await asyncio.wait_for(published.get(), TIMEOUT)
        assert "did you mean name=PRIM expr=TRACE*2?" in diag.diagnostics[0].message
        actions = await asyncio.wait_for(client.text_document_code_action_async(
            T.CodeActionParams(T.TextDocumentIdentifier(uri),
                               T.Range(T.Position(1, 0), T.Position(1, 0)),
                               T.CodeActionContext(diagnostics=list(diag.diagnostics)))), TIMEOUT)
        assert len(actions) == 1 and actions[0].kind == T.CodeActionKind.QuickFix
        assert actions[0].title == "Replace with: name=PRIM expr=TRACE*2"
        (edit,) = actions[0].edit.changes[uri]
        assert edit.range == T.Range(T.Position(1, 15), T.Position(1, 27))
        assert edit.new_text == "name=PRIM expr=TRACE*2"
        actions = await asyncio.wait_for(client.text_document_code_action_async(
            T.CodeActionParams(T.TextDocumentIdentifier(uri),
                               T.Range(T.Position(0, 0), T.Position(0, 0)),
                               T.CodeActionContext(diagnostics=[]))), TIMEOUT)
        assert not actions                       # nothing to fix on line 1

        client.text_document_did_close(T.DidCloseTextDocumentParams(
            T.TextDocumentIdentifier(uri)))
        diag = await asyncio.wait_for(published.get(), TIMEOUT)
        assert list(diag.diagnostics) == []
        await asyncio.wait_for(client.shutdown_async(None), TIMEOUT)
        client.exit(None)
        await asyncio.wait_for(client.stop(), TIMEOUT)
    except BaseException:
        client._server.kill()           # a failed check must not leave the server running
        raise


def test_server_session(tmp_path):
    asyncio.run(_session(tmp_path))


def test_cli_without_pygls(monkeypatch, capsys):
    from wiz.cli import main
    monkeypatch.setitem(sys.modules, "wiz.lsp.server", None)    # import fails
    assert main(["lsp"]) == 1
    err = capsys.readouterr().err
    assert f"{sys.executable} -m pip install 'pygls>=2.1,<3'" in err
    assert main(["lsp", "--check"]) == 1                # the check fails the same way


def test_cli_check(capsys):
    from wiz.cli import main
    assert main(["lsp", "--check"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("wiz lsp: ok (wiz ") and f"python {sys.executable}" in out
    assert "editors: " in out
