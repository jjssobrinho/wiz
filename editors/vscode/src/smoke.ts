// CI-free smoke test: start the wiz language server the way the extension does
// (same command resolution), speak LSP to it over stdio, and check one
// diagnostic, one completion and the semantic tokens.
//
//   npm run smoke                                  # uses `wiz lsp` from PATH
//   npm run smoke -- --server ~/.venvs/wiz/bin/wiz  # or a given wiz
//   WIZ_SERVER_COMMAND='["python", "-m", "wiz.cli", "lsp"]' npm run smoke
import { spawn } from "child_process";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { pathToFileURL } from "url";
import {
  CompletionItem, CompletionList, CompletionRequest, createProtocolConnection,
  DidOpenTextDocumentNotification, ExitNotification, InitializedNotification,
  InitializeRequest, InsertTextFormat, PublishDiagnosticsNotification,
  PublishDiagnosticsParams, SemanticTokensRequest, ShutdownRequest, StreamMessageReader,
  StreamMessageWriter,
} from "vscode-languageserver-protocol/node";

import { DEFAULT_COMMAND, resolveCommand } from "./server";

const TIMEOUT_MS = 15000;

function commandFromArgs(): string[] {
  const i = process.argv.indexOf("--server");
  if (i >= 0 && process.argv[i + 1]) {
    return resolveCommand([process.argv[i + 1], "lsp"], os.homedir());
  }
  if (process.env.WIZ_SERVER_COMMAND) {
    return resolveCommand(JSON.parse(process.env.WIZ_SERVER_COMMAND), os.homedir());
  }
  return resolveCommand(DEFAULT_COMMAND, os.homedir());
}

function withTimeout<T>(p: Promise<T>, what: string): Promise<T> {
  return Promise.race([p, new Promise<T>((_, reject) =>
    setTimeout(() => reject(new Error(`timed out after ${TIMEOUT_MS} ms waiting for ${what}`)),
               TIMEOUT_MS))]);
}

let failures = 0;
function check(ok: boolean, what: string, detail = ""): void {
  console.log(`${ok ? "PASS" : "FAIL"}  ${what}${ok || !detail ? "" : `: ${detail}`}`);
  if (!ok) failures++;
}

async function main(): Promise<void> {
  const cmd = commandFromArgs();
  console.log(`server: ${cmd.join(" ")}`);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "wiz-smoke-"));
  const job = path.join(dir, "smoke.job");
  const text = "in file=missing.wiz\nsort keyz=fldr\n";
  fs.writeFileSync(job, text);
  const uri = pathToFileURL(job).toString();

  const proc = spawn(cmd[0], cmd.slice(1), { cwd: dir, stdio: ["pipe", "pipe", "pipe"] });
  let stderr = "";
  proc.stderr.on("data", (d) => { stderr += d; });
  const spawned = new Promise<never>((_, reject) => {
    proc.on("error", (e) => reject(new Error(`cannot start ${cmd.join(" ")}: ${e.message}`)));
    proc.on("exit", (code) => reject(new Error(`server exited (${code}): ${stderr.trim()}`)));
  });
  spawned.catch(() => undefined);

  const conn = createProtocolConnection(new StreamMessageReader(proc.stdout),
                                        new StreamMessageWriter(proc.stdin));
  const diagnostics = new Promise<PublishDiagnosticsParams>((resolve) =>
    conn.onNotification(PublishDiagnosticsNotification.type, (p) => {
      if (p.uri === uri) resolve(p);
    }));
  conn.listen();
  try {
    const init = await withTimeout(Promise.race([spawned, conn.sendRequest(
      InitializeRequest.type,
      { processId: process.pid, rootUri: pathToFileURL(dir).toString(), capabilities: {} })]),
      "initialize");
    check(init.serverInfo?.name === "wiz", "initialize", JSON.stringify(init.serverInfo));
    await conn.sendNotification(InitializedNotification.type, {});
    await conn.sendNotification(DidOpenTextDocumentNotification.type,
      { textDocument: { uri, languageId: "wizjob", version: 1, text } });

    const diag = await withTimeout(Promise.race([spawned, diagnostics]), "diagnostics");
    // the job also names a missing input file, so `in` gets an error too
    const keyz = diag.diagnostics.find((d) => d.range.start.line === 1);
    check(keyz !== undefined && keyz.severity === 1 && keyz.range.end.line === 1 &&
          keyz.range.start.character === 5 && keyz.range.end.character === 9 &&
          (typeof keyz.message === "string" ? keyz.message : keyz.message.value)
            .includes("unknown parameter 'keyz'"),
          "error diagnostic on 'keyz' (line 2, columns 6-9)", JSON.stringify(diag.diagnostics));

    const result = await withTimeout(Promise.race([spawned, conn.sendRequest(
      CompletionRequest.type,
      { textDocument: { uri }, position: { line: 2, character: 0 } })]), "completion");
    const items: CompletionItem[] = Array.isArray(result) ? result
      : (result as CompletionList | null)?.items ?? [];
    const labels = items.map((i) => i.label);
    const traces = items.find((i) => i.label === "traces compute");
    check(labels.includes("in") && traces !== undefined &&
          traces.insertTextFormat === InsertTextFormat.Snippet,
          "completion at a new line offers modules as snippets", labels.join(", "));

    const legend = init.capabilities.semanticTokensProvider?.legend;
    const tokens = await withTimeout(Promise.race([spawned, conn.sendRequest(
      SemanticTokensRequest.type, { textDocument: { uri } })]), "semantic tokens");
    // the first token: `in` at line 1, column 1 (a builtin module)
    const [line, col, len, type, mods] = tokens?.data.slice(0, 5) ?? [];
    const modifiers = (legend?.tokenModifiers ?? []).filter((_, i) => (mods ?? 0) & (1 << i));
    check(line === 0 && col === 0 && len === 2 && legend?.tokenTypes[type] === "module" &&
          modifiers.includes("defaultLibrary"),
          "semantic tokens: 'in' is a builtin module", JSON.stringify(tokens?.data.slice(0, 10)));

    await withTimeout(conn.sendRequest(ShutdownRequest.type), "shutdown");
    await conn.sendNotification(ExitNotification.type);
  } catch (e) {
    check(false, "session", (e as Error).message);
    proc.kill();
  } finally {
    conn.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  }
  console.log(failures ? `smoke test FAILED (${failures})` : "smoke test passed");
  process.exit(failures ? 1 : 0);
}

void main();
