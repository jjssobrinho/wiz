// VS Code client for `wiz lsp`. All language logic lives in the Python server;
// this file starts it, shows its state, and adds Run / Dry run commands.
import * as os from "os";
import * as path from "path";
import * as vscode from "vscode";
import {
  LanguageClient, LanguageClientOptions, ServerOptions, State,
} from "vscode-languageclient/node";

import { resolveCommand, shellQuote, wizExecutable } from "./server";

let client: LanguageClient | undefined;
let status: vscode.StatusBarItem;
let output: vscode.LogOutputChannel;

function serverCommand(): string[] {
  const folder = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  const setting = vscode.workspace.getConfiguration("wiz").get<unknown>("serverCommand");
  return resolveCommand(setting, os.homedir(), folder);
}

function showState(text: string, tooltip: string): void {
  status.text = text;
  status.tooltip = tooltip;
  status.show();
}

async function startClient(): Promise<void> {
  const [command, ...args] = serverCommand();
  // No `transport`: with TransportKind.stdio the client appends "--stdio" to the
  // command line. Without it, an executable is spoken to over stdio as is, so the
  // server runs exactly as wiz.serverCommand says (and as the smoke test runs it).
  const serverOptions: ServerOptions = { command, args };
  const clientOptions: LanguageClientOptions = {
    documentSelector: [
      { scheme: "file", language: "wizjob" },
      { scheme: "untitled", language: "wizjob" },
    ],
    outputChannel: output,
    synchronize: { fileEvents: vscode.workspace.createFileSystemWatcher("**/wiz.env") },
  };
  client = new LanguageClient("wiz", "wiz language server", serverOptions, clientOptions);
  const shown = [command, ...args].join(" ");
  client.onDidChangeState((e) => {
    if (e.newState === State.Running) {
      showState("$(check) wiz", `wiz language server running (${shown})`);
    } else if (e.newState === State.Starting) {
      showState("$(sync~spin) wiz", `starting ${shown}`);
    } else {
      showState("$(error) wiz", `wiz language server stopped (${shown}); click for its output`);
    }
  });
  showState("$(sync~spin) wiz", `starting ${shown}`);
  try {
    await client.start();
  } catch (err) {
    showState("$(error) wiz", `could not start ${shown}`);
    const choice = await vscode.window.showErrorMessage(
      `wiz: could not start the language server with \`${shown}\`: ${err}. ` +
      `Install it with \`pip install 'wiz[lsp]'\` or set wiz.serverCommand to its full path ` +
      `(e.g. ~/.venvs/wiz/bin/wiz).`, "Open Settings", "Show Output");
    if (choice === "Open Settings") {
      await vscode.commands.executeCommand("workbench.action.openSettings", "wiz.serverCommand");
    } else if (choice === "Show Output") {
      output.show();
    }
  }
}

async function restartClient(): Promise<void> {
  const old = client;
  client = undefined;
  if (old !== undefined) {
    try {
      await old.stop();
    } catch {
      // a server that never started cannot be stopped; start a new one anyway
    }
  }
  await startClient();
}

async function runJob(dryRun: boolean): Promise<void> {
  const editor = vscode.window.activeTextEditor;
  if (editor === undefined || editor.document.languageId !== "wizjob") {
    vscode.window.showWarningMessage("wiz: open a job file (*.job) first.");
    return;
  }
  const doc = editor.document;
  if (doc.isUntitled) {
    vscode.window.showWarningMessage("wiz: save the job file first.");
    return;
  }
  if (doc.isDirty && !(await doc.save())) {
    return;
  }
  const folder = path.dirname(doc.uri.fsPath);
  const name = "wiz";
  let terminal = vscode.window.terminals.find((t) => t.name === name && t.exitStatus === undefined);
  if (terminal === undefined) {
    terminal = vscode.window.createTerminal({ name, cwd: folder });
  }
  const words = [...wizExecutable(serverCommand()), "run", ...(dryRun ? ["--dry-run"] : []),
                 path.basename(doc.uri.fsPath)];
  terminal.show(true);
  terminal.sendText(`cd ${shellQuote(folder)} && ${words.map(shellQuote).join(" ")}`);
}

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  output = vscode.window.createOutputChannel("wiz", { log: true });
  status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  status.command = "wiz.showOutput";
  context.subscriptions.push(
    output, status,
    vscode.commands.registerCommand("wiz.showOutput", () => output.show()),
    vscode.commands.registerCommand("wiz.dryRun", () => runJob(true)),
    vscode.commands.registerCommand("wiz.run", () => runJob(false)),
    vscode.commands.registerCommand("wiz.restartServer", restartClient),
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("wiz.serverCommand")) {
        void restartClient();
      }
    }),
  );
  await startClient();
}

export async function deactivate(): Promise<void> {
  if (client !== undefined) {
    await client.stop();
  }
}
