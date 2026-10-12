// How the wiz language server is started. No `vscode` import: the smoke test
// (smoke.ts) uses the same code as the extension.
import * as path from "path";

export const DEFAULT_COMMAND = ["wiz", "lsp"];

/** Expand ~, ${userHome} and ${workspaceFolder} in each word of the command. */
export function resolveCommand(cmd: unknown, home: string, workspaceFolder?: string): string[] {
  const words = Array.isArray(cmd) && cmd.length > 0 && cmd.every((w) => typeof w === "string")
    ? (cmd as string[]) : DEFAULT_COMMAND;
  return words.map((w) => {
    let out = w.replace(/\$\{userHome\}/g, home);
    if (workspaceFolder !== undefined) {
      out = out.replace(/\$\{workspaceFolder\}/g, workspaceFolder);
    }
    if (out === "~" || out.startsWith("~/")) {
      out = path.join(home, out.slice(1));
    }
    return out;
  });
}

/** The `wiz` executable (with any leading words) of a server command: the
 * command without its trailing "lsp". */
export function wizExecutable(cmd: string[]): string[] {
  return cmd.length > 1 && cmd[cmd.length - 1] === "lsp" ? cmd.slice(0, -1) : ["wiz"];
}

/** Quote a word for a POSIX shell (also fine for zsh); plain words stay as they are. */
export function shellQuote(word: string): string {
  return /^[A-Za-z0-9_@%+=:,./~-]+$/.test(word) ? word : `'${word.replace(/'/g, `'\\''`)}'`;
}
