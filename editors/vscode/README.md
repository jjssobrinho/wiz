# wiz job files for VS Code

A thin VS Code extension for wiz job files (`*.job`, language id `wizjob`):

* syntax highlighting: comments, module names and actions, `key=`, quoted
  strings, numbers, `$VARS`, upper-case vector names, function calls
  (`list`, `range`, `vec`, `sqrt`, ...);
* diagnostics (with quick fixes, `Ctrl+.`), completion and hover from the wiz
  language server (`wiz lsp`):
  all language logic lives in the Python server, the extension only starts it;
* semantic highlighting from the server: vectors, attributes, where a name is
  created (`declaration`) or overwritten (`modification`), and dropped vectors
  struck through. The extension declares the custom token types (`module`,
  `action`, `vector`, `attribute`) and the `dropped` modifier, maps each type to
  the grammar's TextMate scopes so themes without semantic rules still color
  them, and turns `editor.semanticHighlighting.enabled` on for `[wizjob]` with
  the rules `"*.dropped:wizjob": { "strikethrough": true }` and
  `"*.modification:wizjob": { "italic": true }`. Until the server
  answers, the TextMate grammar colors the file. Customize with
  `editor.semanticTokenColorCustomizations`, e.g. `"vector:wizjob": "#4ec9b0"`;
* commands **wiz: Dry run job** (`Ctrl+Alt+D` in a job file) and **wiz: Run job**
  (also in the editor title bar and context menu) that run
  `wiz run [--dry-run] <file>` in an integrated terminal from the job's folder;
  **wiz: Restart language server**;
* a status bar item showing the server state (starting, running, stopped);
  click it for the server's output.

## Install

1. **wiz with the language server**, in a venv (main README, *Install*, steps
   1-5). Check it and note the path it prints:
   ```bash
   ~/.venvs/wiz/bin/wiz lsp --check
   ```
2. **Node.js >= 18** to build the extension (packaging uses `@vscode/vsce` 2.32,
   the last release that runs on Node 18). On Ubuntu 24.04 the system packages
   are recent enough: `sudo apt install nodejs npm` (`node --version`).
3. **Build and install** the extension:
   ```bash
   cd ~/projects/wiz/editors/vscode
   npm install
   npm run package                 # -> wiz-vscode-0.1.0.vsix
   code --install-extension wiz-vscode-0.1.0.vsix
   ```
4. **Point it at wiz.** VS Code started from a desktop menu does not see the
   venv, so give the full path in your user settings (`Ctrl+,`, then the
   `{}` icon for `settings.json`):
   ```json
   "wiz.serverCommand": ["~/.venvs/wiz/bin/wiz", "lsp"]
   ```
5. **Check**: open a `.job` file. The status bar shows `wiz` with a check mark
   when the server runs (a spinner while it starts, an error icon if it stopped:
   click it for the server's output). Hover over a module name to see its help.

After changing wiz itself nothing needs reinstalling (editable install); run
**wiz: Restart language server**. Rebuild the `.vsix` only when
`editors/vscode` changes.

## Settings

| setting | default | |
|---|---|---|
| `wiz.serverCommand` | `["wiz", "lsp"]` | command that starts the server; the Run commands use the same `wiz` (without the trailing `lsp`) |
| `wiz.trace.server` | `off` | log LSP messages to the "wiz" output channel (`messages`, `verbose`) |

VS Code finds `wiz` on the `PATH` it was started with. If wiz lives in a virtual
environment VS Code does not see (the usual case when it is not activated in the
shell that launched VS Code), give the full path:

```json
"wiz.serverCommand": ["~/.venvs/wiz/bin/wiz", "lsp"]
```

`~`, `${userHome}` and `${workspaceFolder}` are expanded. Changing the setting
restarts the server. If the server cannot start, an error offers to open this
setting.

## WSL (Remote - WSL)

The server must run where the job files and datasets are, i.e. inside WSL:

* open the folder with **WSL: Open Folder in WSL** (or `code .` from a WSL shell);
* install the extension *in WSL*: from a WSL shell run
  `code --install-extension wiz-vscode-0.1.0.vsix`, or in the Extensions view
  pick **Install in WSL: ...** for an extension installed locally;
* `wiz.serverCommand` is a Linux path (e.g. `~/.venvs/wiz/bin/wiz`); set it in
  the **Remote [WSL]** settings tab so it does not apply to Windows windows;
* the Run commands open a terminal in WSL, in the job's folder.

## Smoke test

Without CI or a VS Code window, check that the server starts the way the
extension starts it, publishes a diagnostic and answers a completion:

```bash
npm run smoke                                   # `wiz lsp` from PATH
npm run smoke -- --server ~/.venvs/wiz/bin/wiz  # a given wiz
WIZ_SERVER_COMMAND='["python", "-m", "wiz.cli", "lsp"]' npm run smoke
```

It prints `PASS`/`FAIL` per check and exits 1 on failure. It speaks LSP through
`vscode-languageserver-protocol`, the protocol layer under
`vscode-languageclient` (which itself only runs inside VS Code).

## Other editors

Any LSP client can run `wiz lsp` over stdio. Neovim with
[nvim-lspconfig](https://github.com/neovim/nvim-lspconfig):

```lua
vim.filetype.add({ extension = { job = "wizjob" } })

local configs = require("lspconfig.configs")
if not configs.wiz then
  configs.wiz = {
    default_config = {
      cmd = { vim.fn.expand("~/.venvs/wiz/bin/wiz"), "lsp" },
      filetypes = { "wizjob" },
      root_dir = function(fname) return vim.fs.dirname(fname) end,
      single_file_support = true,
    },
  }
end
require("lspconfig").wiz.setup({})
```

See also the main README, *Editor support*, for a plain `vim.lsp.start` and a
Helix configuration.

## Development

`npm run typecheck` (tsc), `npm run build` (esbuild bundles `src/` into `dist/`).
`src/server.ts` holds the command handling shared by the extension and the smoke
test; `src/extension.ts` is the VS Code side.
