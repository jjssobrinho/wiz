# wiz for Neovim

A small Lua plugin for wiz job files (`*.job`): filetype detection, syntax
highlighting, and the wiz language server (`wiz lsp`) for diagnostics, hover
and completion. All language logic lives in the server; the plugin only wires
it up. Requires Neovim >= 0.11 and has no dependencies.

## Install

1. **wiz with the language server**, in a venv (main README, *Install*, steps
   1-5). Check it and note the path it prints:
   ```bash
   ~/.venvs/wiz/bin/wiz lsp --check
   ```
2. **Neovim >= 0.11** (`nvim --version`). Ubuntu 24.04's `apt` has 0.9, too old;
   install the current release instead, either with snap
   (`sudo snap install nvim --classic`) or from the release archive:
   ```bash
   curl -LO https://github.com/neovim/neovim/releases/latest/download/nvim-linux-x86_64.tar.gz
   sudo tar -C /opt -xzf nvim-linux-x86_64.tar.gz
   sudo ln -sf /opt/nvim-linux-x86_64/bin/nvim /usr/local/bin/nvim
   ```
3. **Load the plugin** with one of the two configurations below, giving `cmd`
   the full path from step 1. (The default `{ "wiz", "lsp" }` only works when
   `wiz` is on the `PATH` Neovim was started with.)
4. **Check**: open a `.job` file, then `:checkhealth vim.lsp` lists an active
   client `wiz`; `K` on a module name shows its help. From the repository root,
   `nvim --headless --clean -u editors/nvim/test/smoke.lua` runs the plugin's
   smoke test (see below).

### lazy.nvim

```lua
{
  dir = "~/projects/wiz/editors/nvim",
  name = "wiz",
  main = "wiz",
  ft = "wizjob",
  opts = { cmd = { vim.fn.expand("~/.venvs/wiz/bin/wiz"), "lsp" } },
}
```

### Plain runtimepath

In `init.lua`, before any `.job` file is opened:

```lua
vim.opt.rtp:append(vim.fn.expand("~/projects/wiz/editors/nvim"))
require("wiz").setup({ cmd = { vim.fn.expand("~/.venvs/wiz/bin/wiz"), "lsp" } })
```

## Options

| option         | default           | meaning                                                          |
|----------------|-------------------|------------------------------------------------------------------|
| `cmd`          | `{ "wiz", "lsp" }` | command that starts the server; `:WizRun` uses the same `wiz`   |
| `autocomplete` | `true`            | show the completion menu while typing (`vim.lsp.completion`); adds `menuone,noinsert` to the buffer's `completeopt` so the menu never overwrites what you type |
| `semantic_tokens` | `true`         | color names from the server (see below); `false` keeps only `syntax/wizjob.vim` |

The server is registered as `wiz` (`vim.lsp.config("wiz", ...)`), for the
`wizjob` filetype, with the root at the nearest `wiz.env` or `.git`. If the
executable is not found, setup reports it with `vim.notify` and does not start
the server. Check the client with `:checkhealth vim.lsp`.

## Semantic highlighting

Neovim applies the server's semantic tokens on top of `syntax/wizjob.vim`, which
stays the fallback while the server starts. `setup()` defines these defaults
with `default = true`, so a colorscheme (or your own `nvim_set_hl`) overrides
them:

| group                          | default        |
|--------------------------------|----------------|
| `@lsp.type.module.wizjob`      | `Statement`    |
| `@lsp.type.action.wizjob`      | `Keyword`      |
| `@lsp.type.parameter.wizjob`   | `Identifier`   |
| `@lsp.type.vector.wizjob`      | `Type` (`DiagnosticWarn`*) |
| `@lsp.type.attribute.wizjob`   | `Special`      |
| `@lsp.type.function.wizjob`    | `Function`     |
| `@lsp.type.macro.wizjob`       | `PreProc` (`Removed`*) |
| `@lsp.mod.dropped.wizjob`      | strikethrough  |
| `@lsp.mod.declaration.wizjob`  | bold           |
| `@lsp.mod.modification.wizjob` | italic         |

\* used instead when the colorscheme leaves `Type` / `PreProc` the color of plain
text, as Neovim's own default scheme does: vectors are then yellow and `$VARS`
pink. Checked again after every `:colorscheme`.

For example `vim.api.nvim_set_hl(0, "@lsp.type.vector.wizjob", { fg = "#4ec9b0" })`.
`:Inspect` shows the tokens under the cursor. The legend is in the main README
(*Editor support*).

## Commands

- `:WizDryRun`: save the buffer and run `wiz run --dry-run <file>` in a terminal split.
- `:WizRun`: save the buffer and run `wiz run <file>` in a terminal split.

Both run from the job file's directory.

## Keys

These are the Neovim 0.11 defaults. The plugin adds no mappings.

| key                   | action                                                  |
|-----------------------|---------------------------------------------------------|
| typing                | completion menu opens automatically at each new word, after `= , $ ( { / ; space`, and again after deleting a typo (`autocomplete`) |
| `<C-n>` / `<C-p>`     | next / previous completion item                         |
| `<C-y>`               | accept the completion (snippets expand; `<Tab>` jumps)  |
| `<C-e>`               | dismiss the menu                                        |
| `<C-x><C-o>`          | request completion manually                             |
| `K`                   | hover: module and parameter documentation               |
| `]d` / `[d`           | next / previous diagnostic                              |
| `<C-w>d`              | show the diagnostic under the cursor in a float         |
| `gra`                 | code action: apply the quick fix a diagnostic suggests  |
| `:lua vim.diagnostic.setloclist()` | all diagnostics of the buffer in the location list |

With `autocomplete`, wiz job buffers get `menuone,noinsert` added to
`completeopt`: the first item is highlighted but not inserted until `<C-y>`.

## Smoke test

`test/smoke.lua` starts Neovim headless with only this plugin, opens
`examples/marmousi_qc.job`, waits for the wiz client to attach, checks the
filetype, ftplugin settings and syntax groups at several positions, and requests
completion at an empty line (expects `in`), then types `ex` on an indented
continuation line and expects the menu to open with `expr=` while the typed `ex` stays,
and to open again after a typo is deleted. It then opens a small job reading
`tests/data/v01.wiz` and checks with `vim.inspect_pos()` that a vector name
carries `@lsp.type.vector.wizjob` and a `drop=` name `@lsp.mod.dropped.wizjob`;
finally it writes `traces compute TWICE=TRACE*2`, expects the "did you mean"
diagnostic and applies its quick fix with `vim.lsp.buf.code_action()`.
It exits non-zero on any failure.
From the repository root:

```sh
nvim --headless --clean -u editors/nvim/test/smoke.lua
WIZ=~/.venvs/wiz/bin/wiz nvim --headless --clean -u editors/nvim/test/smoke.lua
```

`WIZ` defaults to `~/.venvs/wiz/bin/wiz`, then `wiz` on `PATH`.

The syntax file mirrors `editors/vscode/syntaxes/wizjob.tmLanguage.json`; change
both together.
