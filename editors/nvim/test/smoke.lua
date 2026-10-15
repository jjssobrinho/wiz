-- Headless smoke test for the Neovim plugin: opens examples/marmousi_qc.job,
-- waits for the wiz language server, and checks filetype, syntax groups, one
-- completion and the semantic tokens of a small job. Exits non-zero on failure.
--
--   nvim --headless --clean -u editors/nvim/test/smoke.lua            # from the repo root
--   WIZ=~/.venvs/wiz/bin/wiz nvim --headless --clean -u editors/nvim/test/smoke.lua
local TIMEOUT_MS = 15000

local plugin = vim.fs.dirname(vim.fs.dirname(vim.fn.fnamemodify(debug.getinfo(1, "S").source:sub(2), ":p")))
local repo = vim.fs.dirname(vim.fs.dirname(plugin))
local wiz = vim.fs.normalize(os.getenv("WIZ") or "~/.venvs/wiz/bin/wiz")
if vim.fn.executable(wiz) == 0 then
  wiz = "wiz"
end

vim.opt.rtp:prepend(plugin)
vim.cmd("filetype plugin on")
vim.cmd("syntax on")
vim.o.showmode = false -- no "-- INSERT --" or "match 1 of 8" in the output
vim.opt.shortmess:append("c")

local failures = 0
local function check(ok, what, detail)
  io.stdout:write(("%s  %s%s\n"):format(ok and "PASS" or "FAIL", what,
    (ok or not detail) and "" or (": " .. detail)))
  if not ok then
    failures = failures + 1
  end
end

local function finish()
  io.stdout:write(failures == 0 and "ok\n" or ("%d failure(s)\n"):format(failures))
  vim.cmd(failures == 0 and "qall!" or "cquit! 1")
end

-- Syntax group (and the highlight group it links to) at the first occurrence of
-- `needle` on line `lnum`, `offset` characters into it.
local function syntax_at(lnum, needle, offset)
  local line = vim.fn.getline(lnum)
  local col = line:find(needle, 1, true)
  if not col then
    return "<" .. needle .. " not on line " .. lnum .. ">", ""
  end
  local id = vim.fn.synID(lnum, col + (offset or 0), 1)
  local name = vim.fn.synIDattr(id, "name")
  return name, name ~= "" and vim.api.nvim_get_hl(0, { name = name, link = true }).link or ""
end

local function line_of(pattern)
  for i, l in ipairs(vim.api.nvim_buf_get_lines(0, 0, -1, false)) do
    if l:match(pattern) then
      return i
    end
  end
  return 0
end

local semantic_tokens

local function menu_words()
  local words = {}
  if vim.fn.pumvisible() == 1 then
    for _, item in ipairs(vim.fn.complete_info({ "items" }).items or {}) do
      table.insert(words, item.word)
    end
  end
  return words
end

-- Poll `cond` on a timer (keys typed with nvim_input need the event loop), then
-- call `next(ok)`.
local function wait_for(cond, next)
  local deadline = vim.uv.now() + TIMEOUT_MS
  local function poll()
    if cond() then
      return next(true)
    end
    if vim.uv.now() >= deadline then
      return next(false)
    end
    vim.defer_fn(poll, 50)
  end
  vim.defer_fn(poll, 50)
end

-- Typing a word on an indented continuation line (no trigger character typed:
-- autoindent put the blanks there) opens the menu with the module's keys. The
-- keys go through the real event loop (vim.wait does not consume typeahead), so
-- this polls on a timer. Then a typo closes the menu and deleting it opens the
-- menu again; then it calls done.
local function autocomplete_indented(buf, done)
  local cleanup
  local n = vim.api.nvim_buf_line_count(buf)
  vim.api.nvim_buf_set_lines(buf, n, n, false, { "attributes add name=x", "        " })
  vim.api.nvim_win_set_cursor(0, { n + 2, 8 })
  vim.api.nvim_input("Aex")
  local deadline = vim.uv.now() + TIMEOUT_MS
  local function poll()
    local words = {}
    for _, item in ipairs(vim.fn.complete_info({ "items" }).items or {}) do
      table.insert(words, item.word)
    end
    if (vim.fn.pumvisible() == 0 or #words == 0) and vim.uv.now() < deadline then
      return vim.defer_fn(poll, 50)
    end
    check(vim.list_contains(words, "expr="), "typing on an indented line opens completion with expr=",
      table.concat(words, ", "))
    local typed = vim.fn.getline(n + 2)
    check(typed == "        ex", "the menu does not insert its first item over the typed text", typed)
    -- a typo closes the menu (nothing matches); deleting it opens the menu again
    vim.api.nvim_input("q")
    wait_for(function() return vim.fn.pumvisible() == 0 end, function()
      vim.api.nvim_input("<BS>")
      wait_for(function() return vim.list_contains(menu_words(), "expr=") end, function(ok)
        check(ok, "deleting a typo opens the menu again", table.concat(menu_words(), ", "))
        cleanup()
      end)
    end)
  end
  cleanup = function()
    vim.api.nvim_input("<C-e><Esc>")
    vim.defer_fn(function()
      vim.api.nvim_buf_set_lines(buf, n, -1, false, {})
      vim.bo[buf].modified = false
      local ok, err = xpcall(done, debug.traceback)
      if not ok then
        check(false, "smoke test raised", err)
        finish()
      end
    end, 50)
  end
  vim.defer_fn(poll, 50)
end

local function main()
  io.stdout:write(("nvim %s, server: %s lsp\n"):format(tostring(vim.version()), wiz))
  require("wiz").setup({ cmd = { wiz, "lsp" } })
  vim.cmd.edit(vim.fn.fnameescape(repo .. "/examples/marmousi_qc.job"))
  local buf = vim.api.nvim_get_current_buf()

  check(vim.bo.filetype == "wizjob", "filetype is wizjob", vim.bo.filetype)
  check(vim.bo.commentstring == "# %s" and vim.bo.expandtab, "ftplugin settings",
    vim.bo.commentstring)

  local l_in, l_attr = line_of("^in%s"), line_of("^attributes%s")
  local l_expr, l_qc = line_of("^%s+expr="), line_of("^qcamp%s")
  local cases = {
    { 1, "#", 0, "wizjobComment", "Comment" },
    { l_in, "in", 0, "wizjobModule", "Statement" },
    { l_in, "file=", 0, "wizjobKey", "Identifier" },
    { l_in, "$WIZ_TEST_SU", 0, "wizjobVariable", "PreProc" },
    { l_in, "range(", 0, "wizjobFunction", "Function" },
    { l_in, "1, ", 0, "wizjobNumber", "Number" },
    { l_attr, "add", 0, "wizjobAction", "Statement" },
    { l_expr, "\"1000", 0, "wizjobString", "String" },
    { l_expr, "1000", 0, "wizjobNumber", "Number" },
    { l_expr, "sqrt", 0, "wizjobFunction", "Function" },
    { l_qc, "from=", 0, "wizjobKey", "Identifier" },
    { l_qc, "50", 0, "wizjobNumber", "Number" },
  }
  for _, c in ipairs(cases) do
    local name, linked = syntax_at(c[1], c[2], c[3])
    check(name == c[4] and linked == c[5], ("syntax %q on line %d is %s -> %s"):format(c[2], c[1], c[4], c[5]),
      name .. " -> " .. linked)
  end
  -- vector names: no example line has one, so check on a scratch line
  vim.api.nvim_buf_set_lines(buf, -1, -1, false, { "traces compute name=ENV expr=\"abs(DATA)\"" })
  local last = vim.api.nvim_buf_line_count(buf)
  local name, linked = syntax_at(last, "DATA", 0)
  check(name == "wizjobVector" and linked == "Type", "syntax vector name is wizjobVector -> Type",
    name .. " -> " .. linked)
  vim.api.nvim_buf_set_lines(buf, last - 1, last, false, {})

  local client
  vim.wait(TIMEOUT_MS, function()
    client = vim.lsp.get_clients({ bufnr = buf, name = "wiz" })[1]
    return client ~= nil and client.initialized
  end, 50)
  check(client ~= nil, "wiz client attached")
  if not client then
    return finish()
  end

  local empty = line_of("^$")
  check(empty > 0, "example has an empty line")
  local resp = client:request_sync("textDocument/completion", {
    textDocument = vim.lsp.util.make_text_document_params(buf),
    position = { line = empty - 1, character = 0 },
  }, TIMEOUT_MS, buf)
  local result = resp and resp.result or {}
  local items = result.items or result
  local labels = {}
  for _, item in ipairs(items) do
    table.insert(labels, item.label)
  end
  check(vim.list_contains(labels, "in"), "completion at an empty line offers \"in\"",
    resp and resp.err and vim.inspect(resp.err) or table.concat(labels, ", "))

  local completion = false
  for _, au in ipairs(vim.api.nvim_get_autocmds({ group = "wiz", event = "LspAttach" })) do
    completion = completion or au.callback ~= nil
  end
  check(completion, "autocomplete LspAttach hook installed")
  check(vim.fn.exists(":WizRun") == 2 and vim.fn.exists(":WizDryRun") == 2, ":WizRun and :WizDryRun exist")

  autocomplete_indented(buf, function()
    semantic_tokens()
    finish()
  end)
end

-- Semantic tokens need a job that validates: read the (read-only) test fixture
-- tests/data/v01.wiz from a job in a temporary directory.
semantic_tokens = function()
  local dir = vim.fn.tempname()
  vim.fn.mkdir(dir, "p")
  local job = dir .. "/semantic.job"
  vim.fn.writefile({
    "in file=" .. repo .. "/tests/data/v01.wiz",
    "traces compute name=ENV expr=\"abs(TRACE)\"",
    "sort keys=fldr drop=ENV",
  }, job)
  vim.cmd.edit(vim.fn.fnameescape(job))
  local buf = vim.api.nvim_get_current_buf()
  local col = vim.fn.getline(2):find("TRACE", 1, true) - 1

  local function groups(row, c)
    local out = {}
    for _, t in ipairs(vim.inspect_pos(buf, row, c).semantic_tokens) do
      table.insert(out, t.opts.hl_group)
    end
    return out
  end
  local found = {}
  vim.wait(TIMEOUT_MS, function()
    found = groups(1, col)
    return #found > 0
  end, 50)
  check(vim.list_contains(found, "@lsp.type.vector.wizjob"),
    "semantic token: TRACE in the expression is @lsp.type.vector.wizjob", table.concat(found, ", "))
  local drop = groups(2, vim.fn.getline(3):find("ENV", 1, true) - 1)
  check(vim.list_contains(drop, "@lsp.mod.dropped.wizjob"),
    "semantic token: ENV in drop= carries @lsp.mod.dropped.wizjob", table.concat(drop, ", "))
  -- vectors must stand out: Neovim's default scheme gives Type the color of plain
  -- text, so the plugin falls back; a scheme that colors Type keeps it
  local function vector_link()
    return vim.api.nvim_get_hl(0, { name = "@lsp.type.vector.wizjob", link = true }).link
  end
  local function fg(group)
    return vim.api.nvim_get_hl(0, { name = group, link = false }).fg
  end
  check(vector_link() == "DiagnosticWarn" and fg("@lsp.type.vector.wizjob") ~= fg("Normal"),
    "default scheme: vectors fall back to DiagnosticWarn, not plain text", vector_link())
  check(vim.api.nvim_get_hl(0, { name = "@lsp.type.macro.wizjob", link = true }).link == "Removed",
    "default scheme: $VARS fall back to Removed")
  vim.cmd.colorscheme("desert")
  check(vector_link() == "Type", "a scheme that colors Type keeps vectors on Type", vector_link())
  vim.cmd.colorscheme("default")
  check(vector_link() == "DiagnosticWarn", "back to the default scheme: the fallback again",
    vector_link())

  -- a slip the server can fix: the diagnostic says what was meant, the code action applies it
  vim.api.nvim_buf_set_lines(buf, 3, 3, false, { "traces compute TWICE=TRACE*2" })
  local hint = ""
  vim.wait(TIMEOUT_MS, function()
    for _, d in ipairs(vim.diagnostic.get(buf, { lnum = 3 })) do
      hint = d.message
    end
    return hint:find("did you mean", 1, true) ~= nil
  end, 50)
  check(hint:find("did you mean name=TWICE expr=TRACE*2?", 1, true) ~= nil,
    "the diagnostic says what was meant", hint)
  vim.api.nvim_win_set_cursor(0, { 4, 16 })
  vim.lsp.buf.code_action({ apply = true })
  vim.wait(TIMEOUT_MS, function()
    return vim.fn.getline(4) ~= "traces compute TWICE=TRACE*2"
  end, 50)
  check(vim.fn.getline(4) == "traces compute name=TWICE expr=TRACE*2",
    "the code action applies the quick fix", vim.fn.getline(4))
  vim.bo[buf].modified = false
  vim.fn.delete(dir, "rf")
end

vim.api.nvim_create_autocmd("VimEnter", {
  once = true,
  nested = true, -- so :edit fires BufRead/FileType (filetype, syntax, LSP)
  callback = function()
    local ok, err = xpcall(main, debug.traceback)
    if not ok then
      check(false, "smoke test raised", err)
      finish()
    end
  end,
})
