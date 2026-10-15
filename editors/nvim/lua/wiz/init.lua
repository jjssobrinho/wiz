-- Neovim client for the wiz language server. All language logic lives in
-- `wiz lsp`; this module only wires it up.
local M = {}

M.defaults = {
  -- Command that starts the language server, e.g.
  -- { vim.fn.expand("~/.venvs/wiz/bin/wiz"), "lsp" }.
  cmd = { "wiz", "lsp" },
  -- Show the completion menu while typing (vim.lsp.completion autotrigger).
  autocomplete = true,
  -- Color names from the server (vectors, attributes, ...) on top of syntax/wizjob.vim.
  semantic_tokens = true,
}

-- Default colors of the server's semantic tokens; a colorscheme can override them.
-- fallback: linked instead when the scheme leaves `link` the color of plain text
-- (Neovim's own default scheme does so for Type and PreProc).
M.highlights = {
  ["@lsp.type.module.wizjob"] = { link = "Statement" },
  ["@lsp.type.action.wizjob"] = { link = "Keyword" },
  ["@lsp.type.parameter.wizjob"] = { link = "Identifier" },
  ["@lsp.type.vector.wizjob"] = { link = "Type", fallback = "DiagnosticWarn" },
  ["@lsp.type.attribute.wizjob"] = { link = "Special" },
  ["@lsp.type.function.wizjob"] = { link = "Function" },
  ["@lsp.type.macro.wizjob"] = { link = "PreProc", fallback = "Removed" },
  ["@lsp.mod.dropped.wizjob"] = { strikethrough = true },
  ["@lsp.mod.declaration.wizjob"] = { bold = true },
  ["@lsp.mod.modification.wizjob"] = { italic = true },
}

-- True if a highlight group shows as plain text: no color of its own, or Normal's.
local function plain(group)
  local fg = vim.api.nvim_get_hl(0, { name = group, link = false }).fg
  return fg == nil or fg == vim.api.nvim_get_hl(0, { name = "Normal", link = false }).fg
end

local function set_highlights()
  for name, hl in pairs(M.highlights) do
    local spec = { default = true }
    for k, v in pairs(hl) do
      if k ~= "fallback" then
        spec[k] = v
      end
    end
    if hl.fallback and plain(hl.link) then
      spec.link = hl.fallback
    end
    vim.api.nvim_set_hl(0, name, spec)
  end
end

local function notify_error(msg)
  vim.notify("wiz: " .. msg, vim.log.levels.ERROR)
end

-- The wiz command without the trailing "lsp", e.g. { "/path/wiz" } or
-- { "python", "-m", "wiz.cli" }; :WizRun uses the same executable as the server.
local function wiz_command(cmd)
  local base = vim.list_slice(cmd, 1, #cmd)
  if base[#base] == "lsp" then
    table.remove(base)
  end
  return base
end

local function check_executable(cmd)
  if vim.fn.executable(cmd[1]) == 1 then
    return true
  end
  notify_error(("executable not found: %s (set opts.cmd, e.g. "
    .. "{ vim.fn.expand(\"~/.venvs/wiz/bin/wiz\"), \"lsp\" })"):format(cmd[1]))
  return false
end

local function run(cmd, dry_run)
  local buf = vim.api.nvim_get_current_buf()
  local file = vim.api.nvim_buf_get_name(buf)
  if vim.bo[buf].filetype ~= "wizjob" or file == "" then
    notify_error("the current buffer is not a saved .job file")
    return
  end
  if not check_executable(cmd) then
    return
  end
  local ok, err = pcall(vim.cmd, "update")
  if not ok then
    notify_error("cannot save " .. file .. ": " .. tostring(err))
    return
  end
  local argv = vim.list_extend(vim.list_slice(cmd), { "run" })
  if dry_run then
    table.insert(argv, "--dry-run")
  end
  table.insert(argv, file)
  vim.cmd("botright new")
  vim.fn.jobstart(argv, { term = true, cwd = vim.fs.dirname(file) })
end

local function ask_completion(buf)
  vim.schedule(function()
    if vim.api.nvim_get_current_buf() == buf and vim.fn.mode() == "i"
        and vim.fn.pumvisible() == 0 then
      vim.lsp.completion.get()
    end
  end)
end

-- vim.lsp.completion's autotrigger only fires on a typed trigger character, so a
-- word started after autoindent (a continuation line) or at column 1 never asks.
-- Also ask when a name character starts a word; the open menu filters the rest.
-- A typo that matches nothing closes the menu, and deleting it asks nothing:
-- ask again when a deletion leaves the cursor after a name or a trigger character.
local function complete_on_word_start(buf)
  local group = vim.api.nvim_create_augroup("wiz.complete." .. buf, { clear = true })
  local last = { lnum = 0, len = 0 }   -- the cursor line before the last change
  local function remember()
    last.lnum, last.len = vim.fn.line("."), #vim.fn.getline(".")
  end
  vim.api.nvim_create_autocmd("InsertEnter", { group = group, buffer = buf, callback = remember })
  vim.api.nvim_create_autocmd("TextChangedI", {
    group = group,
    buffer = buf,
    callback = function()
      local lnum, line = vim.fn.line("."), vim.fn.getline(".")
      local deleted = lnum == last.lnum and #line < last.len
      remember()
      local col = vim.fn.col(".")
      if deleted and vim.fn.pumvisible() == 0
          and line:sub(col - 1, col - 1):match("[%w_=,%$%(%{/;]") then
        ask_completion(buf)
      end
    end,
  })
  vim.api.nvim_create_autocmd("InsertCharPre", {
    group = group,
    buffer = buf,
    callback = function()
      if vim.fn.pumvisible() == 1 or not vim.v.char:match("^[%w_]$") then
        return
      end
      local col = vim.fn.col(".")
      if vim.fn.getline("."):sub(col - 1, col - 1):match("[%w_]") then
        return
      end
      ask_completion(buf)
    end,
  })
end

-- With the default 'completeopt' (menu,popup) a menu that opens by itself
-- inserts its first item over what is being typed; keep the typed text instead.
local function complete_without_insert(buf)
  local flags = vim.split(vim.o.completeopt, ",", { trimempty = true })
  for _, flag in ipairs({ "menuone", "noinsert" }) do
    if not vim.list_contains(flags, flag) then
      table.insert(flags, flag)
    end
  end
  vim.bo[buf].completeopt = table.concat(flags, ",")
end

function M.setup(opts)
  if vim.fn.has("nvim-0.11") == 0 then
    notify_error("Neovim >= 0.11 is required")
    return
  end
  opts = vim.tbl_extend("force", M.defaults, opts or {})
  local cmd = vim.list_slice(opts.cmd)
  cmd[1] = vim.fs.normalize(cmd[1])
  local wiz = wiz_command(cmd)

  vim.api.nvim_create_user_command("WizRun", function() run(wiz, false) end,
    { desc = "Save and run the current wiz job" })
  vim.api.nvim_create_user_command("WizDryRun", function() run(wiz, true) end,
    { desc = "Save and dry-run the current wiz job" })

  if not check_executable(cmd) then
    return
  end

  vim.lsp.config("wiz", {
    cmd = cmd,
    filetypes = { "wizjob" },
    root_markers = { "wiz.env", ".git" },
    on_init = function(client)
      if not opts.semantic_tokens then
        client.server_capabilities.semanticTokensProvider = nil   -- before any buffer attaches
      end
    end,
  })
  vim.lsp.enable("wiz")

  local group = vim.api.nvim_create_augroup("wiz", { clear = true })
  set_highlights()
  -- :colorscheme clears highlights; put the defaults back (the scheme's own win)
  vim.api.nvim_create_autocmd("ColorScheme", { group = group, callback = set_highlights })
  if opts.autocomplete then
    vim.api.nvim_create_autocmd("LspAttach", {
      group = group,
      callback = function(args)
        local client = vim.lsp.get_client_by_id(args.data.client_id)
        if client and client.name == "wiz" then
          vim.lsp.completion.enable(true, client.id, args.buf, { autotrigger = true })
          complete_on_word_start(args.buf)
          complete_without_insert(args.buf)
        end
      end,
    })
  end
end

return M
