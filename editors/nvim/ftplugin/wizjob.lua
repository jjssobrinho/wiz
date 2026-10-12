if vim.b.did_ftplugin then
  return
end
vim.b.did_ftplugin = true

vim.bo.commentstring = "# %s"
vim.bo.comments = ":#"
vim.bo.expandtab = true

vim.b.undo_ftplugin = "setlocal commentstring< comments< expandtab<"
