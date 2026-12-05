-- Configuración del LSP y herramientas para Pseudocódigo EDA (Unizar)
-- Cambia esta ruta a donde hayas clonado el repo
local eda_root = vim.fn.expand("~/eda-judge")
local eda_lsp_script = eda_root .. "/eda_lsp.py"
local eda_judge_script = eda_root .. "/eda_judge.py"

vim.filetype.add({
  extension = {
    eda = "eda",
  },
})

vim.api.nvim_create_autocmd("FileType", {
  pattern = "eda",
  callback = function(args)
    local bufnr = args.buf
    vim.bo[bufnr].commentstring = "{ %s }"
    vim.bo[bufnr].tabstop = 4
    vim.bo[bufnr].shiftwidth = 4
    vim.bo[bufnr].expandtab = true

    -- Arrancar o reutilizar el servidor LSP de EDA
    vim.lsp.start({
      name = "eda_lsp",
      cmd = { "python3", eda_lsp_script },
      root_dir = eda_root,
    }, { bufnr = bufnr })

    -- Comando :EDACheck y atajo <leader>ec para corregir el ejercicio actual
    vim.api.nvim_buf_create_user_command(bufnr, "EDACheck", function()
      vim.cmd("silent! write")
      local file = vim.api.nvim_buf_get_name(bufnr)
      vim.cmd("botright 18split | terminal python3 " .. vim.fn.shellescape(eda_judge_script) .. " check " .. vim.fn.shellescape(file))
    end, { desc = "Corregir ejercicio EDA con eda_judge" })

    -- Comando :EDATrace y atajo <leader>et para ver la traza de punteros paso a paso
    vim.api.nvim_buf_create_user_command(bufnr, "EDATrace", function(cmd_opts)
      vim.cmd("silent! write")
      local file = vim.api.nvim_buf_get_name(bufnr)
      local test_num = (cmd_opts.args ~= "" and cmd_opts.args) or "1"
      vim.cmd("botright 20split | terminal python3 " .. vim.fn.shellescape(eda_judge_script) .. " trace " .. vim.fn.shellescape(file) .. " --test " .. test_num)
    end, { nargs = "?", desc = "Trazar punteros paso a paso en ejercicio EDA" })

    vim.keymap.set("n", "<leader>ec", "<cmd>EDACheck<cr>", { buffer = bufnr, desc = "EDA: Corregir ejercicio (check)" })
    vim.keymap.set("n", "<leader>et", "<cmd>EDATrace<cr>", { buffer = bufnr, desc = "EDA: Trazar punteros (trace)" })
  end,
})

return {}
