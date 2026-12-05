# eda-judge

Compilador, intérprete de punteros y corrector automático para el **pseudocódigo de EDA** (Estructuras de Datos y Algoritmos, Unizar).

Incluye:

- **`eda_judge.py`**: CLI que compila tu `.eda`, lo ejecuta sobre un heap virtual con casos de prueba, audita la memoria (fugas, `disponer` olvidados, punteros sin cerrar a `nil`…) y te puntúa.
- **`eda_lsp.py`**: servidor LSP con diagnósticos en tiempo real, autocompletado y documentación al pasar el cursor (pensado para Neovim, sirve para cualquier editor con LSP).
- **`coleccion_100_ejercicios/`**: 100 ejercicios propios en 5 bloques (listas/pilas/colas, árboles binarios, ABB/AVL, árboles n-arios y bosques, tries/montículos). El corrector usa los solucionarios como oráculo.

## Requisitos

Python 3.8 o superior. No necesita dependencias externas.

## Uso

```bash
git clone https://github.com/dex-sys/eda-judge.git
cd eda-judge

./eda_judge.py list                 # lista los 100 ejercicios
./eda_judge.py list --bloque 2      # solo un bloque (1..5)
./eda_judge.py init 7 -o ej7.eda    # genera una plantilla con el enunciado
./eda_judge.py check ej7.eda        # compila y corrige (detecta el ejercicio solo, o usa --ej N)
./eda_judge.py trace ej7.eda --test 3   # traza los punteros paso a paso en un test
```

En la sintaxis puedes usar `^` en lugar de `↑`, `!=` en lugar de `≠`, y `<=` / `>=`.

## Neovim

Copia `nvim/eda.lua` a `~/.config/nvim/lua/plugins/eda.lua` (o donde cargues tu configuración) y ajusta `eda_root` a la ruta del repo. Te da:

- LSP para los ficheros `.eda`
- `:EDACheck` / `<leader>ec` para corregir el ejercicio actual
- `:EDATrace [n]` / `<leader>et` para trazar el test `n`

## Aviso

Es una herramienta de estudio no oficial. Los ejercicios y la semántica del pseudocódigo siguen el material de la asignatura, pero el corrector puede equivocarse.
