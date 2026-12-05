#!/usr/bin/env python3
"""Servidor LSP (Language Server Protocol) para Pseudocódigo EDA (Unizar) en Neovim.

Proporciona en tiempo real (mientras escribes):
- Diagnósticos instantáneos de errores de sintaxis, variables no declaradas, olvido de '^'/'↑',
  uso de '=' en lugar de ':=', trampa de examen 'and' vs 'andthen', campos inexistentes, etc.
- Autocompletado inteligente de palabras reservadas, primitivas, variables y campos de registros tras '^.' / '↑.'.
- Documentación emergente (Hover con 'K' en Neovim) para tipos, variables y primitivas de EDA.
"""

import json
import re
import sys
from typing import Any, Dict, List, Optional

from corrector_eda.analyzer import BUILTIN_FUNCS, AnalysisResult, analyze_source
from corrector_eda.lexer import KEYWORDS


KEYWORD_DOCS: Dict[str, str] = {
    "andthen": "**`andthen`** (Y lógico con cortocircuito)\n\nEvalúa el operando derecho **solo si** el izquierdo es `verdad`. Imprescindible en EDA antes de desreferenciar un puntero:\n```eda\nmientrasQue (act != nil) andthen (act^.dato < x) hacer\n```",
    "orelse": "**`orelse`** (O lógico con cortocircuito)\n\nEvalúa el operando derecho **solo si** el izquierdo es `falso`:\n```eda\nsi (act = nil) orelse (act^.dato > x) entonces\n```",
    "and": "**`and`** (Y lógico SIN cortocircuito)\n\n⚠️ **¡Cuidado en el examen!** En EDA, `and` evalúa **ambos operandos**. Si el operando derecho usa `^` / `↑` (ej. `p^.dato`), usa **`andthen`** en su lugar.",
    "or": "**`or`** (O lógico SIN cortocircuito)\n\n⚠️ **¡Cuidado en el examen!** En EDA, `or` evalúa **ambos operandos**. Si el operando derecho usa `^` / `↑`, usa **`orelse`** en su lugar.",
    "nuevoDato": "**`nuevoDato(p)`**\n\nReserva un nuevo nodo en memoria dinámica (Heap) y hace que el puntero `p` apunte a él.\n- Recuerda inicializar todos sus campos (`p^.dato`, `p^.sig`).\n- Si creas un nodo centinela temporal al inicio, libéralo al final con `disponer(cent)`.",
    "disponer": "**`disponer(p)`**\n\nLibera la memoria del nodo apuntado por `p`.\n- ⚠️ **Regla Salvar antes de Romper**: Guarda `sig := act^.sig` **antes** de hacer `disponer(act)`.",
    "ent": "**Modo `ent`** (Entrada / Paso por valor)\n\nEl parámetro es de solo lectura para el llamador.",
    "sal": "**Modo `sal`** (Salida)\n\nDebes asignarle un valor en **todos** los caminos de ejecución (¡incluido el caso base `nil`!).",
    "e/s": "**Modo `e/s`** (Entrada / Salida — Paso por referencia)\n\nCualquier cambio sobre el parámetro modifica directamente la variable o el campo `^.sig` / `^.izq` del llamador.",
}


class EDALanguageServer:
    def __init__(self) -> None:
        self.documents: Dict[str, str] = {}
        self.analysis_cache: Dict[str, AnalysisResult] = {}

    def send_message(self, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        sys.stdout.buffer.write(header + body)
        sys.stdout.buffer.flush()

    def send_response(self, req_id: Any, result: Any) -> None:
        self.send_message({"jsonrpc": "2.0", "id": req_id, "result": result})

    def send_notification(self, method: str, params: Dict[str, Any]) -> None:
        self.send_message({"jsonrpc": "2.0", "method": method, "params": params})

    def validate_and_publish(self, uri: str, text: str) -> None:
        self.documents[uri] = text
        res = analyze_source(text)
        self.analysis_cache[uri] = res

        lsp_diags = []
        for d in res.diagnostics:
            lsp_diags.append(
                {
                    "range": {
                        "start": {"line": max(0, d.line - 1), "character": max(0, d.col - 1)},
                        "end": {"line": max(0, d.line - 1), "character": max(0, d.end_col - 1)},
                    },
                    "severity": d.severity,
                    "code": d.code,
                    "source": "eda-lsp",
                    "message": d.message,
                }
            )

        self.send_notification(
            "textDocument/publishDiagnostics",
            {"uri": uri, "diagnostics": lsp_diags},
        )

    def handle_hover(self, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        line_idx = pos["line"]
        col_idx = pos["character"]

        text = self.documents.get(uri, "")
        lines = text.splitlines()
        if line_idx < 0 or line_idx >= len(lines):
            return None
        line_str = lines[line_idx]

        # Extraer palabra bajo el cursor
        word = self._word_at(line_str, col_idx)
        if not word:
            return None

        if word in KEYWORD_DOCS:
            return {"contents": {"kind": "markdown", "value": KEYWORD_DOCS[word]}}

        if word in BUILTIN_FUNCS:
            arity, doc = BUILTIN_FUNCS[word]
            return {
                "contents": {
                    "kind": "markdown",
                    "value": f"**Primitiva EDA `{word}`** ({arity} arg.)\n\n{doc}",
                }
            }

        analysis = self.analysis_cache.get(uri)
        if analysis and word in analysis.symbols:
            sym = analysis.symbols[word]
            md = [f"**`{sym.name}`** — *{sym.mode or sym.kind}* (`{sym.type_str}`)"]
            if sym.fields:
                fields_md = "\n".join(f"- `{fn}`: `{ft}`" for fn, ft in sym.fields)
                md.append(f"\n**Campos del nodo/registro:**\n{fields_md}")
            return {"contents": {"kind": "markdown", "value": "\n".join(md)}}

        return None

    def handle_completion(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        uri = params["textDocument"]["uri"]
        pos = params["position"]
        line_idx = pos["line"]
        col_idx = pos["character"]

        text = self.documents.get(uri, "")
        lines = text.splitlines()
        prefix_line = lines[line_idx][:col_idx] if 0 <= line_idx < len(lines) else ""
        analysis = self.analysis_cache.get(uri) or analyze_source(text)

        items: List[Dict[str, Any]] = []

        # 1. Si acaba de escribir `.` (ej. `act^.` o `act↑.` o `L.`), sugerir los campos del registro
        m_dot = re.search(r"([A-Za-z_áéíóúÁÉÍÓÚñÑ0-9]+)(?:\^|↑)?\.\s*([A-Za-z_0-9]*)$", prefix_line)
        if m_dot:
            var_name = m_dot.group(1)
            rec_name = analysis.var_to_record.get(var_name, "")
            field_list = analysis.record_fields.get(rec_name, [])
            if not field_list:
                # Si es una cadena como `act^.sig^.`, unir todos los campos de registros conocidos
                seen_f = set()
                for fl in analysis.record_fields.values():
                    for fn, ft in fl:
                        if fn not in seen_f:
                            seen_f.add(fn)
                            field_list.append((fn, ft))
            for fn, ft in field_list:
                items.append(
                    {
                        "label": fn,
                        "kind": 5,  # Field
                        "detail": f"campo: {ft}",
                        "insertText": fn,
                    }
                )
            return items

        # 2. Variables, parámetros, tipos y subprogramas declarados en el archivo
        for name, sym in analysis.symbols.items():
            kind_code = 6 if sym.kind in ("var", "param") else (3 if sym.kind == "subprogram" else 22)
            items.append(
                {
                    "label": name,
                    "kind": kind_code,
                    "detail": f"{sym.mode} ({sym.type_str})" if sym.mode else sym.type_str,
                    "insertText": name,
                }
            )

        # 3. Primitivas predefinidas (nuevoDato, disponer, long, ...)
        for bname, (_, bdoc) in BUILTIN_FUNCS.items():
            items.append(
                {
                    "label": bname,
                    "kind": 3,  # Function
                    "detail": "Primitiva EDA",
                    "documentation": bdoc,
                    "insertText": bname,
                }
            )

        # 4. Palabras reservadas de EDA
        for kw in sorted(set(KEYWORDS.keys())):
            items.append(
                {
                    "label": kw,
                    "kind": 14,  # Keyword
                    "detail": "Palabra reservada EDA",
                    "insertText": kw,
                }
            )

        return items

    @staticmethod
    def _word_at(line: str, col: int) -> str:
        if not line:
            return ""
        col = min(col, len(line) - 1)
        if col < 0:
            return ""
        start = col
        while start > 0 and (line[start - 1].isalnum() or line[start - 1] in "_/"):
            start -= 1
        end = col
        while end < len(line) and (line[end].isalnum() or line[end] in "_/"):
            end += 1
        return line[start:end]

    def run(self) -> None:
        while True:
            headers: Dict[str, str] = {}
            while True:
                line = sys.stdin.buffer.readline()
                if not line:
                    return
                line_str = line.decode("ascii", errors="ignore").strip()
                if not line_str:
                    break
                if ":" in line_str:
                    k, v = line_str.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_length = int(headers.get("content-length", 0))
            if content_length <= 0:
                continue
            body_bytes = sys.stdin.buffer.read(content_length)
            if not body_bytes:
                return

            msg = json.loads(body_bytes.decode("utf-8"))
            method = msg.get("method")
            req_id = msg.get("id")
            params = msg.get("params", {})

            if method == "initialize":
                self.send_response(
                    req_id,
                    {
                        "capabilities": {
                            "textDocumentSync": 1,  # Full document sync
                            "hoverProvider": True,
                            "completionProvider": {
                                "resolveProvider": False,
                                "triggerCharacters": [".", "^", "↑"],
                            },
                        },
                        "serverInfo": {"name": "eda_lsp", "version": "1.0.0"},
                    },
                )
            elif method == "initialized":
                pass
            elif method == "textDocument/didOpen":
                td = params.get("textDocument", {})
                self.validate_and_publish(td.get("uri", ""), td.get("text", ""))
            elif method == "textDocument/didChange":
                td = params.get("textDocument", {})
                changes = params.get("contentChanges", [])
                if changes:
                    self.validate_and_publish(td.get("uri", ""), changes[-1].get("text", ""))
            elif method == "textDocument/didSave":
                td = params.get("textDocument", {})
                uri = td.get("uri", "")
                if "text" in params:
                    self.validate_and_publish(uri, params["text"])
                elif uri in self.documents:
                    self.validate_and_publish(uri, self.documents[uri])
            elif method == "textDocument/hover":
                self.send_response(req_id, self.handle_hover(params))
            elif method == "textDocument/completion":
                self.send_response(req_id, self.handle_completion(params))
            elif method == "shutdown":
                self.send_response(req_id, None)
            elif method == "exit":
                return
            elif req_id is not None:
                self.send_response(req_id, None)


if __name__ == "__main__":
    EDALanguageServer().run()
