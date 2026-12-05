"""Analizador léxico (Lexer) para el pseudocódigo oficial de EDA (Unizar).

Soporta tanto los símbolos Unicode oficiales de las hojas de la asignatura
(↑, ≠, ≤, ≥) como los atajos de teclado habituales (^, !=, /=, <>, <=, >=).
"""

from dataclasses import dataclass
from typing import List, Optional


class EDASyntaxError(Exception):
    """Error léxico o sintáctico con ubicación exacta en el código fuente."""

    def __init__(self, message: str, line: int = 1, col: int = 1, source_line: str = ""):
        super().__init__(message)
        self.message = message
        self.line = line
        self.col = col
        self.source_line = source_line

    def format_diagnostic(self) -> str:
        out = [f"❌ ERROR DE SINTAXIS (Línea {self.line}, Columna {self.col}): {self.message}"]
        if self.source_line:
            out.append(f"    {self.line:4d} | {self.source_line}")
            pointer_pad = " " * (max(0, self.col - 1))
            out.append(f"         | {pointer_pad}^")
        return "\n".join(out)


@dataclass
class Token:
    type: str
    value: str
    line: int
    col: int

    def __repr__(self) -> str:
        return f"Token({self.type}, {self.value!r}, L{self.line}:C{self.col})"


KEYWORDS = {
    # Bloques declarativos
    "constantes": "KW_CONSTANTES",
    "constante": "KW_CONSTANTES",
    "tipos": "KW_TIPOS",
    "tipo": "KW_TIPOS",
    "variables": "KW_VARIABLES",
    "variable": "KW_VARIABLES",
    "registro": "KW_REGISTRO",
    "freg": "KW_FREG",
    "vector": "KW_VECTOR",
    "de": "KW_DE",
    # Subprogramas y modos
    "procedimiento": "KW_PROCEDIMIENTO",
    "funcion": "KW_FUNCION",
    "función": "KW_FUNCION",
    "devuelve": "KW_DEVUELVE",
    "principio": "KW_PRINCIPIO",
    "fin": "KW_FIN",
    "ent": "KW_ENT",
    "sal": "KW_SAL",
    # Control de flujo
    "si": "KW_SI",
    "entonces": "KW_ENTONCES",
    "sino": "KW_SINO",
    "sino_si": "KW_SINO_SI",
    "fsi": "KW_FSI",
    "mientrasQue": "KW_MIENTRAS",
    "mientrasque": "KW_MIENTRAS",
    "mientras": "KW_MIENTRAS",
    "hacer": "KW_HACER",
    "fmq": "KW_FMQ",
    "para": "KW_PARA",
    "hasta": "KW_HASTA",
    "descendiendo": "KW_DESCENDIENDO",
    "fpara": "KW_FPARA",
    "repetir": "KW_REPETIR",
    "que": "KW_QUE",
    "seleccion": "KW_SELECCION",
    "selección": "KW_SELECCION",
    "otrosCasos": "KW_OTROS_CASOS",
    "otroscasos": "KW_OTROS_CASOS",
    "fseleccion": "KW_FSELECCION",
    "fselección": "KW_FSELECCION",
    # Literales booleanos y puntero nulo
    "verdad": "KW_VERDAD",
    "falso": "KW_FALSO",
    "nil": "KW_NIL",
    "NIL": "KW_NIL",
    "nulo": "KW_NIL",
    # Operadores lógicos y aritméticos con nombre
    "and": "KW_AND",
    "or": "KW_OR",
    "not": "KW_NOT",
    "andthen": "KW_ANDTHEN",
    "and_then": "KW_ANDTHEN",
    "orelse": "KW_ORELSE",
    "or_else": "KW_ORELSE",
    "div": "KW_DIV",
    "mod": "KW_MOD",
    # Módulos (por si el usuario escribe un módulo completo)
    "modulo": "KW_MODULO",
    "módulo": "KW_MODULO",
    "implementacion": "KW_IMPLEMENTACION",
    "implementación": "KW_IMPLEMENTACION",
    "exporta": "KW_EXPORTA",
    "importa": "KW_IMPORTA",
}


def tokenize(source: str) -> List[Token]:
    """Convierte código fuente en pseudocódigo EDA en una lista de Tokens."""
    lines = source.splitlines()
    tokens: List[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    def get_line_str(ln: int) -> str:
        if 1 <= ln <= len(lines):
            return lines[ln - 1]
        return ""

    while i < n:
        ch = source[i]

        # Espacios y saltos de línea
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # Comentarios oficiales entre llaves { ... } (soportando anidamiento)
        if ch == "{":
            start_line, start_col = line, col
            depth = 1
            i += 1
            col += 1
            while i < n and depth > 0:
                if source[i] == "{":
                    depth += 1
                elif source[i] == "}":
                    depth -= 1
                if source[i] == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                i += 1
            if depth > 0:
                raise EDASyntaxError(
                    "Comentario '{' abierto pero nunca cerrado con '}'.",
                    start_line,
                    start_col,
                    get_line_str(start_line),
                )
            continue

        # Comentarios de una línea opcionales (//)
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                i += 1
            continue

        # Modo de parámetro especial: e/s (o E/S)
        if source[i : i + 3].lower() == "e/s" and (
            i + 3 == n or not (source[i + 3].isalnum() or source[i + 3] == "_")
        ):
            tokens.append(Token("KW_ES", "e/s", line, col))
            i += 3
            col += 3
            continue

        # Símbolos de 2 caracteres
        two = source[i : i + 2]
        if two == ":=":
            tokens.append(Token("ASSIGN", ":=", line, col))
            i += 2
            col += 2
            continue
        if two == "..":
            tokens.append(Token("DOTDOT", "..", line, col))
            i += 2
            col += 2
            continue
        if two in ("!=", "/=", "<>"):
            tokens.append(Token("NEQ", "≠", line, col))
            i += 2
            col += 2
            continue
        if two == "<=":
            tokens.append(Token("LE", "≤", line, col))
            i += 2
            col += 2
            continue
        if two == ">=":
            tokens.append(Token("GE", "≥", line, col))
            i += 2
            col += 2
            continue
        if two == "->":
            tokens.append(Token("ARROW", "↑", line, col))
            i += 2
            col += 2
            continue

        # Símbolos Unicode y de 1 carácter
        if ch in ("↑", "^"):
            tokens.append(Token("ARROW", "↑", line, col))
            i += 1
            col += 1
            continue
        if ch == "≠":
            tokens.append(Token("NEQ", "≠", line, col))
            i += 1
            col += 1
            continue
        if ch == "≤":
            tokens.append(Token("LE", "≤", line, col))
            i += 1
            col += 1
            continue
        if ch == "≥":
            tokens.append(Token("GE", "≥", line, col))
            i += 1
            col += 1
            continue
        if ch == "<":
            tokens.append(Token("LT", "<", line, col))
            i += 1
            col += 1
            continue
        if ch == ">":
            tokens.append(Token("GT", ">", line, col))
            i += 1
            col += 1
            continue
        if ch == "=":
            tokens.append(Token("EQ", "=", line, col))
            i += 1
            col += 1
            continue
        if ch == "+":
            tokens.append(Token("PLUS", "+", line, col))
            i += 1
            col += 1
            continue
        if ch in ("-", "−", "–"):
            tokens.append(Token("MINUS", "-", line, col))
            i += 1
            col += 1
            continue
        if ch == "*":
            tokens.append(Token("STAR", "*", line, col))
            i += 1
            col += 1
            continue
        if ch == "/":
            tokens.append(Token("SLASH", "/", line, col))
            i += 1
            col += 1
            continue
        if ch == ".":
            tokens.append(Token("DOT", ".", line, col))
            i += 1
            col += 1
            continue
        if ch == ",":
            tokens.append(Token("COMMA", ",", line, col))
            i += 1
            col += 1
            continue
        if ch == ";":
            tokens.append(Token("SEMI", ";", line, col))
            i += 1
            col += 1
            continue
        if ch == ":":
            tokens.append(Token("COLON", ":", line, col))
            i += 1
            col += 1
            continue
        if ch == "(":
            tokens.append(Token("LPAREN", "(", line, col))
            i += 1
            col += 1
            continue
        if ch == ")":
            tokens.append(Token("RPAREN", ")", line, col))
            i += 1
            col += 1
            continue
        if ch == "[":
            tokens.append(Token("LBRACKET", "[", line, col))
            i += 1
            col += 1
            continue
        if ch == "]":
            tokens.append(Token("RBRACKET", "]", line, col))
            i += 1
            col += 1
            continue

        # Cadenas y caracteres ('...' o "...")
        if ch in ("'", '"'):
            quote = ch
            start_col = col
            i += 1
            col += 1
            buf = []
            while i < n and source[i] != quote and source[i] != "\n":
                if source[i] == "\\" and i + 1 < n:
                    i += 1
                    col += 1
                buf.append(source[i])
                i += 1
                col += 1
            if i >= n or source[i] != quote:
                raise EDASyntaxError(
                    f"Literal de cadena o carácter sin cerrar ({quote}).",
                    line,
                    start_col,
                    get_line_str(line),
                )
            i += 1
            col += 1
            tokens.append(Token("STRING", "".join(buf), line, start_col))
            continue

        # Números enteros y reales (sin consumir '..' de un rango como decimal)
        if ch.isdigit():
            start_col = col
            num_buf = []
            is_float = False
            while i < n and source[i].isdigit():
                num_buf.append(source[i])
                i += 1
                col += 1
            if i + 1 < n and source[i] == "." and source[i + 1].isdigit():
                is_float = True
                num_buf.append(".")
                i += 1
                col += 1
                while i < n and source[i].isdigit():
                    num_buf.append(source[i])
                    i += 1
                    col += 1
            if i < n and source[i] in ("e", "E"):
                is_float = True
                num_buf.append(source[i])
                i += 1
                col += 1
                if i < n and source[i] in ("+", "-"):
                    num_buf.append(source[i])
                    i += 1
                    col += 1
                while i < n and source[i].isdigit():
                    num_buf.append(source[i])
                    i += 1
                    col += 1
            tok_type = "FLOAT" if is_float else "INT"
            tokens.append(Token(tok_type, "".join(num_buf), line, start_col))
            continue

        # Identificadores y palabras reservadas
        if ch.isalpha() or ch == "_":
            start_col = col
            id_buf = []
            while i < n and (source[i].isalnum() or source[i] == "_"):
                id_buf.append(source[i])
                i += 1
                col += 1
            word = "".join(id_buf)
            kw_type = KEYWORDS.get(word)
            if kw_type is not None:
                tokens.append(Token(kw_type, word, line, start_col))
            else:
                tokens.append(Token("IDENT", word, line, start_col))
            continue

        raise EDASyntaxError(
            f"Carácter no reconocido en pseudocódigo EDA: {ch!r}",
            line,
            col,
            get_line_str(line),
        )

    tokens.append(Token("EOF", "", line, col))
    return tokens
