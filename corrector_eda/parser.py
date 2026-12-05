"""Analizador sintáctico (Parser) y nodos AST para el pseudocódigo oficial de EDA."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from .lexer import EDASyntaxError, Token, tokenize


# =====================================================================
# Definición de Nodos del AST
# =====================================================================

@dataclass
class TypeSpec:
    kind: str  # 'named', 'pointer', 'record', 'vector'
    name: Optional[str] = None
    target: Optional["TypeSpec"] = None
    fields: List[Tuple[List[str], "TypeSpec"]] = field(default_factory=list)
    bounds: Optional[Tuple["Expr", "Expr"]] = None
    elem_type: Optional["TypeSpec"] = None
    line: int = 1


@dataclass
class ParamGroup:
    mode: str  # 'ent', 'sal', 'e/s'
    names: List[str]
    type_spec: TypeSpec
    line: int = 1


@dataclass
class VarDecl:
    names: List[str]
    type_spec: TypeSpec
    line: int = 1


@dataclass
class ConstDecl:
    name: str
    value: "Expr"
    line: int = 1


@dataclass
class TypeDecl:
    name: str
    type_spec: TypeSpec
    line: int = 1


# --- Expresiones ---

class Expr:
    line: int = 1
    col: int = 1


@dataclass
class Literal(Expr):
    value: Any  # int, float, bool, str, None (for nil)
    lit_type: str  # 'int', 'float', 'bool', 'str', 'nil'
    line: int = 1
    col: int = 1


@dataclass
class VarExpr(Expr):
    name: str
    line: int = 1
    col: int = 1


@dataclass
class DerefExpr(Expr):
    ptr: Expr
    line: int = 1
    col: int = 1


@dataclass
class FieldAccessExpr(Expr):
    obj: Expr
    field_name: str
    line: int = 1
    col: int = 1


@dataclass
class IndexExpr(Expr):
    collection: Expr
    index: Expr
    end_index: Optional[Expr] = None  # Si no es None, es subcadena c[a..b]
    line: int = 1
    col: int = 1


@dataclass
class UnaryOp(Expr):
    op: str  # '-', '+', 'not'
    operand: Expr
    line: int = 1
    col: int = 1


@dataclass
class BinaryOp(Expr):
    op: str  # '+', '-', '*', '/', 'div', 'mod', '=', '≠', '<', '≤', '>', '≥', 'and', 'or', 'andthen', 'orelse'
    left: Expr
    right: Expr
    line: int = 1
    col: int = 1


@dataclass
class CallExpr(Expr):
    name: str
    args: List[Expr]
    line: int = 1
    col: int = 1


# --- Instrucciones (Statements) ---

class Stmt:
    line: int = 1


@dataclass
class AssignStmt(Stmt):
    target: Expr
    value: Expr
    line: int = 1


@dataclass
class CallStmt(Stmt):
    name: str
    args: List[Expr]
    line: int = 1


@dataclass
class ReturnStmt(Stmt):
    value: Expr
    line: int = 1


@dataclass
class IfBranch:
    condition: Expr
    body: List[Stmt]
    line: int = 1


@dataclass
class IfStmt(Stmt):
    branches: List[IfBranch]
    else_body: Optional[List[Stmt]] = None
    line: int = 1


@dataclass
class WhileStmt(Stmt):
    condition: Expr
    body: List[Stmt]
    line: int = 1


@dataclass
class ForStmt(Stmt):
    var_name: str
    start_expr: Expr
    end_expr: Expr
    descending: bool
    body: List[Stmt]
    line: int = 1


@dataclass
class RepeatStmt(Stmt):
    body: List[Stmt]
    condition: Expr
    line: int = 1


@dataclass
class SelectCase:
    values: List[Tuple[Expr, Optional[Expr]]]  # Valor puntual o rango (low, high)
    body: List[Stmt]
    line: int = 1


@dataclass
class SelectStmt(Stmt):
    expr: Expr
    cases: List[SelectCase]
    default_body: Optional[List[Stmt]] = None
    line: int = 1


@dataclass
class SubprogramDecl:
    is_function: bool
    name: str
    params: List[ParamGroup]
    return_type: Optional[TypeSpec]
    consts: List[ConstDecl]
    types: List[TypeDecl]
    vars: List[VarDecl]
    nested_subprograms: List["SubprogramDecl"]
    body: List[Stmt]
    is_forward_only: bool = False
    line: int = 1


@dataclass
class Program:
    consts: List[ConstDecl] = field(default_factory=list)
    types: List[TypeDecl] = field(default_factory=list)
    vars: List[VarDecl] = field(default_factory=list)
    subprograms: List[SubprogramDecl] = field(default_factory=list)


# =====================================================================
# Parser Descendente Recursivo
# =====================================================================

STOP_DECL_TOKENS = {
    "KW_CONSTANTES",
    "KW_TIPOS",
    "KW_VARIABLES",
    "KW_PROCEDIMIENTO",
    "KW_FUNCION",
    "KW_PRINCIPIO",
    "KW_FIN",
    "EOF",
}

STOP_BLOCK_TOKENS = {
    "KW_FIN",
    "KW_FSI",
    "KW_SINO",
    "KW_SINO_SI",
    "KW_FMQ",
    "KW_FPARA",
    "KW_HASTA",
    "KW_FSELECCION",
    "KW_OTROS_CASOS",
    "EOF",
}


class Parser:
    def __init__(self, tokens: List[Token], source: str):
        self.tokens = tokens
        self.lines = source.splitlines()
        self.pos = 0

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def get_line_str(self, ln: int) -> str:
        if 1 <= ln <= len(self.lines):
            return self.lines[ln - 1]
        return ""

    def error(self, msg: str, tok: Optional[Token] = None) -> EDASyntaxError:
        t = tok or self.cur()
        return EDASyntaxError(msg, t.line, t.col, self.get_line_str(t.line))

    def match(self, *types: str) -> Optional[Token]:
        if self.cur().type in types:
            tok = self.cur()
            self.pos += 1
            return tok
        return None

    def expect(self, tok_type: str, err_msg: str) -> Token:
        tok = self.match(tok_type)
        if tok is None:
            raise self.error(f"{err_msg} (se encontró {self.cur().value!r}).")
        return tok

    def skip_semis(self) -> None:
        while self.match("SEMI"):
            pass

    def parse_program(self) -> Program:
        prog = Program()
        while self.cur().type != "EOF":
            self.skip_semis()
            t = self.cur()
            if t.type == "EOF":
                break
            if t.type == "KW_CONSTANTES":
                self.pos += 1
                prog.consts.extend(self.parse_const_block())
            elif t.type == "KW_TIPOS":
                self.pos += 1
                prog.types.extend(self.parse_type_block())
            elif t.type == "KW_VARIABLES":
                self.pos += 1
                prog.vars.extend(self.parse_var_block())
            elif t.type in ("KW_PROCEDIMIENTO", "KW_FUNCION"):
                prog.subprograms.append(self.parse_subprogram())
            else:
                raise self.error(
                    f"Declaración inesperada en el nivel superior: {t.value!r}. "
                    "Se esperaba 'constantes', 'tipos', 'procedimiento' o 'funcion'."
                )
        return prog

    def parse_const_block(self) -> List[ConstDecl]:
        decls: List[ConstDecl] = []
        while self.cur().type == "IDENT":
            # Cuidado: si es `ident : tipo` en vez de `ident = expr`, podría ser variable
            id_tok = self.expect("IDENT", "Se esperaba nombre de constante")
            if self.match("EQ", "ASSIGN"):
                val = self.parse_expr()
                decls.append(ConstDecl(id_tok.value, val, id_tok.line))
                self.skip_semis()
            elif self.match("COLON"):
                # Algunos enunciados ponen `MAX: natural = 100`
                _ = self.parse_type_spec()
                if self.match("EQ", "ASSIGN"):
                    val = self.parse_expr()
                    decls.append(ConstDecl(id_tok.value, val, id_tok.line))
                self.skip_semis()
            else:
                raise self.error("Se esperaba '=' en la declaración de constante.")
        return decls

    def parse_type_block(self) -> List[TypeDecl]:
        decls: List[TypeDecl] = []
        while self.cur().type == "IDENT":
            # Verificar que viene '=' (para no consumir una instrucción si no había 'principio')
            if self.peek().type not in ("EQ", "ASSIGN"):
                break
            id_tok = self.expect("IDENT", "Se esperaba nombre del tipo")
            self.match("EQ", "ASSIGN")
            tspec = self.parse_type_spec()
            decls.append(TypeDecl(id_tok.value, tspec, id_tok.line))
            self.skip_semis()
        return decls

    def parse_type_spec(self) -> TypeSpec:
        tok = self.cur()
        if self.match("ARROW"):
            target = self.parse_type_spec()
            return TypeSpec(kind="pointer", target=target, line=tok.line)
        if self.match("KW_REGISTRO"):
            fields: List[Tuple[List[str], TypeSpec]] = []
            self.skip_semis()
            while self.cur().type not in ("KW_FREG", "EOF"):
                names = self.parse_ident_list()
                self.expect("COLON", "Se esperaba ':' tras los campos del registro")
                ft = self.parse_type_spec()
                fields.append((names, ft))
                self.skip_semis()
            self.expect("KW_FREG", "Se esperaba 'freg' para cerrar el registro")
            return TypeSpec(kind="record", fields=fields, line=tok.line)
        if self.match("KW_VECTOR"):
            self.expect("LBRACKET", "Se esperaba '[' tras 'vector'")
            low = self.parse_expr()
            self.expect("DOTDOT", "Se esperaba '..' en el rango del vector")
            high = self.parse_expr()
            # Soporte para vectores multidimensionales: vector[1..N, 1..M] de T
            extra_dims: List[Tuple[Expr, Expr]] = []
            while self.match("COMMA"):
                l2 = self.parse_expr()
                self.expect("DOTDOT", "Se esperaba '..' en el rango del vector")
                h2 = self.parse_expr()
                extra_dims.append((l2, h2))
            self.expect("RBRACKET", "Se esperaba ']' tras el rango del vector")
            self.expect("KW_DE", "Se esperaba 'de' tras vector[...]")
            elem = self.parse_type_spec()
            for l2, h2 in reversed(extra_dims):
                elem = TypeSpec(kind="vector", bounds=(l2, h2), elem_type=elem, line=tok.line)
            return TypeSpec(kind="vector", bounds=(low, high), elem_type=elem, line=tok.line)
        if tok.type == "IDENT":
            self.pos += 1
            return TypeSpec(kind="named", name=tok.value, line=tok.line)
        raise self.error(f"Especificación de tipo no válida: {tok.value!r}")

    def expect_ident_name(self, err_msg: str = "Se esperaba un identificador") -> Token:
        """Acepta un IDENT o la palabra 'fin' cuando se usa como nombre de variable/campo (ej. ini, fin)."""
        tok = self.cur()
        if tok.type in ("IDENT", "KW_FIN"):
            self.pos += 1
            return tok
        raise self.error(f"{err_msg} (se encontró {tok.value!r}).")

    def parse_ident_list(self) -> List[str]:
        names = [self.expect_ident_name("Se esperaba un identificador").value]
        while self.match("COMMA"):
            names.append(self.expect_ident_name("Se esperaba un identificador tras ','").value)
        return names

    def parse_var_block(self) -> List[VarDecl]:
        decls: List[VarDecl] = []
        self.skip_semis()
        while self.cur().type in ("IDENT", "KW_FIN"):
            # Si 'fin' no va seguido de ',' o ':', es el cierre de un subprograma, no una variable
            if self.cur().type == "KW_FIN" and self.peek().type not in ("COMMA", "COLON"):
                break
            saved = self.pos
            try:
                names = self.parse_ident_list()
                if not self.match("COLON"):
                    self.pos = saved
                    break
                tspec = self.parse_type_spec()
                decls.append(VarDecl(names=names, type_spec=tspec, line=self.tokens[saved].line))
                self.skip_semis()
            except EDASyntaxError:
                self.pos = saved
                break
        return decls

    def parse_param_list(self) -> List[ParamGroup]:
        groups: List[ParamGroup] = []
        if not self.match("LPAREN"):
            return groups
        if self.match("RPAREN"):
            return groups
        current_mode = "ent"
        while True:
            tok = self.cur()
            if self.match("KW_ENT"):
                current_mode = "ent"
            elif self.match("KW_SAL"):
                current_mode = "sal"
            elif self.match("KW_ES"):
                current_mode = "e/s"
            names = self.parse_ident_list()
            self.expect("COLON", "Se esperaba ':' tras los nombres de parámetros")
            tspec = self.parse_type_spec()
            groups.append(ParamGroup(mode=current_mode, names=names, type_spec=tspec, line=tok.line))
            if not self.match("SEMI", "COMMA"):
                break
            if self.cur().type == "RPAREN":
                break
        self.expect("RPAREN", "Se esperaba ')' al final de la lista de parámetros")
        return groups

    def parse_subprogram(self) -> SubprogramDecl:
        start_tok = self.cur()
        is_func = False
        if self.match("KW_FUNCION"):
            is_func = True
        else:
            self.expect("KW_PROCEDIMIENTO", "Se esperaba 'procedimiento' o 'funcion'")

        name_tok = self.expect("IDENT", "Se esperaba el nombre del subprograma")
        params = self.parse_param_list()
        ret_type: Optional[TypeSpec] = None
        if is_func:
            self.expect("KW_DEVUELVE", "En una función es obligatorio indicar 'devuelve <tipo>'")
            ret_type = self.parse_type_spec()

        self.skip_semis()

        consts: List[ConstDecl] = []
        types: List[TypeDecl] = []
        vars_decl: List[VarDecl] = []
        nested: List[SubprogramDecl] = []

        while self.cur().type in (
            "KW_CONSTANTES",
            "KW_TIPOS",
            "KW_VARIABLES",
            "KW_PROCEDIMIENTO",
            "KW_FUNCION",
        ):
            if self.match("KW_CONSTANTES"):
                consts.extend(self.parse_const_block())
            elif self.match("KW_TIPOS"):
                types.extend(self.parse_type_block())
            elif self.match("KW_VARIABLES"):
                vars_decl.extend(self.parse_var_block())
            elif self.cur().type in ("KW_PROCEDIMIENTO", "KW_FUNCION"):
                if not consts and not types and not vars_decl and not nested:
                    break
                nested.append(self.parse_subprogram())
            self.skip_semis()

        # Si el archivo es solo una plantilla de enunciado sin 'principio ... fin'
        if self.cur().type != "KW_PRINCIPIO":
            return SubprogramDecl(
                is_function=is_func,
                name=name_tok.value,
                params=params,
                return_type=ret_type,
                consts=consts,
                types=types,
                vars=vars_decl,
                nested_subprograms=nested,
                body=[],
                is_forward_only=True,
                line=start_tok.line,
            )

        self.expect("KW_PRINCIPIO", "Se esperaba 'principio' para iniciar el cuerpo")
        body = self.parse_stmt_list()
        self.expect("KW_FIN", f"Se esperaba 'fin' para cerrar '{name_tok.value}'")
        self.skip_semis()

        return SubprogramDecl(
            is_function=is_func,
            name=name_tok.value,
            params=params,
            return_type=ret_type,
            consts=consts,
            types=types,
            vars=vars_decl,
            nested_subprograms=nested,
            body=body,
            is_forward_only=False,
            line=start_tok.line,
        )

    def parse_stmt_list(self, in_select_case: bool = False) -> List[Stmt]:
        stmts: List[Stmt] = []
        self.skip_semis()
        while True:
            t = self.cur()
            if t.type in STOP_BLOCK_TOKENS:
                # Si es 'fin' pero va seguido de ':=' o '.' o '[' (ej. variable llamada 'fin'), es una sentencia
                if t.type == "KW_FIN" and self.peek().type in ("ASSIGN", "DOT", "LBRACKET"):
                    pass
                else:
                    break
            if in_select_case and self.is_case_label_ahead():
                break
            stmts.append(self.parse_stmt())
            self.skip_semis()
        return stmts

    def is_case_label_ahead(self) -> bool:
        """Detecta si estamos ante una etiqueta de caso `valor:` o `v1..v2:` dentro de un `seleccion`."""
        saved = self.pos
        try:
            t = self.cur()
            if t.type in ("INT", "STRING", "KW_VERDAD", "KW_FALSO", "MINUS", "IDENT"):
                if t.type == "MINUS":
                    self.pos += 1
                if self.cur().type in ("INT", "STRING", "KW_VERDAD", "KW_FALSO", "IDENT"):
                    self.pos += 1
                    if self.cur().type == "COLON":
                        return True
                    if self.cur().type == "DOTDOT":
                        self.pos += 1
                        if self.cur().type == "MINUS":
                            self.pos += 1
                        if self.cur().type in ("INT", "STRING", "IDENT"):
                            self.pos += 1
                            if self.cur().type == "COLON":
                                return True
            return False
        finally:
            self.pos = saved

    def parse_stmt(self) -> Stmt:
        tok = self.cur()

        if tok.type == "KW_SI":
            return self.parse_if()
        if tok.type == "KW_MIENTRAS":
            return self.parse_while()
        if tok.type == "KW_PARA":
            return self.parse_for()
        if tok.type == "KW_REPETIR":
            return self.parse_repeat()
        if tok.type == "KW_SELECCION":
            return self.parse_select()
        if self.match("KW_DEVUELVE"):
            val = self.parse_expr()
            return ReturnStmt(value=val, line=tok.line)

        # Asignación o llamada a procedimiento
        lhs = self.parse_postfix_expr()
        if self.match("ASSIGN"):
            rhs = self.parse_expr()
            return AssignStmt(target=lhs, value=rhs, line=tok.line)
        if self.cur().type == "EQ":
            raise self.error(
                "En pseudocódigo de EDA la asignación se escribe con ':=' (dos puntos igual), no con '='.",
                self.cur(),
            )
        if isinstance(lhs, CallExpr):
            return CallStmt(name=lhs.name, args=lhs.args, line=tok.line)
        if isinstance(lhs, VarExpr):
            return CallStmt(name=lhs.name, args=[], line=tok.line)

        raise self.error(f"Instrucción no válida en la línea {tok.line}.")

    def parse_if(self) -> IfStmt:
        start_tok = self.expect("KW_SI", "Se esperaba 'si'")
        cond = self.parse_expr()
        self.expect("KW_ENTONCES", "Se esperaba 'entonces' tras la condición del 'si'")
        body = self.parse_stmt_list()
        branches = [IfBranch(condition=cond, body=body, line=start_tok.line)]
        else_body: Optional[List[Stmt]] = None

        while True:
            if self.match("KW_SINO_SI"):
                b_tok = self.tokens[self.pos - 1]
                c2 = self.parse_expr()
                self.expect("KW_ENTONCES", "Se esperaba 'entonces' tras 'sino_si'")
                b2 = self.parse_stmt_list()
                branches.append(IfBranch(condition=c2, body=b2, line=b_tok.line))
            elif (
                self.cur().type == "KW_SINO"
                and self.peek().type == "KW_SI"
                and self.cur().line == self.peek().line
            ):
                b_tok = self.cur()
                self.pos += 2
                c2 = self.parse_expr()
                self.expect("KW_ENTONCES", "Se esperaba 'entonces' tras 'sino si'")
                b2 = self.parse_stmt_list()
                branches.append(IfBranch(condition=c2, body=b2, line=b_tok.line))
            else:
                break

        if self.match("KW_SINO"):
            else_body = self.parse_stmt_list()

        self.expect("KW_FSI", "Se esperaba 'fsi' para cerrar el bloque 'si'")
        return IfStmt(branches=branches, else_body=else_body, line=start_tok.line)

    def parse_while(self) -> WhileStmt:
        start_tok = self.expect("KW_MIENTRAS", "Se esperaba 'mientrasQue'")
        cond = self.parse_expr()
        self.expect("KW_HACER", "Se esperaba 'hacer' tras la condición del 'mientrasQue'")
        body = self.parse_stmt_list()
        self.expect("KW_FMQ", "Se esperaba 'fmq' para cerrar el bucle 'mientrasQue'")
        return WhileStmt(condition=cond, body=body, line=start_tok.line)

    def parse_for(self) -> ForStmt:
        start_tok = self.expect("KW_PARA", "Se esperaba 'para'")
        var_tok = self.expect_ident_name("Se esperaba variable contadora tras 'para'")
        self.expect("ASSIGN", "Se esperaba ':=' tras la variable del bucle 'para'")
        start_expr = self.parse_expr()
        self.expect("KW_HASTA", "Se esperaba 'hasta' en el bucle 'para'")
        end_expr = self.parse_expr()
        descending = bool(self.match("KW_DESCENDIENDO"))
        self.expect("KW_HACER", "Se esperaba 'hacer' en el bucle 'para'")
        body = self.parse_stmt_list()
        self.expect("KW_FPARA", "Se esperaba 'fpara' para cerrar el bucle 'para'")
        return ForStmt(
            var_name=var_tok.value,
            start_expr=start_expr,
            end_expr=end_expr,
            descending=descending,
            body=body,
            line=start_tok.line,
        )

    def parse_repeat(self) -> RepeatStmt:
        start_tok = self.expect("KW_REPETIR", "Se esperaba 'repetir'")
        body = self.parse_stmt_list()
        self.expect("KW_HASTA", "Se esperaba 'hasta' para cerrar 'repetir'")
        self.match("KW_QUE")
        cond = self.parse_expr()
        return RepeatStmt(body=body, condition=cond, line=start_tok.line)

    def parse_select(self) -> SelectStmt:
        start_tok = self.expect("KW_SELECCION", "Se esperaba 'seleccion'")
        expr = self.parse_expr()
        self.skip_semis()
        cases: List[SelectCase] = []
        default_body: Optional[List[Stmt]] = None

        while self.cur().type not in ("KW_OTROS_CASOS", "KW_FSELECCION", "EOF"):
            c_line = self.cur().line
            vals: List[Tuple[Expr, Optional[Expr]]] = []
            while True:
                v1 = self.parse_expr()
                v2: Optional[Expr] = None
                if self.match("DOTDOT"):
                    v2 = self.parse_expr()
                vals.append((v1, v2))
                if not self.match("COMMA"):
                    break
            self.expect("COLON", "Se esperaba ':' tras la etiqueta de caso en 'seleccion'")
            c_body = self.parse_stmt_list(in_select_case=True)
            cases.append(SelectCase(values=vals, body=c_body, line=c_line))
            self.skip_semis()

        if self.match("KW_OTROS_CASOS"):
            self.match("COLON")
            default_body = self.parse_stmt_list(in_select_case=False)

        self.expect("KW_FSELECCION", "Se esperaba 'fseleccion'")
        return SelectStmt(expr=expr, cases=cases, default_body=default_body, line=start_tok.line)

    # =================================================================
    # Expresiones con Precedencia de Operadores
    # =================================================================

    def parse_expr(self) -> Expr:
        return self.parse_or_expr()

    def parse_or_expr(self) -> Expr:
        left = self.parse_and_expr()
        while self.cur().type in ("KW_OR", "KW_ORELSE"):
            tok = self.cur()
            self.pos += 1
            op = "orelse" if tok.type == "KW_ORELSE" else "or"
            right = self.parse_and_expr()
            left = BinaryOp(op=op, left=left, right=right, line=tok.line, col=tok.col)
        return left

    def parse_and_expr(self) -> Expr:
        left = self.parse_rel_expr()
        while self.cur().type in ("KW_AND", "KW_ANDTHEN"):
            tok = self.cur()
            self.pos += 1
            op = "andthen" if tok.type == "KW_ANDTHEN" else "and"
            right = self.parse_rel_expr()
            left = BinaryOp(op=op, left=left, right=right, line=tok.line, col=tok.col)
        return left

    def parse_rel_expr(self) -> Expr:
        left = self.parse_add_expr()
        if self.cur().type in ("EQ", "NEQ", "LT", "LE", "GT", "GE"):
            tok = self.cur()
            self.pos += 1
            op_map = {
                "EQ": "=",
                "NEQ": "≠",
                "LT": "<",
                "LE": "≤",
                "GT": ">",
                "GE": "≥",
            }
            right = self.parse_add_expr()
            left = BinaryOp(op=op_map[tok.type], left=left, right=right, line=tok.line, col=tok.col)
        return left

    def parse_add_expr(self) -> Expr:
        left = self.parse_mul_expr()
        while self.cur().type in ("PLUS", "MINUS"):
            tok = self.cur()
            self.pos += 1
            right = self.parse_mul_expr()
            left = BinaryOp(op=tok.value, left=left, right=right, line=tok.line, col=tok.col)
        return left

    def parse_mul_expr(self) -> Expr:
        left = self.parse_unary_expr()
        while self.cur().type in ("STAR", "SLASH", "KW_DIV", "KW_MOD"):
            tok = self.cur()
            self.pos += 1
            op = tok.value.lower()
            right = self.parse_unary_expr()
            left = BinaryOp(op=op, left=left, right=right, line=tok.line, col=tok.col)
        return left

    def parse_unary_expr(self) -> Expr:
        tok = self.cur()
        if self.match("MINUS"):
            operand = self.parse_unary_expr()
            return UnaryOp(op="-", operand=operand, line=tok.line, col=tok.col)
        if self.match("PLUS"):
            operand = self.parse_unary_expr()
            return UnaryOp(op="+", operand=operand, line=tok.line, col=tok.col)
        if self.match("KW_NOT"):
            operand = self.parse_unary_expr()
            return UnaryOp(op="not", operand=operand, line=tok.line, col=tok.col)
        return self.parse_postfix_expr()

    def parse_postfix_expr(self) -> Expr:
        expr = self.parse_primary()
        while True:
            tok = self.cur()
            if self.match("ARROW"):
                expr = DerefExpr(ptr=expr, line=tok.line, col=tok.col)
            elif self.match("DOT"):
                fld_tok = self.expect_ident_name("Se esperaba nombre de campo tras '.'")
                expr = FieldAccessExpr(
                    obj=expr, field_name=fld_tok.value, line=fld_tok.line, col=fld_tok.col
                )
            elif self.match("LBRACKET"):
                idx1 = self.parse_expr()
                if self.match("DOTDOT"):
                    idx2 = self.parse_expr()
                    self.expect("RBRACKET", "Se esperaba ']' tras el rango de subcadena")
                    expr = IndexExpr(
                        collection=expr, index=idx1, end_index=idx2, line=tok.line, col=tok.col
                    )
                else:
                    extra_indices: List[Expr] = []
                    while self.match("COMMA"):
                        extra_indices.append(self.parse_expr())
                    self.expect("RBRACKET", "Se esperaba ']' tras el índice")
                    expr = IndexExpr(
                        collection=expr, index=idx1, end_index=None, line=tok.line, col=tok.col
                    )
                    for extra in extra_indices:
                        expr = IndexExpr(
                            collection=expr, index=extra, end_index=None, line=tok.line, col=tok.col
                        )
            else:
                break
        return expr

    def parse_primary(self) -> Expr:
        tok = self.cur()
        if self.match("INT"):
            return Literal(value=int(tok.value), lit_type="int", line=tok.line, col=tok.col)
        if self.match("FLOAT"):
            return Literal(value=float(tok.value), lit_type="float", line=tok.line, col=tok.col)
        if self.match("STRING"):
            return Literal(value=tok.value, lit_type="str", line=tok.line, col=tok.col)
        if self.match("KW_VERDAD"):
            return Literal(value=True, lit_type="bool", line=tok.line, col=tok.col)
        if self.match("KW_FALSO"):
            return Literal(value=False, lit_type="bool", line=tok.line, col=tok.col)
        if self.match("KW_NIL"):
            return Literal(value=None, lit_type="nil", line=tok.line, col=tok.col)
        if self.match("LPAREN"):
            inner = self.parse_expr()
            self.expect("RPAREN", "Se esperaba ')'")
            return inner
        if self.match("IDENT", "KW_FIN"):
            if self.match("LPAREN"):
                args: List[Expr] = []
                if not self.match("RPAREN"):
                    args.append(self.parse_expr())
                    while self.match("COMMA"):
                        args.append(self.parse_expr())
                    self.expect("RPAREN", "Se esperaba ')' al cerrar la llamada")
                return CallExpr(name=tok.value, args=args, line=tok.line, col=tok.col)
            return VarExpr(name=tok.value, line=tok.line, col=tok.col)

        raise self.error(f"Expresión inesperada cerca de {tok.value!r}")


def parse_source(source: str) -> Program:
    tokens = tokenize(source)
    parser = Parser(tokens, source)
    return parser.parse_program()
