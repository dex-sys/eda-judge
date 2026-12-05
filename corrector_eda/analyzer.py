"""Analizador Estático y Semántico en Tiempo Real para el Servidor LSP de Pseudocódigo EDA.

Detecta mientras escribes en Neovim:
1. Errores léxicos y sintácticos (con línea y columna exactas).
2. Variables no declaradas en la sección `variables` o `parámetros`.
3. Olvido de la flecha `↑` / `^` al acceder a un campo de un puntero (`act.dato` -> `act^.dato`).
4. Uso de `and` / `or` en lugar de `andthen` / `orelse` cuando el operando derecho contiene `↑` / `^`.
5. Campos inexistentes en un `registro` (`act^.siguiente` cuando el campo se llama `sig`).
6. Número incorrecto de argumentos en llamadas a procedimientos/funciones o a `nuevoDato`/`disponer`.
7. Parámetros `sal` a los que nunca se les asigna valor en el cuerpo, o funciones sin `devuelve`.
8. Variables locales declaradas pero no utilizadas.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from .lexer import EDASyntaxError
from .parser import (
    AssignStmt,
    BinaryOp,
    CallExpr,
    CallStmt,
    DerefExpr,
    Expr,
    FieldAccessExpr,
    ForStmt,
    IfStmt,
    IndexExpr,
    Literal,
    Program,
    RepeatStmt,
    ReturnStmt,
    SelectStmt,
    Stmt,
    SubprogramDecl,
    TypeSpec,
    UnaryOp,
    VarExpr,
    WhileStmt,
    parse_source,
)


# Severidades estándar LSP: 1 = Error, 2 = Warning, 3 = Information, 4 = Hint
SEVERITY_ERROR = 1
SEVERITY_WARNING = 2
SEVERITY_INFO = 3
SEVERITY_HINT = 4


@dataclass
class DiagnosticItem:
    line: int  # 1-indexed
    col: int  # 1-indexed
    end_col: int  # 1-indexed
    severity: int
    message: str
    code: str = "EDA"


@dataclass
class SymbolInfo:
    name: str
    kind: str  # 'param', 'var', 'type', 'const', 'subprogram'
    mode: str = ""  # 'ent', 'sal', 'e/s', 'local'
    type_str: str = ""
    fields: List[Tuple[str, str]] = field(default_factory=list)
    doc: str = ""
    line: int = 1


@dataclass
class AnalysisResult:
    diagnostics: List[DiagnosticItem] = field(default_factory=list)
    symbols: Dict[str, SymbolInfo] = field(default_factory=dict)
    record_fields: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict)
    var_to_record: Dict[str, str] = field(default_factory=dict)


BUILTIN_FUNCS = {
    "nuevoDato": (1, "Reserva un nuevo nodo en memoria dinámica (Heap): nuevoDato(p)."),
    "disponer": (1, "Libera el nodo apuntado por p en memoria dinámica: disponer(p)."),
    "long": (1, "Devuelve la longitud (natural) de una cadena c (indexada 1..long(c))."),
    "max": (2, "Devuelve el máximo entre dos valores."),
    "maximo": (2, "Devuelve el máximo entre dos valores."),
    "min": (2, "Devuelve el mínimo entre dos valores."),
    "minimo": (2, "Devuelve el mínimo entre dos valores."),
    "abs": (1, "Devuelve el valor absoluto."),
    "ord": (1, "Devuelve el código ASCII de un carácter."),
    "car": (1, "Devuelve el carácter correspondiente a un código ASCII."),
    "crearVacia": (1, "Inicializa una pila o cola vacía."),
    "pilaVacia": (1, "Inicializa una pila vacía."),
    "colaVacia": (1, "Inicializa una cola vacía."),
    "esVacia": (1, "Devuelve verdad si la estructura está vacía."),
    "esPilaVacia": (1, "Devuelve verdad si la pila está vacía."),
    "esColaVacia": (1, "Devuelve verdad si la cola está vacía."),
    "apilar": (2, "Apila un elemento en la cima de la pila: apilar(p, x)."),
    "desapilar": (1, "Elimina el elemento de la cima de la pila: desapilar(p)."),
    "cima": (1, "Devuelve el elemento en la cima de la pila: cima(p)."),
    "encolar": (2, "Añade un elemento al final de la cola: encolar(c, x)."),
    "desencolar": (1, "Elimina el primer elemento de la cola: desencolar(c)."),
    "primero": (1, "Devuelve el primer elemento de la cola: primero(c)."),
}


def format_type_spec(tspec: Optional[TypeSpec]) -> str:
    if tspec is None:
        return "desconocido"
    if tspec.kind == "named":
        return tspec.name or "tipo"
    if tspec.kind == "pointer":
        return f"↑{format_type_spec(tspec.target)}"
    if tspec.kind == "record":
        return "registro ... freg"
    if tspec.kind == "vector":
        return f"vector de {format_type_spec(tspec.elem_type)}"
    return tspec.kind


def _expr_contains_deref(expr: Expr) -> bool:
    """Devuelve True si la expresión realiza alguna desreferencia de puntero `↑` / `^`."""
    if isinstance(expr, DerefExpr):
        return True
    if isinstance(expr, FieldAccessExpr):
        return _expr_contains_deref(expr.obj)
    if isinstance(expr, IndexExpr):
        return _expr_contains_deref(expr.collection) or _expr_contains_deref(expr.index)
    if isinstance(expr, UnaryOp):
        return _expr_contains_deref(expr.operand)
    if isinstance(expr, BinaryOp):
        return _expr_contains_deref(expr.left) or _expr_contains_deref(expr.right)
    if isinstance(expr, CallExpr):
        return any(_expr_contains_deref(a) for a in expr.args)
    return False


def analyze_source(source: str) -> AnalysisResult:
    res = AnalysisResult()
    lines = source.splitlines()

    try:
        prog = parse_source(source)
    except EDASyntaxError as err:
        line_len = len(lines[err.line - 1]) if 1 <= err.line <= len(lines) else err.col + 1
        res.diagnostics.append(
            DiagnosticItem(
                line=err.line,
                col=err.col,
                end_col=max(err.col + 1, min(err.col + 12, line_len + 1)),
                severity=SEVERITY_ERROR,
                message=err.message,
                code="SINTAXIS",
            )
        )
        return res

    # 1. Registrar tipos y sus campos de registro
    type_map: Dict[str, TypeSpec] = {}
    for td in prog.types:
        type_map[td.name] = td.type_spec
    for sub in prog.subprograms:
        for td in sub.types:
            type_map[td.name] = td.type_spec

    def resolve_tspec(ts: Optional[TypeSpec]) -> Optional[TypeSpec]:
        seen = set()
        cur = ts
        while cur and cur.kind == "named" and cur.name in type_map:
            if cur.name in seen:
                break
            seen.add(cur.name)
            cur = type_map[cur.name]
        return cur

    for tname, tspec in type_map.items():
        resolved = resolve_tspec(tspec)
        f_list: List[Tuple[str, str]] = []
        if resolved and resolved.kind == "record":
            for fnames, ft in resolved.fields:
                for fn in fnames:
                    f_list.append((fn, format_type_spec(ft)))
            res.record_fields[tname] = f_list
        elif resolved and resolved.kind == "pointer" and resolved.target:
            rec_r = resolve_tspec(resolved.target)
            if rec_r and rec_r.kind == "record":
                for fnames, ft in rec_r.fields:
                    for fn in fnames:
                        f_list.append((fn, format_type_spec(ft)))
                res.record_fields[tname] = f_list

        res.symbols[tname] = SymbolInfo(
            name=tname,
            kind="type",
            type_str=format_type_spec(tspec),
            fields=f_list,
            line=tspec.line,
        )

    # 2. Registrar subprogramas conocidos
    sub_arity: Dict[str, Tuple[int, SubprogramDecl]] = {}
    for sub in prog.subprograms:
        n_params = sum(len(pg.names) for pg in sub.params)
        sub_arity[sub.name] = (n_params, sub)
        for nested in sub.nested_subprograms:
            nn = sum(len(pg.names) for pg in nested.params)
            sub_arity[nested.name] = (nn, nested)

        sig_parts = []
        for pg in sub.params:
            sig_parts.append(f"{pg.mode} {', '.join(pg.names)}: {format_type_spec(pg.type_spec)}")
        ret_str = f" devuelve {format_type_spec(sub.return_type)}" if sub.is_function else ""
        kind_kw = "funcion" if sub.is_function else "procedimiento"
        res.symbols[sub.name] = SymbolInfo(
            name=sub.name,
            kind="subprogram",
            type_str=f"{kind_kw} {sub.name}({'; '.join(sig_parts)}){ret_str}",
            line=sub.line,
        )

    # 3. Analizar cada subprograma con cuerpo
    const_names = {cd.name for cd in prog.consts} | {"MAX", "maxNum", "M", "N"}

    for sub in prog.subprograms:
        if sub.is_forward_only:
            continue
        _analyze_subprogram(sub, type_map, resolve_tspec, sub_arity, const_names, res)
        for nested in sub.nested_subprograms:
            if not nested.is_forward_only:
                _analyze_subprogram(nested, type_map, resolve_tspec, sub_arity, const_names, res)

    return res


def _analyze_subprogram(
    sub: SubprogramDecl,
    type_map: Dict[str, TypeSpec],
    resolve_tspec,
    sub_arity: Dict[str, Tuple[int, SubprogramDecl]],
    global_consts: Set[str],
    res: AnalysisResult,
) -> None:
    local_vars: Dict[str, Tuple[str, TypeSpec, int]] = {}  # name -> (mode, tspec, decl_line)
    used_vars: Set[str] = set()
    assigned_vars: Set[str] = set()

    for cd in sub.consts:
        global_consts.add(cd.name)

    for pg in sub.params:
        for pname in pg.names:
            local_vars[pname] = (pg.mode, pg.type_spec, pg.line)
            f_list = res.record_fields.get(pg.type_spec.name or "", [])
            if f_list:
                res.var_to_record[pname] = pg.type_spec.name or ""
            res.symbols[pname] = SymbolInfo(
                name=pname,
                kind="param",
                mode=pg.mode,
                type_str=format_type_spec(pg.type_spec),
                fields=f_list,
                line=pg.line,
            )

    for vd in sub.vars:
        for vname in vd.names:
            local_vars[vname] = ("local", vd.type_spec, vd.line)
            f_list = res.record_fields.get(vd.type_spec.name or "", [])
            if f_list:
                res.var_to_record[vname] = vd.type_spec.name or ""
            res.symbols[vname] = SymbolInfo(
                name=vname,
                kind="var",
                mode="variable local",
                type_str=format_type_spec(vd.type_spec),
                fields=f_list,
                line=vd.line,
            )

    has_return = [False]

    def get_expr_type(expr: Expr) -> Optional[TypeSpec]:
        if isinstance(expr, VarExpr):
            if expr.name in local_vars:
                return local_vars[expr.name][1]
            return None
        if isinstance(expr, DerefExpr):
            pt = resolve_tspec(get_expr_type(expr.ptr))
            if pt and pt.kind == "pointer":
                return pt.target
            return None
        if isinstance(expr, FieldAccessExpr):
            ot = resolve_tspec(get_expr_type(expr.obj))
            if ot and ot.kind == "record":
                for fnames, ft in ot.fields:
                    if expr.field_name in fnames:
                        return ft
            return None
        return None

    def check_expr(expr: Expr, is_write_target: bool = False) -> None:
        if isinstance(expr, Literal):
            return

        if isinstance(expr, VarExpr):
            nm = expr.name
            if is_write_target:
                assigned_vars.add(nm)
            else:
                used_vars.add(nm)
            if nm not in local_vars and nm not in global_consts and nm not in sub_arity and nm not in BUILTIN_FUNCS:
                res.diagnostics.append(
                    DiagnosticItem(
                        line=expr.line,
                        col=expr.col,
                        end_col=expr.col + len(nm),
                        severity=SEVERITY_ERROR,
                        message=f"La variable '{nm}' no está declarada en 'variables' ni en los parámetros de '{sub.name}'.",
                        code="VAR_NO_DECLARADA",
                    )
                )
            return

        if isinstance(expr, DerefExpr):
            check_expr(expr.ptr, is_write_target=False)
            pt = resolve_tspec(get_expr_type(expr.ptr))
            if pt is not None and pt.kind != "pointer":
                res.diagnostics.append(
                    DiagnosticItem(
                        line=expr.line,
                        col=expr.col,
                        end_col=expr.col + 1,
                        severity=SEVERITY_ERROR,
                        message=f"El operador '↑' ('^') solo puede aplicarse a un puntero, pero el operando es de tipo '{format_type_spec(pt)}'.",
                        code="DEREF_NO_PUNTERO",
                    )
                )
            return

        if isinstance(expr, FieldAccessExpr):
            check_expr(expr.obj, is_write_target=False)
            obj_ts = get_expr_type(expr.obj)
            resolved_obj = resolve_tspec(obj_ts)
            if resolved_obj is not None:
                if resolved_obj.kind == "pointer":
                    res.diagnostics.append(
                        DiagnosticItem(
                            line=expr.line,
                            col=expr.col,
                            end_col=expr.col + len(expr.field_name),
                            severity=SEVERITY_ERROR,
                            message=f"Falta desreferenciar el puntero con '↑' ('^') antes de '.{expr.field_name}'. Escribe '↑.{expr.field_name}' (o '^.{expr.field_name}').",
                            code="FALTA_FLECHA",
                        )
                    )
                elif resolved_obj.kind == "record":
                    valid_fields = {fn for fns, _ in resolved_obj.fields for fn in fns}
                    if expr.field_name not in valid_fields:
                        avail = ", ".join(sorted(valid_fields))
                        res.diagnostics.append(
                            DiagnosticItem(
                                line=expr.line,
                                col=expr.col,
                                end_col=expr.col + len(expr.field_name),
                                severity=SEVERITY_ERROR,
                                message=f"El registro no tiene ningún campo llamado '{expr.field_name}' (campos válidos: {avail}).",
                                code="CAMPO_INEXISTENTE",
                            )
                        )
            return

        if isinstance(expr, IndexExpr):
            check_expr(expr.collection, is_write_target=False)
            check_expr(expr.index, is_write_target=False)
            if expr.end_index is not None:
                check_expr(expr.end_index, is_write_target=False)
            return

        if isinstance(expr, UnaryOp):
            check_expr(expr.operand, is_write_target=False)
            return

        if isinstance(expr, BinaryOp):
            # ¡Detector estático de la trampa de examen: usar `and` / `or` delante de `p^.dato`!
            if expr.op in ("and", "or") and _expr_contains_deref(expr.right):
                better = "andthen" if expr.op == "and" else "orelse"
                res.diagnostics.append(
                    DiagnosticItem(
                        line=expr.line,
                        col=expr.col,
                        end_col=expr.col + len(expr.op),
                        severity=SEVERITY_WARNING,
                        message=f"Trampa de examen: has usado '{expr.op}' y el operando derecho desreferencia un puntero ('↑'/'^'). "
                        f"Usa '{better}' para garantizar evaluación en cortocircuito cuando el puntero sea 'nil'.",
                        code="CORTOCIRCUITO",
                    )
                )
            check_expr(expr.left, is_write_target=False)
            check_expr(expr.right, is_write_target=False)
            return

        if isinstance(expr, CallExpr):
            check_call(expr.name, expr.args, expr.line, expr.col)
            return

    def check_call(name: str, args: List[Expr], line: int, col: int) -> None:
        if name == "nuevoDato" and len(args) == 1 and isinstance(args[0], VarExpr):
            assigned_vars.add(args[0].name)
        for a in args:
            if isinstance(a, VarExpr):
                used_vars.add(a.name)
                # Si se pasa a un subprograma como `sal` o `e/s`, cuenta también como asignada
                assigned_vars.add(a.name)
            check_expr(a, is_write_target=False)

        if name in sub_arity:
            expected_n, target_sub = sub_arity[name]
            if len(args) != expected_n:
                res.diagnostics.append(
                    DiagnosticItem(
                        line=line,
                        col=col,
                        end_col=col + len(name),
                        severity=SEVERITY_ERROR,
                        message=f"'{name}' espera {expected_n} argumento(s), pero se le pasan {len(args)}.",
                        code="ARIDAD",
                    )
                )
            else:
                formal_modes = [pg.mode for pg in target_sub.params for _ in pg.names]
                formal_names = [pn for pg in target_sub.params for pn in pg.names]
                for arg_e, fmode, fname in zip(args, formal_modes, formal_names):
                    if fmode in ("sal", "e/s") and not isinstance(
                        arg_e, (VarExpr, FieldAccessExpr, DerefExpr, IndexExpr)
                    ):
                        res.diagnostics.append(
                            DiagnosticItem(
                                line=arg_e.line,
                                col=arg_e.col,
                                end_col=arg_e.col + 4,
                                severity=SEVERITY_ERROR,
                                message=f"El parámetro '{fname}' de '{name}' es de modo '{fmode}': no puedes pasarle un literal (0, nil...) ni una expresión; debes pasar una variable.",
                                code="MODO_REFERENCIA",
                            )
                        )
        elif name in BUILTIN_FUNCS:
            expected_n, _ = BUILTIN_FUNCS[name]
            if len(args) != expected_n and name not in ("max", "min", "maximo", "minimo"):
                res.diagnostics.append(
                    DiagnosticItem(
                        line=line,
                        col=col,
                        end_col=col + len(name),
                        severity=SEVERITY_ERROR,
                        message=f"La primitiva '{name}' espera {expected_n} argumento(s), pero recibió {len(args)}.",
                        code="ARIDAD",
                    )
                )
        else:
            res.diagnostics.append(
                DiagnosticItem(
                    line=line,
                    col=col,
                    end_col=col + len(name),
                    severity=SEVERITY_ERROR,
                    message=f"El procedimiento o función '{name}' no está definido.",
                    code="SUB_NO_DEFINIDO",
                )
            )

    def check_stmts(stmts: List[Stmt]) -> None:
        for s in stmts:
            if isinstance(s, AssignStmt):
                check_expr(s.target, is_write_target=True)
                check_expr(s.value, is_write_target=False)
            elif isinstance(s, CallStmt):
                check_call(s.name, s.args, s.line, 1)
            elif isinstance(s, ReturnStmt):
                has_return[0] = True
                check_expr(s.value, is_write_target=False)
            elif isinstance(s, IfStmt):
                for b in s.branches:
                    check_expr(b.condition, is_write_target=False)
                    check_stmts(b.body)
                if s.else_body:
                    check_stmts(s.else_body)
            elif isinstance(s, WhileStmt):
                check_expr(s.condition, is_write_target=False)
                check_stmts(s.body)
            elif isinstance(s, ForStmt):
                assigned_vars.add(s.var_name)
                used_vars.add(s.var_name)
                check_expr(s.start_expr, is_write_target=False)
                check_expr(s.end_expr, is_write_target=False)
                check_stmts(s.body)
            elif isinstance(s, RepeatStmt):
                check_stmts(s.body)
                check_expr(s.condition, is_write_target=False)
            elif isinstance(s, SelectStmt):
                check_expr(s.expr, is_write_target=False)
                for c in s.cases:
                    for v1, v2 in c.values:
                        check_expr(v1, is_write_target=False)
                        if v2:
                            check_expr(v2, is_write_target=False)
                    check_stmts(c.body)
                if s.default_body:
                    check_stmts(s.default_body)

    check_stmts(sub.body)

    # Si el cuerpo aún está vacío (plantilla recién creada), no emitir avisos de variables sin usar
    if not sub.body:
        return

    if sub.is_function and not has_return[0]:
        res.diagnostics.append(
            DiagnosticItem(
                line=sub.line,
                col=1,
                end_col=20,
                severity=SEVERITY_ERROR,
                message=f"La función '{sub.name}' no contiene ninguna instrucción 'devuelve <expresion>'.",
                code="SIN_DEVUELVE",
            )
        )

    # Avisar de parámetros `sal` a los que jamás se les asigna valor en todo el procedimiento
    for pname, (pmode, _, pline) in local_vars.items():
        if pmode == "sal" and pname not in assigned_vars:
            res.diagnostics.append(
                DiagnosticItem(
                    line=pline,
                    col=1,
                    end_col=20,
                    severity=SEVERITY_WARNING,
                    message=f"Al parámetro de salida 'sal {pname}' no se le asigna valor en ningún punto de '{sub.name}'.",
                    code="SAL_SIN_ASIGNAR",
                )
            )
        elif pmode == "local" and pname not in used_vars and pname not in assigned_vars:
            res.diagnostics.append(
                DiagnosticItem(
                    line=pline,
                    col=1,
                    end_col=15,
                    severity=SEVERITY_HINT,
                    message=f"Variable local '{pname}' declarada pero no utilizada.",
                    code="VAR_NO_USADA",
                )
            )
