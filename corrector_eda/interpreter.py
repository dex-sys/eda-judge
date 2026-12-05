"""Intérprete del AST de Pseudocódigo EDA con semántica estricta de examen."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from .parser import (
    AssignStmt,
    BinaryOp,
    CallExpr,
    CallStmt,
    ConstDecl,
    DerefExpr,
    Expr,
    FieldAccessExpr,
    ForStmt,
    IfStmt,
    IndexExpr,
    Literal,
    ParamGroup,
    Program,
    RepeatStmt,
    ReturnStmt,
    SelectStmt,
    Stmt,
    SubprogramDecl,
    TypeDecl,
    TypeSpec,
    UnaryOp,
    VarDecl,
    VarExpr,
    WhileStmt,
)
from .heap import (
    EDARuntimeError,
    HeapNode,
    NIL_PTR,
    Pointer,
    RecordValue,
    UNINITIALIZED,
    VectorValue,
    VirtualHeap,
    clone_value_if_composite,
)


class _ReturnSignal(Exception):
    def __init__(self, value: Any):
        self.value = value


@dataclass
class RefCell:
    """Celda de referencia (L-value) para variables y paso de parámetros `sal` / `e/s`."""

    getter: Callable[[], Any]
    setter: Callable[[Any], None]
    description: str = ""
    target_type: Optional[TypeSpec] = None


class BuiltinStack:
    """Implementación interna para ejercicios que usan el TAD `pila` abstracto."""

    def __init__(self, items: Optional[List[Any]] = None):
        # En la notación de la asignatura, la cima se muestra a la izquierda: [cima, ..., fondo>
        # Internamente almacenamos el fondo al principio y la cima al final de la lista python
        self.items: List[Any] = list(items) if items else []

    def clone(self) -> "BuiltinStack":
        return BuiltinStack(list(self.items))

    def __repr__(self) -> str:
        top_first = list(reversed(self.items))
        return f"[{', '.join(repr(x) for x in top_first)}>"


class BuiltinQueue:
    """Implementación interna para ejercicios que usan el TAD `cola` abstracto."""

    def __init__(self, items: Optional[List[Any]] = None):
        self.items: List[Any] = list(items) if items else []

    def clone(self) -> "BuiltinQueue":
        return BuiltinQueue(list(self.items))

    def __repr__(self) -> str:
        return f"Cola([{', '.join(repr(x) for x in self.items)}])"


class Frame:
    """Marco de activación de un procedimiento o función."""

    def __init__(self, name: str):
        self.name = name
        self.cells: Dict[str, RefCell] = {}
        self.types: Dict[str, TypeSpec] = {}
        self.modes: Dict[str, str] = {}  # 'local', 'ent', 'sal', 'e/s', 'const'
        self.sal_written: Dict[str, bool] = {}

    def define_local(self, name: str, initial_val: Any, tspec: Optional[TypeSpec], mode: str = "local") -> None:
        box = [initial_val]

        def _get() -> Any:
            return box[0]

        def _set(val: Any) -> None:
            box[0] = clone_value_if_composite(val)

        self.cells[name] = RefCell(getter=_get, setter=_set, description=name, target_type=tspec)
        if tspec:
            self.types[name] = tspec
        self.modes[name] = mode

    def define_ref(self, name: str, cell: RefCell, tspec: Optional[TypeSpec], mode: str) -> None:
        if mode == "sal":
            self.sal_written[name] = False

            def _get() -> Any:
                return cell.getter()

            def _set(val: Any) -> None:
                self.sal_written[name] = True
                cell.setter(val)

            self.cells[name] = RefCell(getter=_get, setter=_set, description=name, target_type=tspec)
        else:
            self.cells[name] = cell
        if tspec:
            self.types[name] = tspec
        self.modes[name] = mode


class Interpreter:
    """Evaluador paso a paso del AST con soporte de traza y auditoría de memoria."""

    def __init__(
        self,
        program: Program,
        source: str = "",
        max_steps: int = 250_000,
        trace_callback: Optional[Callable[[str, int, Frame, VirtualHeap], None]] = None,
    ):
        self.program = program
        self.source_lines = source.splitlines() if source else []
        self.max_steps = max_steps
        self.trace_callback = trace_callback

        self.heap = VirtualHeap()
        self.steps_executed = 0
        self.call_count = 0
        self.max_recursion_depth = 0
        self.current_depth = 0

        self.global_consts: Dict[str, Any] = {"MAX": 100, "maxNum": 100, "M": 23, "N": 50}
        self.type_defs: Dict[str, TypeSpec] = {}
        self.subprograms: Dict[str, SubprogramDecl] = {}

        self._register_program(program)

    def _register_program(self, prog: Program) -> None:
        for td in prog.types:
            self.type_defs[td.name] = td.type_spec
        for sub in prog.subprograms:
            for td in sub.types:
                if td.name not in self.type_defs:
                    self.type_defs[td.name] = td.type_spec
            if not sub.is_forward_only:
                self.subprograms[sub.name] = sub
            elif sub.name not in self.subprograms:
                self.subprograms[sub.name] = sub
        # Evaluar constantes globales
        dummy_frame = Frame("<global>")
        for cd in prog.consts:
            self.global_consts[cd.name] = self.eval_expr(cd.value, dummy_frame)
        for sub in prog.subprograms:
            for cd in sub.consts:
                if cd.name not in self.global_consts:
                    self.global_consts[cd.name] = self.eval_expr(cd.value, dummy_frame)

    def resolve_type(self, tspec: Optional[TypeSpec]) -> Optional[TypeSpec]:
        seen = set()
        cur = tspec
        while cur is not None and cur.kind == "named" and cur.name in self.type_defs:
            if cur.name in seen:
                break
            seen.add(cur.name)
            cur = self.type_defs[cur.name]
        return cur

    def default_value_for_type(self, tspec: Optional[TypeSpec], frame: Optional[Frame] = None) -> Any:
        if tspec is None:
            return UNINITIALIZED
        resolved = self.resolve_type(tspec)
        if resolved is None:
            return UNINITIALIZED
        if resolved.kind == "pointer":
            tname = resolved.target.name if resolved.target and resolved.target.kind == "named" else "nodo"
            return Pointer(None, tname)
        if resolved.kind == "record":
            rec_name = tspec.name if tspec.kind == "named" and tspec.name else "registro"
            fields: Dict[str, Any] = {}
            for fnames, ftype in resolved.fields:
                for fn in fnames:
                    f_res = self.resolve_type(ftype)
                    if f_res and f_res.kind == "pointer":
                        tname = f_res.target.name if f_res.target and f_res.target.kind == "named" else "nodo"
                        fields[fn] = Pointer(None, tname)
                    elif f_res and f_res.kind in ("record", "vector"):
                        fields[fn] = self.default_value_for_type(ftype, frame)
                    else:
                        fields[fn] = UNINITIALIZED
            return RecordValue(rec_name, fields)
        if resolved.kind == "vector":
            f = frame or Frame("<type>")
            low = self.eval_expr(resolved.bounds[0], f) if resolved.bounds else 1
            high = self.eval_expr(resolved.bounds[1], f) if resolved.bounds else 100
            return VectorValue(low, high, lambda: self.default_value_for_type(resolved.elem_type, f))
        if resolved.kind == "named":
            nm = (resolved.name or "").lower()
            if nm == "pila":
                return BuiltinStack()
            if nm == "cola":
                return BuiltinQueue()
            if nm == "cadena":
                return ""
        return UNINITIALIZED

    def step_tick(self, line: int) -> None:
        self.steps_executed += 1
        if self.steps_executed > self.max_steps:
            raise EDARuntimeError(
                "BUCLE_INFINITO_O_COSTE_EXCESIVO",
                f"Se superó el límite máximo de {self.max_steps} pasos en la línea {line}.",
                line=line,
                hint="Probable bucle infinito: revisa que siempre avances el puntero en todas las ramas del 'mientrasQue' "
                "y que no hayas creado un ciclo circular al reenganchar '.sig'.",
            )

    # =================================================================
    # Resolución de L-values (Referencias para asignación y paso e/s)
    # =================================================================

    def resolve_lvalue(self, expr: Expr, frame: Frame, for_write: bool = False) -> RefCell:
        if isinstance(expr, VarExpr):
            name = expr.name
            if name not in frame.cells:
                raise EDARuntimeError(
                    "VARIABLE_NO_DECLARADA",
                    f"La variable '{name}' no ha sido declarada en la sección 'variables' ni en los parámetros.",
                    line=expr.line,
                    hint=f"Añade '{name}' en el bloque 'variables' de '{frame.name}'.",
                )
            return frame.cells[name]

        if isinstance(expr, DerefExpr):
            ptr_val = self.eval_expr(expr.ptr, frame)
            node = self.heap.deref(ptr_val, expr.line)

            def _get() -> Any:
                if node.freed:
                    raise EDARuntimeError(
                        "USO_TRAS_DISPONER",
                        f"El {node.summary()} ya fue liberado con disponer().",
                        line=expr.line,
                    )
                return node.value

            def _set(val: Any) -> None:
                if node.freed:
                    raise EDARuntimeError(
                        "USO_TRAS_DISPONER",
                        f"El {node.summary()} ya fue liberado con disponer().",
                        line=expr.line,
                    )
                node.value = clone_value_if_composite(val)

            return RefCell(getter=_get, setter=_set, description=f"#{node.node_id}↑")

        if isinstance(expr, FieldAccessExpr):
            # Detectar el error clásico: escribir `p.dato` en lugar de `p↑.dato` cuando `p` es puntero
            obj_val = self.eval_expr(expr.obj, frame)
            if isinstance(obj_val, Pointer):
                raise EDARuntimeError(
                    "FALTA_FLECHA_PUNTERO",
                    f"Intentaste acceder a '.{expr.field_name}' directamente sobre un puntero sin desreferenciarlo.",
                    line=expr.line,
                    hint=f"En EDA hay que desreferenciar el puntero antes del punto: escribe '↑.{expr.field_name}' (o '^.{expr.field_name}').",
                )
            if not isinstance(obj_val, RecordValue):
                raise EDARuntimeError(
                    "ACCESO_CAMPO_NO_REGISTRO",
                    f"No se puede acceder al campo '.{expr.field_name}' sobre un valor que no es un registro ({obj_val!r}).",
                    line=expr.line,
                )
            fld = expr.field_name
            # Obtener el tipo declarado del campo si se conoce
            field_tspec: Optional[TypeSpec] = None
            rec_tspec = self.type_defs.get(obj_val.type_name)
            if rec_tspec and rec_tspec.kind == "record":
                for fnames, ft in rec_tspec.fields:
                    if fld in fnames:
                        field_tspec = ft
                        break

            def _get_f() -> Any:
                return obj_val.get_field(fld, expr.line)

            def _set_f(val: Any) -> None:
                obj_val.set_field(fld, val, expr.line)

            return RefCell(
                getter=_get_f,
                setter=_set_f,
                description=f"{obj_val.type_name}.{fld}",
                target_type=field_tspec,
            )

        if isinstance(expr, IndexExpr) and expr.end_index is None:
            col_val = self.eval_expr(expr.collection, frame)
            idx_val = self.eval_expr(expr.index, frame)
            if isinstance(col_val, VectorValue):
                elem_tspec: Optional[TypeSpec] = None

                def _get_v() -> Any:
                    return col_val.get_item(idx_val, expr.line)

                def _set_v(val: Any) -> None:
                    col_val.set_item(idx_val, val, expr.line)

                return RefCell(
                    getter=_get_v,
                    setter=_set_v,
                    description=f"vector[{idx_val!r}]",
                    target_type=elem_tspec,
                )
            if isinstance(col_val, str):
                # Si es una cadena como L-value (p.ej. c[i] := 'a')
                parent_cell = self.resolve_lvalue(expr.collection, frame, for_write=True)

                def _get_s() -> Any:
                    s = parent_cell.getter()
                    i = int(idx_val)
                    if i < 1 or i > len(s):
                        raise EDARuntimeError(
                            "INDICE_CADENA_FUERA_DE_RANGO",
                            f"Índice de cadena {i} fuera de rango [1..{len(s)}].",
                            line=expr.line,
                        )
                    return s[i - 1]

                def _set_s(val: Any) -> None:
                    s = parent_cell.getter()
                    i = int(idx_val)
                    if i < 1 or i > len(s):
                        raise EDARuntimeError(
                            "INDICE_CADENA_FUERA_DE_RANGO",
                            f"Índice de cadena {i} fuera de rango [1..{len(s)}].",
                            line=expr.line,
                        )
                    parent_cell.setter(s[: i - 1] + str(val)[0] + s[i:])

                return RefCell(getter=_get_s, setter=_set_s, description=f"cadena[{idx_val}]")

        raise EDARuntimeError(
            "LVALUE_INVALIDO",
            "La expresión de la izquierda no es una ubicación de memoria modificable (variable, campo o casilla).",
            line=expr.line,
        )

    # =================================================================
    # Evaluación de Expresiones
    # =================================================================

    def eval_expr(self, expr: Expr, frame: Frame) -> Any:
        self.step_tick(expr.line)

        if isinstance(expr, Literal):
            if expr.lit_type == "nil":
                return NIL_PTR
            return expr.value

        if isinstance(expr, VarExpr):
            name = expr.name
            if name in frame.cells:
                val = frame.cells[name].getter()
                if val is UNINITIALIZED:
                    raise EDARuntimeError(
                        "VARIABLE_NO_INICIALIZADA",
                        f"Se intentó leer la variable '{name}' antes de asignarle ningún valor.",
                        line=expr.line,
                        hint=f"Asegúrate de inicializar '{name}' antes de usarla en una expresión o condición.",
                    )
                return val
            if name in self.global_consts:
                return self.global_consts[name]
            # Si es una llamada a función sin argumentos y sin paréntesis
            if name in self.subprograms and self.subprograms[name].is_function:
                return self.invoke_subprogram(name, [], frame, expr.line)
            raise EDARuntimeError(
                "IDENTIFICADOR_DESCONOCIDO",
                f"El identificador '{name}' no está declarado.",
                line=expr.line,
            )

        if isinstance(expr, DerefExpr):
            ptr_val = self.eval_expr(expr.ptr, frame)
            node = self.heap.deref(ptr_val, expr.line)
            return node.value

        if isinstance(expr, FieldAccessExpr):
            obj_val = self.eval_expr(expr.obj, frame)
            if isinstance(obj_val, Pointer):
                raise EDARuntimeError(
                    "FALTA_FLECHA_PUNTERO",
                    f"Intentaste acceder a '.{expr.field_name}' directamente sobre un puntero sin '↑' ('^').",
                    line=expr.line,
                    hint=f"Escribe '↑.{expr.field_name}' (o '^.{expr.field_name}') para acceder al campo del nodo apuntado.",
                )
            if not isinstance(obj_val, RecordValue):
                raise EDARuntimeError(
                    "ACCESO_CAMPO_NO_REGISTRO",
                    f"Intento de acceder al campo '.{expr.field_name}' sobre {obj_val!r}.",
                    line=expr.line,
                )
            return obj_val.get_field(expr.field_name, expr.line)

        if isinstance(expr, IndexExpr):
            col_val = self.eval_expr(expr.collection, frame)
            idx1 = self.eval_expr(expr.index, frame)
            if expr.end_index is not None:
                idx2 = self.eval_expr(expr.end_index, frame)
                if not isinstance(col_val, str):
                    raise EDARuntimeError(
                        "SUBCADENA_SOBRE_NO_CADENA",
                        "La notación de subrango [a..b] solo es aplicable a cadenas.",
                        line=expr.line,
                    )
                i1, i2 = int(idx1), int(idx2)
                if i1 > i2:
                    return ""
                if i1 < 1 or i2 > len(col_val):
                    raise EDARuntimeError(
                        "INDICE_CADENA_FUERA_DE_RANGO",
                        f"Subcadena [{i1}..{i2}] fuera de rango para cadena de longitud {len(col_val)} ({col_val!r}).",
                        line=expr.line,
                    )
                return col_val[i1 - 1 : i2]
            else:
                if isinstance(col_val, str):
                    i1 = int(idx1)
                    if i1 < 1 or i1 > len(col_val):
                        raise EDARuntimeError(
                            "INDICE_CADENA_FUERA_DE_RANGO",
                            f"Índice de cadena [{i1}] fuera de rango para {col_val!r} (longitud {len(col_val)}).",
                            line=expr.line,
                            hint="En EDA las cadenas se indexan desde 1 hasta long(c).",
                        )
                    return col_val[i1 - 1]
                if isinstance(col_val, VectorValue):
                    return col_val.get_item(idx1, expr.line)
                raise EDARuntimeError(
                    "INDEXACION_INVALIDA",
                    f"No se puede indexar con '[...]' un valor de tipo {type(col_val).__name__}.",
                    line=expr.line,
                )

        if isinstance(expr, UnaryOp):
            val = self.eval_expr(expr.operand, frame)
            if expr.op == "-":
                return -val
            if expr.op == "+":
                return +val
            if expr.op == "not":
                return not bool(val)

        if isinstance(expr, BinaryOp):
            op = expr.op

            # 1. Operadores con cortocircuito explícito (andthen / orelse)
            if op == "andthen":
                left_val = bool(self.eval_expr(expr.left, frame))
                if not left_val:
                    return False
                return bool(self.eval_expr(expr.right, frame))

            if op == "orelse":
                left_val = bool(self.eval_expr(expr.left, frame))
                if left_val:
                    return True
                return bool(self.eval_expr(expr.right, frame))

            # 2. Operadores lógicos SIN cortocircuito (and / or) -> ¡Evalúan AMBOS lados siempre!
            if op in ("and", "or"):
                left_val = bool(self.eval_expr(expr.left, frame))
                prev_ctx = self.heap.non_short_circuit_context
                # Si el lado izquierdo ya decidiría la condición, activamos el detector de trampa de examen
                if (op == "and" and not left_val) or (op == "or" and left_val):
                    self.heap.non_short_circuit_context = op
                try:
                    right_val = bool(self.eval_expr(expr.right, frame))
                finally:
                    self.heap.non_short_circuit_context = prev_ctx
                return (left_val and right_val) if op == "and" else (left_val or right_val)

            # 3. Operadores aritméticos y relacionales
            lval = self.eval_expr(expr.left, frame)
            rval = self.eval_expr(expr.right, frame)

            if op == "=":
                if isinstance(lval, Pointer) and isinstance(rval, Pointer):
                    return lval.node_id == rval.node_id
                return lval == rval
            if op == "≠":
                if isinstance(lval, Pointer) and isinstance(rval, Pointer):
                    return lval.node_id != rval.node_id
                return lval != rval
            if op == "<":
                return lval < rval
            if op == "≤":
                return lval <= rval
            if op == ">":
                return lval > rval
            if op == "≥":
                return lval >= rval
            if op == "+":
                if isinstance(lval, str) or isinstance(rval, str):
                    return str(lval) + str(rval)
                return lval + rval
            if op == "-":
                return lval - rval
            if op == "*":
                return lval * rval
            if op == "/":
                if rval == 0:
                    raise EDARuntimeError("DIVISION_POR_CERO", "División real por cero.", line=expr.line)
                return lval / rval
            if op == "div":
                if rval == 0:
                    raise EDARuntimeError("DIVISION_POR_CERO", "División entera (div) por cero.", line=expr.line)
                # En pseudocódigo / Ada / Pascal, div trunca hacia cero: (-7) div 2 = -3 o floor
                return int(lval // rval) if (lval >= 0) == (rval >= 0) else -int(abs(lval) // abs(rval))
            if op == "mod":
                if rval == 0:
                    raise EDARuntimeError("DIVISION_POR_CERO", "Módulo (mod) por cero.", line=expr.line)
                return lval % rval

        if isinstance(expr, CallExpr):
            return self.invoke_subprogram(expr.name, expr.args, frame, expr.line)

        raise EDARuntimeError("EXPRESION_DESCONOCIDA", f"Expresión no soportada: {expr!r}", line=expr.line)

    # =================================================================
    # Ejecución de Instrucciones (Statements)
    # =================================================================

    def exec_stmt_list(self, stmts: List[Stmt], frame: Frame) -> None:
        for s in stmts:
            self.exec_stmt(s, frame)

    def exec_stmt(self, stmt: Stmt, frame: Frame) -> None:
        self.step_tick(stmt.line)
        if self.trace_callback is not None:
            self.trace_callback("stmt", stmt.line, frame, self.heap)

        if isinstance(stmt, AssignStmt):
            rhs_val = self.eval_expr(stmt.value, frame)
            lhs_cell = self.resolve_lvalue(stmt.target, frame, for_write=True)
            lhs_cell.setter(rhs_val)
            return

        if isinstance(stmt, CallStmt):
            self.invoke_subprogram(stmt.name, stmt.args, frame, stmt.line)
            return

        if isinstance(stmt, ReturnStmt):
            val = self.eval_expr(stmt.value, frame)
            raise _ReturnSignal(val)

        if isinstance(stmt, IfStmt):
            for branch in stmt.branches:
                if bool(self.eval_expr(branch.condition, frame)):
                    self.exec_stmt_list(branch.body, frame)
                    return
            if stmt.else_body is not None:
                self.exec_stmt_list(stmt.else_body, frame)
            return

        if isinstance(stmt, WhileStmt):
            while bool(self.eval_expr(stmt.condition, frame)):
                self.exec_stmt_list(stmt.body, frame)
            return

        if isinstance(stmt, ForStmt):
            if stmt.var_name not in frame.cells:
                frame.define_local(stmt.var_name, 0, TypeSpec(kind="named", name="entero"))
            var_cell = frame.cells[stmt.var_name]
            start_v = self.eval_expr(stmt.start_expr, frame)
            end_v = self.eval_expr(stmt.end_expr, frame)

            # Soportar bucles 'para c := 'a' hasta 'z' hacer' además de enteros
            if isinstance(start_v, str) and isinstance(end_v, str) and len(start_v) == 1 and len(end_v) == 1:
                step = -1 if stmt.descending else 1
                cur_ord = ord(start_v)
                end_ord = ord(end_v)
                while (cur_ord >= end_ord) if stmt.descending else (cur_ord <= end_ord):
                    var_cell.setter(chr(cur_ord))
                    self.exec_stmt_list(stmt.body, frame)
                    cur_ord += step
            else:
                step = -1 if stmt.descending else 1
                cur_i = int(start_v)
                end_i = int(end_v)
                while (cur_i >= end_i) if stmt.descending else (cur_i <= end_i):
                    var_cell.setter(cur_i)
                    self.exec_stmt_list(stmt.body, frame)
                    cur_i += step
            return

        if isinstance(stmt, RepeatStmt):
            while True:
                self.exec_stmt_list(stmt.body, frame)
                if bool(self.eval_expr(stmt.condition, frame)):
                    break
            return

        if isinstance(stmt, SelectStmt):
            sel_val = self.eval_expr(stmt.expr, frame)
            for case in stmt.cases:
                matched = False
                for v1_expr, v2_expr in case.values:
                    v1 = self.eval_expr(v1_expr, frame)
                    if v2_expr is None:
                        if sel_val == v1:
                            matched = True
                            break
                    else:
                        v2 = self.eval_expr(v2_expr, frame)
                        if v1 <= sel_val <= v2:
                            matched = True
                            break
                if matched:
                    self.exec_stmt_list(case.body, frame)
                    return
            if stmt.default_body is not None:
                self.exec_stmt_list(stmt.default_body, frame)
            return

    # =================================================================
    # Invocación de Subprogramas y Primitivas Predefinidas
    # =================================================================

    def invoke_subprogram(self, name: str, args: List[Expr], caller_frame: Frame, line: int) -> Any:
        # 1. Primitivas de memoria dinámica: nuevoDato y disponer
        if name == "nuevoDato":
            if len(args) != 1:
                raise EDARuntimeError("ARGUMENTOS_INVALIDOS", "nuevoDato(p) recibe exactamente 1 argumento.", line=line)
            cell = self.resolve_lvalue(args[0], caller_frame, for_write=True)
            # Determinar el tipo de registro al que apunta `p`
            ptr_tspec = self.resolve_type(cell.target_type)
            target_rec_name = "nodo"
            rec_tspec: Optional[TypeSpec] = None
            if ptr_tspec and ptr_tspec.kind == "pointer" and ptr_tspec.target:
                if ptr_tspec.target.kind == "named" and ptr_tspec.target.name:
                    target_rec_name = ptr_tspec.target.name
                rec_tspec = self.resolve_type(ptr_tspec.target)
            if rec_tspec is None:
                # Si no tenía tipo directo en la celda, buscar el primer registro definido en el programa
                for tname, td in self.type_defs.items():
                    r = self.resolve_type(td)
                    if r and r.kind == "record":
                        target_rec_name = tname
                        rec_tspec = r
                        break
            rec_val = self.default_value_for_type(
                TypeSpec(kind="named", name=target_rec_name) if target_rec_name in self.type_defs else rec_tspec,
                caller_frame,
            )
            new_ptr = self.heap.allocate(target_rec_name, rec_val, line=line, is_initial=False)
            cell.setter(new_ptr)
            return None

        if name == "disponer":
            if len(args) != 1:
                raise EDARuntimeError("ARGUMENTOS_INVALIDOS", "disponer(p) recibe exactamente 1 argumento.", line=line)
            ptr_val = self.eval_expr(args[0], caller_frame)
            self.heap.free(ptr_val, line=line)
            return None

        # 2. Funciones auxiliares predefinidas del lenguaje (long, max, min, abs, ord, car)
        if name == "long":
            if len(args) != 1:
                raise EDARuntimeError("ARGUMENTOS_INVALIDOS", "long(c) recibe 1 cadena.", line=line)
            s = self.eval_expr(args[0], caller_frame)
            return len(str(s))

        if name in ("max", "maximo", "máximo"):
            vals = [self.eval_expr(a, caller_frame) for a in args]
            return max(vals)

        if name in ("min", "minimo", "mínimo"):
            vals = [self.eval_expr(a, caller_frame) for a in args]
            return min(vals)

        if name in ("abs", "valorAbsoluto"):
            return abs(self.eval_expr(args[0], caller_frame))

        if name == "ord":
            c = str(self.eval_expr(args[0], caller_frame))
            return ord(c[0]) if c else 0

        if name in ("car", "chr"):
            return chr(int(self.eval_expr(args[0], caller_frame)))

        # 3. Si existe un subprograma definido por el usuario, tiene prioridad sobre los TADs predefinidos
        if name in self.subprograms and not self.subprograms[name].is_forward_only:
            return self._call_user_subprogram(self.subprograms[name], args, caller_frame, line)

        # 4. Operaciones de los TADs predefinidos (pila y cola)
        if self._is_builtin_tad_op(name):
            return self._exec_builtin_tad_op(name, args, caller_frame, line)

        raise EDARuntimeError(
            "SUBPROGRAMA_NO_DEFINIDO",
            f"El procedimiento o función '{name}' no está definido.",
            line=line,
            hint=f"Verifica que hayas escrito bien el nombre '{name}' o que hayas incluido el procedimiento auxiliar.",
        )

    def _is_builtin_tad_op(self, name: str) -> bool:
        return name in {
            "crearVacia",
            "pilaVacia",
            "colaVacia",
            "esVacia",
            "esPilaVacia",
            "esColaVacia",
            "apilar",
            "desapilar",
            "cima",
            "encolar",
            "desencolar",
            "primero",
        }

    def _exec_builtin_tad_op(self, name: str, args: List[Expr], caller_frame: Frame, line: int) -> Any:
        if name in ("crearVacia", "pilaVacia", "colaVacia"):
            cell = self.resolve_lvalue(args[0], caller_frame, for_write=True)
            cur = cell.getter()
            if isinstance(cur, BuiltinQueue) or name == "colaVacia":
                cell.setter(BuiltinQueue())
            else:
                cell.setter(BuiltinStack())
            return None

        if name in ("esVacia", "esPilaVacia", "esColaVacia"):
            obj = self.eval_expr(args[0], caller_frame)
            if isinstance(obj, (BuiltinStack, BuiltinQueue)):
                return len(obj.items) == 0
            if isinstance(obj, Pointer):
                return obj.is_nil
            return False

        if name == "apilar":
            cell = self.resolve_lvalue(args[0], caller_frame, for_write=True)
            st = cell.getter()
            if not isinstance(st, BuiltinStack):
                st = BuiltinStack()
                cell.setter(st)
            elem = self.eval_expr(args[1], caller_frame)
            st.items.append(clone_value_if_composite(elem))
            return None

        if name == "desapilar":
            cell = self.resolve_lvalue(args[0], caller_frame, for_write=True)
            st = cell.getter()
            if not isinstance(st, BuiltinStack) or not st.items:
                raise EDARuntimeError("PILA_VACIA", "Se llamó a desapilar(p) sobre una pila vacía.", line=line)
            st.items.pop()
            return None

        if name == "cima":
            st = self.eval_expr(args[0], caller_frame)
            if not isinstance(st, BuiltinStack) or not st.items:
                raise EDARuntimeError("PILA_VACIA", "Se llamó a cima(p) sobre una pila vacía.", line=line)
            return st.items[-1]

        if name == "encolar":
            cell = self.resolve_lvalue(args[0], caller_frame, for_write=True)
            q = cell.getter()
            if not isinstance(q, BuiltinQueue):
                q = BuiltinQueue()
                cell.setter(q)
            elem = self.eval_expr(args[1], caller_frame)
            q.items.append(clone_value_if_composite(elem))
            return None

        if name == "desencolar":
            cell = self.resolve_lvalue(args[0], caller_frame, for_write=True)
            q = cell.getter()
            if not isinstance(q, BuiltinQueue) or not q.items:
                raise EDARuntimeError("COLA_VACIA", "Se llamó a desencolar(c) sobre una cola vacía.", line=line)
            q.items.pop(0)
            return None

        if name == "primero":
            q = self.eval_expr(args[0], caller_frame)
            if not isinstance(q, BuiltinQueue) or not q.items:
                raise EDARuntimeError("COLA_VACIA", "Se llamó a primero(c) sobre una cola vacía.", line=line)
            return q.items[0]

        return None

    def _call_user_subprogram(
        self,
        sub: SubprogramDecl,
        args: List[Expr],
        caller_frame: Frame,
        line: int,
    ) -> Any:
        # Aplanar lista de parámetros formales
        formal_params: List[Tuple[str, str, TypeSpec]] = []
        for pg in sub.params:
            for pname in pg.names:
                formal_params.append((pname, pg.mode, pg.type_spec))

        if len(args) != len(formal_params):
            raise EDARuntimeError(
                "NUMERO_ARGUMENTOS_INCORRECTO",
                f"'{sub.name}' esperaba {len(formal_params)} argumento(s), pero recibió {len(args)}.",
                line=line,
            )

        callee_frame = Frame(sub.name)

        # Registrar subprogramas anidados si los hubiera
        for nested in sub.nested_subprograms:
            self.subprograms[nested.name] = nested

        # Enlazar parámetros según su modo ('ent', 'sal', 'e/s')
        for arg_expr, (pname, mode, ptspec) in zip(args, formal_params):
            if mode == "ent":
                val = self.eval_expr(arg_expr, caller_frame)
                callee_frame.define_local(pname, clone_value_if_composite(val), ptspec, mode="ent")
            elif mode in ("sal", "e/s"):
                try:
                    ref_cell = self.resolve_lvalue(arg_expr, caller_frame, for_write=True)
                except EDARuntimeError as err:
                    if err.category == "LVALUE_INVALIDO":
                        raise EDARuntimeError(
                            "LITERAL_EN_PARAMETRO_ES_O_SAL",
                            f"En la llamada a '{sub.name}', el parámetro '{pname}' es de modo '{mode}', "
                            "por lo que no puedes pasarle un literal (como 0 o nil) ni una expresión.",
                            line=line,
                            hint=f"En EDA un parámetro '{mode}' se pasa por referencia: debes declarar una variable en 'variables' y pasar esa variable.",
                        )
                    raise
                ref_cell.target_type = ptspec
                callee_frame.define_ref(pname, ref_cell, ptspec, mode=mode)

        # Inicializar variables locales declaradas en `variables`
        for vd in sub.vars:
            for vname in vd.names:
                init_val = self.default_value_for_type(vd.type_spec, callee_frame)
                callee_frame.define_local(vname, init_val, vd.type_spec, mode="local")

        self.call_count += 1
        self.current_depth += 1
        if self.current_depth > self.max_recursion_depth:
            self.max_recursion_depth = self.current_depth

        try:
            self.exec_stmt_list(sub.body, callee_frame)
        except _ReturnSignal as ret:
            return ret.value
        finally:
            self.current_depth -= 1

        if sub.is_function:
            raise EDARuntimeError(
                "FUNCION_SIN_DEVUELVE",
                f"La función '{sub.name}' terminó su ejecución sin ejecutar ninguna instrucción 'devuelve'.",
                line=sub.line,
                hint="Asegúrate de que TODOS los caminos posibles de una función (incluido el caso base) tengan un 'devuelve'.",
            )
        return None
