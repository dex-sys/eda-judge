"""Motor de corrección automática, diagnóstico pedagógico y cálculo de nota de examen EDA."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from .catalog import ExerciseInfo
from .heap import EDARuntimeError, HeapAuditReport, Pointer, UNINITIALIZED, VirtualHeap
from .interpreter import Frame, Interpreter
from .lexer import EDASyntaxError
from .parser import CallExpr,CallStmt, Program, SubprogramDecl, TypeSpec, VarExpr, parse_source
from .structures import (
    StructuralAnomaly,
    build_value_for_param,
    format_structure_human,
    serialize_runtime_value,
)
from .test_suites import TestCaseSpec, get_test_suite


@dataclass
class SingleTestResult:
    test_spec: TestCaseSpec
    passed_values: bool = False
    passed_memory: bool = True
    passed_inplace: bool = True
    runtime_error: Optional[str] = None
    structural_error: Optional[str] = None
    uninitialized_sal: List[str] = field(default_factory=list)
    mismatches: List[Tuple[str, Any, Any, str]] = field(default_factory=list)  # (param, expected, got, hint)
    leaked_summary: str = ""
    inplace_violation_summary: str = ""
    student_steps: int = 0
    oracle_steps: int = 0
    student_derefs: int = 0
    oracle_derefs: int = 0

    @property
    def fully_passed(self) -> bool:
        return (
            self.passed_values
            and self.passed_memory
            and self.passed_inplace
            and self.runtime_error is None
            and self.structural_error is None
            and not self.uninitialized_sal
        )


@dataclass
class GradingReport:
    exercise: ExerciseInfo
    syntax_ok: bool = True
    syntax_error_msg: str = ""
    signature_warnings: List[str] = field(default_factory=list)
    test_results: List[SingleTestResult] = field(default_factory=list)
    score_10: float = 0.0
    deductions: List[Tuple[float, str]] = field(default_factory=list)


def _execute_on_test(
    source_code: str,
    main_sub_name: str,
    test_spec: TestCaseSpec,
    signature_code: str = "",
    max_steps: int = 200_000,
    trace_callback=None,
) -> Tuple[Interpreter, Dict[str, Any], Dict[str, Any], HeapAuditReport]:
    """Ejecuta un subprograma sobre `test_spec` en un intérprete aislado y devuelve resultados + auditoría."""
    prog = parse_source(source_code)
    if signature_code:
        try:
            sig_prog = parse_source(signature_code)
            prog.consts = sig_prog.consts + prog.consts
            prog.types = sig_prog.types + prog.types
        except Exception:
            pass
    interp = Interpreter(prog, source=source_code, max_steps=max_steps, trace_callback=trace_callback)

    sub: Optional[SubprogramDecl] = None
    for s in prog.subprograms:
        if s.name == main_sub_name and not s.is_forward_only:
            sub = s
            break
    if sub is None:
        # Buscar coincidencia insensible a mayúsculas/acentos o el último con cuerpo
        for s in prog.subprograms:
            if s.name.lower() == main_sub_name.lower() and not s.is_forward_only:
                sub = s
                break
    if sub is None:
        non_empty = [s for s in prog.subprograms if not s.is_forward_only]
        if non_empty:
            sub = non_empty[-1]

    if sub is None:
        raise EDARuntimeError(
            "PROCEDIMIENTO_VACIO",
            f"No se encontró la implementación con bloque 'principio ... fin' para '{main_sub_name}'.",
            line=1,
            hint="Escribe tu algoritmo entre las palabras 'principio' y 'fin'.",
        )

    # Preparar el marco de llamada raíz
    caller_frame = Frame("<test_runner>")
    arg_exprs = []
    formal_params: List[Tuple[str, str, TypeSpec]] = []

    for pg in sub.params:
        for pname in pg.names:
            formal_params.append((pname, pg.mode, pg.type_spec))
            if pg.mode in ("ent", "e/s"):
                raw_in = test_spec.inputs.get(pname)
                val = build_value_for_param(raw_in, pg.type_spec, interp, is_circular=test_spec.is_circular)
                caller_frame.define_local(pname, val, pg.type_spec, mode="local")
            else:
                # Parámetro `sal`: empieza NO_INICIALIZADO para detectar olvidos en el caso base
                caller_frame.define_local(pname, UNINITIALIZED, pg.type_spec, mode="local")
            arg_exprs.append(VarExpr(name=pname, line=sub.line, col=1))

    ret_val = interp.invoke_subprogram(sub.name, arg_exprs, caller_frame, sub.line)

    # Recoger valores crudos y serializados de salida (`e/s`, `sal` y `devuelve`)
    raw_outputs: Dict[str, Any] = {}
    serialized_outputs: Dict[str, Any] = {}
    live_roots: List[Any] = []

    for pname, mode, ptspec in formal_params:
        v = caller_frame.cells[pname].getter()
        if mode in ("e/s", "sal"):
            raw_outputs[pname] = v
            live_roots.append(v)
            serialized_outputs[pname] = serialize_runtime_value(
                v, ptspec, interp, expect_circular=test_spec.is_circular
            )
        elif mode == "ent":
            # En parámetros `ent` que son punteros de solo lectura (ej. contar en un árbol o lista),
            # los nodos originales siguen siendo parte de la estructura de entrada viva
            live_roots.append(v)

    if sub.is_function:
        raw_outputs["devuelve"] = ret_val
        live_roots.append(ret_val)
        serialized_outputs["devuelve"] = serialize_runtime_value(
            ret_val, sub.return_type, interp, expect_circular=test_spec.is_circular
        )

    audit_report = interp.heap.audit(live_roots)
    return interp, raw_outputs, serialized_outputs, audit_report


def _diagnose_mismatch(param_name: str, expected: Any, got: Any) -> str:
    """Genera una pista pedagógica específica sin revelar la solución."""
    if got == "<NO_INICIALIZADO>":
        return (
            f"El parámetro de salida '{param_name}' terminó sin inicializar. "
            f"¿Olvidaste asignarle un valor (por ejemplo '{param_name} := nil' o '0') en el caso base?"
        )
    if isinstance(expected, list) and isinstance(got, list):
        if len(got) > len(expected) and got[: len(expected)] == expected and len(expected) > 0:
            return (
                f"Los primeros elementos de '{param_name}' son correctos ({expected}), pero arrastras nodos extra al final ({got[len(expected):]}). "
                "¿Olvidaste cerrar el último nodo poniendo 'ult↑.sig := nil' (o 'primero↑.sig := nil') al engancharlo?"
            )
        if len(expected) > 0 and len(got) == 0:
            return (
                f"'{param_name}' quedó vacía (nil) cuando debía tener {len(expected)} elemento(s). "
                "Revisa si actualizaste la cabeza real al final (ej. 'L := cent↑.sig') o las condiciones de inserción."
            )
        if len(expected) == 0 and len(got) > 0:
            return (
                f"'{param_name}' debía quedar vacía (nil), pero quedaron nodos: {got}. "
                "¿Avanzaste el puntero 'ant' después de borrar un nodo saltándote el siguiente?"
            )
        if sorted(str(x) for x in expected) == sorted(str(x) for x in got) and expected != got:
            return (
                f"'{param_name}' contiene los elementos correctos pero en orden invertido o desordenado. "
                "Recuerda que insertar por cabeza invierte el orden; usa un puntero al último ('ult') o recursión para conservar el orden."
            )
    return "Revisa la traza con './eda_judge.py trace' en este test para ver paso a paso cómo se mueven tus punteros."


def grade_submission(student_source: str, ex: ExerciseInfo) -> GradingReport:
    """Evalúa el código del alumno frente a la batería de pruebas y al oráculo oficial."""
    report = GradingReport(exercise=ex)
    source_lines = student_source.splitlines()

    # 1. Comprobación sintáctica
    try:
        student_prog = parse_source(student_source)
    except EDASyntaxError as syn_err:
        report.syntax_ok = False
        report.syntax_error_msg = syn_err.format_diagnostic()
        report.score_10 = 0.0
        return report

    # 2. Comprobación de firma frente al enunciado
    try:
        sig_prog = parse_source(ex.signature_code)
        if sig_prog.subprograms and student_prog.subprograms:
            expected_sub = sig_prog.subprograms[-1]
            student_sub = None
            for s in student_prog.subprograms:
                if s.name.lower() == expected_sub.name.lower() and not s.is_forward_only:
                    student_sub = s
                    break
            if student_sub is None:
                non_fwd = [s for s in student_prog.subprograms if not s.is_forward_only]
                if non_fwd:
                    student_sub = non_fwd[-1]
            if student_sub is None:
                report.syntax_ok = False
                report.syntax_error_msg = (
                    f"❌ El archivo solo contiene la cabecera de '{expected_sub.name}', pero falta el bloque 'principio ... fin' con tu solución."
                )
                return report

            exp_params = [(n, pg.mode) for pg in expected_sub.params for n in pg.names]
            stu_params = [(n, pg.mode) for pg in student_sub.params for n in pg.names]
            if len(exp_params) != len(stu_params):
                report.signature_warnings.append(
                    f"La cabecera oficial tiene {len(exp_params)} parámetro(s), pero tu subprograma tiene {len(stu_params)}."
                )
            else:
                for (en, emode), (sn, smode) in zip(exp_params, stu_params):
                    if emode != smode:
                        report.signature_warnings.append(
                            f"El parámetro '{sn}' tiene modo '{smode}', pero en el enunciado oficial es '{emode}'."
                        )
    except Exception:
        pass

    # 3. Ejecutar batería de tests comparando con el Oráculo Oficial
    suite = get_test_suite(ex)
    has_short_circuit_bug = False
    has_memory_leak = False
    has_inplace_violation = False
    has_uninit_sal = False
    has_dirty_tail_or_cycle = False
    has_high_complexity = False

    for tspec in suite:
        tres = SingleTestResult(test_spec=tspec)

        # Ejecutar Oráculo Oficial
        try:
            oracle_interp, oracle_raw, oracle_out, oracle_audit = _execute_on_test(
                ex.oracle_code, ex.main_subprogram_name, tspec, signature_code=ex.signature_code
            )
            tres.oracle_steps = oracle_interp.steps_executed
            tres.oracle_derefs = oracle_audit.deref_count
        except Exception as o_err:
            # Si un test sintético no aplica al precondicionamiento del oráculo, lo omitimos
            continue

        # Ejecutar Código del Alumno
        try:
            stu_interp, stu_raw, stu_out, stu_audit = _execute_on_test(
                student_source, ex.main_subprogram_name, tspec, signature_code=ex.signature_code
            )
            tres.student_steps = stu_interp.steps_executed
            tres.student_derefs = stu_audit.deref_count
        except EDARuntimeError as rt_err:
            tres.runtime_error = rt_err.format_diagnostic(source_lines)
            if rt_err.category == "CORTOCIRCUITO_EXAMEN":
                has_short_circuit_bug = True
            report.test_results.append(tres)
            continue
        except StructuralAnomaly as st_err:
            tres.structural_error = f"❌ ANOMALÍA ESTRUCTURAL: {st_err.message}\n    💡 Pista: {st_err.hint}"
            has_dirty_tail_or_cycle = True
            report.test_results.append(tres)
            continue

        # Verificar parámetros `sal` no inicializados (solo si el oráculo sí los inicializó)
        for k, v in stu_raw.items():
            if v is UNINITIALIZED and oracle_raw.get(k) is not UNINITIALIZED:
                tres.uninitialized_sal.append(k)
                has_uninit_sal = True

        # Comparar salidas con el Oráculo (ignorando parámetros condicionales que el oráculo dejó sin usar)
        all_match = True
        for k, exp_v in oracle_out.items():
            if oracle_raw.get(k) is UNINITIALIZED:
                continue
            got_v = stu_out.get(k, "<NO_ENCONTRADO>")
            if got_v != exp_v:
                all_match = False
                hint = _diagnose_mismatch(k, exp_v, got_v)
                if "arrastras nodos extra" in hint:
                    has_dirty_tail_or_cycle = True
                tres.mismatches.append((k, exp_v, got_v, hint))
        tres.passed_values = all_match and not tres.uninitialized_sal

        # Auditar fugas de memoria (comparando contra el comportamiento del oráculo)
        # Si el oráculo libera nodos y el alumno deja nodos inalcanzables sin disponer():
        if len(stu_audit.leaked_nodes) > len(oracle_audit.leaked_nodes):
            tres.passed_memory = False
            has_memory_leak = True
            leaked_Previews = ", ".join(n.summary() for n in stu_audit.leaked_nodes[:4])
            if len(stu_audit.leaked_nodes) > 4:
                leaked_Previews += f", ... ({len(stu_audit.leaked_nodes)} en total)"
            # Detectar si uno de los nodos fugados fue creado por el alumno (centinela)
            user_leaks = [n for n in stu_audit.leaked_nodes if not n.is_initial]
            if user_leaks:
                tres.leaked_summary = (
                    f"Fuga de memoria: {len(stu_audit.leaked_nodes)} nodo(s) sin liberar con disponer() "
                    f"[{leaked_Previews}]. Incluye nodo(s) auxiliar(es)/centinela creados en línea {user_leaks[0].allocated_at_line}."
                )
            else:
                tres.leaked_summary = (
                    f"Fuga de memoria: desconectaste {len(stu_audit.leaked_nodes)} nodo(s) sin llamar a disponer() [{leaked_Previews}]."
                )

        # Auditar restricción in-place (prohibido nuevoDato para nodos retenidos en la salida)
        if ex.forbids_new_nodes and len(stu_audit.new_nodes_retained) > len(oracle_audit.new_nodes_retained):
            tres.passed_inplace = False
            has_inplace_violation = True
            tres.inplace_violation_summary = (
                f"Violación de requisito in-place: la salida contiene {len(stu_audit.new_nodes_retained)} nodo(s) "
                "creados con nuevoDato(), pero el enunciado exige reutilizar los nodos originales reenganchando punteros."
            )

        # Auditar si el coste temporal se dispara respecto al oráculo (p.ej. O(N^2) vs O(N))
        if tres.oracle_steps > 20 and tres.student_steps > tres.oracle_steps * 6:
            has_high_complexity = True

        report.test_results.append(tres)

    # 4. Calcular nota sobre 10 siguiendo los criterios de corrección de EDA
    total_tests = len(report.test_results)
    if total_tests == 0:
        report.score_10 = 0.0
        return report

    val_passed = sum(1 for r in report.test_results if r.passed_values and r.runtime_error is None and r.structural_error is None)
    base_score = 10.0 * (val_passed / total_tests)

    deductions: List[Tuple[float, str]] = []
    if has_short_circuit_bug:
        deductions.append((1.5, "Uso de 'and'/'or' en lugar de 'andthen'/'orelse' provocando evaluación sobre 'nil'."))
    if has_memory_leak:
        deductions.append((1.25, "Fuga de memoria: faltan llamadas a 'disponer()' para liberar nodos eliminados o centinelas."))
    if has_inplace_violation:
        deductions.append((2.0, "Incumplimiento de restricción in-place: se crearon nodos nuevos con 'nuevoDato()' cuando estaba prohibido."))
    if has_uninit_sal:
        deductions.append((1.0, "Parámetro(s) de modo 'sal' sin inicializar en algún camino (ej. caso base 'nil')."))
    if has_dirty_tail_or_cycle:
        deductions.append((1.0, "Puntero '.sig' final sin cerrar a 'nil' o enlace circular accidental."))
    if has_high_complexity:
        deductions.append((1.5, "Penalización de eficiencia: número de pasos excesivo respecto a la solución óptima en una pasada."))

    final_score = base_score
    # Si todos los valores dieron bien pero hubo penalizaciones de memoria/in-place/eficiencia, descontamos sobre 10
    for pts, reason in deductions:
        if val_passed == total_tests or "disponer" in reason or "in-place" in reason or "eficiencia" in reason:
            final_score -= pts

    report.deductions = deductions
    report.score_10 = max(0.0, min(10.0, round(final_score, 2)))
    return report
