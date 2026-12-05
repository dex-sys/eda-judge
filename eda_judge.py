#!/usr/bin/env python3
"""CLI del Compilador, Intérprete y Corrector Automático de Pseudocódigo EDA (`eda_judge.py`).

Uso rápido:
  ./eda_judge.py list [--bloque 1..5]
  ./eda_judge.py init <num_ejercicio> [-o archivo.eda]
  ./eda_judge.py check <archivo.eda> [--ej <num_ejercicio>]
  ./eda_judge.py trace <archivo.eda> [--ej <num_ejercicio>] [--test <num_test>]
"""

import argparse
import os
import re
import sys
from typing import Dict, Optional

from corrector_eda.catalog import ExerciseInfo, generate_template, load_catalog
from corrector_eda.grader import _execute_on_test, grade_submission
from corrector_eda.heap import EDARuntimeError, Pointer, RecordValue, UNINITIALIZED, VirtualHeap
from corrector_eda.interpreter import Frame
from corrector_eda.lexer import EDASyntaxError
from corrector_eda.parser import parse_source
from corrector_eda.structures import format_structure_human
from corrector_eda.test_suites import get_test_suite


# Colores ANSI para terminal
BOLD = "\033[1m"
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BLUE = "\033[94m"
DIM = "\033[2m"
RESET = "\033[0m"


def detect_exercise_from_source(
    source: str,
    filename: str,
    catalog: Dict[int, ExerciseInfo],
    explicit_ej: Optional[int] = None,
) -> Optional[ExerciseInfo]:
    if explicit_ej is not None:
        return catalog.get(explicit_ej)

    # 1. Buscar comentario "EJERCICIO N:" en la cabecera generada por `init`
    m = re.search(r"EJERCICIO\s+(\d+)\s*:", source, re.I)
    if m:
        num = int(m.group(1))
        if num in catalog:
            return catalog[num]

    # 2. Buscar por los nombres de procedimientos/funciones definidos en el archivo
    try:
        prog = parse_source(source)
        sub_names = {s.name.lower() for s in prog.subprograms}
        for ex in catalog.values():
            if ex.main_subprogram_name.lower() in sub_names or ex.name.lower() in sub_names:
                return ex
    except Exception:
        pass

    # 3. Buscar número en el nombre del archivo (ej. ej06.eda o ej6.eda)
    m_fn = re.search(r"(\d+)", os.path.basename(filename))
    if m_fn:
        num = int(m_fn.group(1))
        if num in catalog:
            return catalog[num]

    return None


def cmd_list(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    print(f"{BOLD}{CYAN}============================================================================{RESET}")
    print(f"{BOLD}{CYAN} COLECCIÓN DE 100 EJERCICIOS DE PSEUDOCÓDIGO EDA (UNIZAR){RESET}")
    print(f"{BOLD}{CYAN}============================================================================{RESET}")

    for num in sorted(catalog.keys()):
        ex = catalog[num]
        if args.bloque and ex.block_num != args.bloque:
            continue
        inplace_tag = f" {YELLOW}[in-place / sin nuevoDato]{RESET}" if ex.forbids_new_nodes else ""
        print(
            f"  {BOLD}Ej. {ex.number:3d}{RESET} (Bloque {ex.block_num}) | "
            f"{GREEN}{ex.main_subprogram_name:<38}{RESET} | {DIM}{ex.level_title}{RESET}{inplace_tag}"
        )
    print(f"\n💡 Usa {BOLD}./eda_judge.py init <numero>{RESET} para generar la plantilla de cualquier ejercicio.")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    ex = catalog.get(args.ejercicio)
    if ex is None:
        print(f"{RED}❌ No existe el ejercicio {args.ejercicio} (rango válido: 1..100).{RESET}")
        return 1

    base_dir = os.path.dirname(os.path.abspath(__file__))
    sol_dir = os.path.join(base_dir, "soluciones")
    os.makedirs(sol_dir, exist_ok=True)

    out_path = args.output or os.path.join("soluciones", f"ej{ex.number:02d}_{ex.main_subprogram_name}.eda")
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path) and not args.force:
        print(
            f"{YELLOW}⚠️ El archivo '{out_path}' ya existe. Usa --force para sobrescribirlo o -o <otro_nombre.eda>.{RESET}"
        )
        return 1

    content = generate_template(ex)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"{GREEN}✓ Plantilla creada en:{RESET} {BOLD}{out_path}{RESET}")
    print(f"  Ábrela en Neovim con:  {CYAN}nvim {out_path}{RESET}  (y pulsa {BOLD}<Space>ec{RESET} para corregir)")
    print(f"  O desde terminal con:  {CYAN}./eda_judge.py check {out_path}{RESET}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    if not os.path.exists(args.file):
        print(f"{RED}❌ No se encontró el archivo '{args.file}'.{RESET}")
        return 1

    with open(args.file, "r", encoding="utf-8") as f:
        source = f.read()

    catalog = load_catalog()
    ex = detect_exercise_from_source(source, args.file, catalog, args.ej)
    if ex is None:
        print(
            f"{RED}❌ No se pudo detectar automáticamente a qué ejercicio (1..100) corresponde '{args.file}'.{RESET}\n"
            f"   Indícalo explícitamente con: {BOLD}./eda_judge.py check {args.file} --ej <numero>{RESET}"
        )
        return 1

    print(f"{BOLD}{BLUE}============================================================================{RESET}")
    print(
        f"{BOLD} CORRECTOR EDA — Ejercicio {ex.number}: {CYAN}{ex.main_subprogram_name}{RESET} "
        f"({ex.level_title})"
    )
    print(f"{BOLD}{BLUE}============================================================================{RESET}")

    report = grade_submission(source, ex)

    if not report.syntax_ok:
        print(f"\n{RED}{report.syntax_error_msg}{RESET}")
        print(f"{BOLD}{BLUE}============================================================================{RESET}")
        return 1

    print(f"{GREEN}[✓] Sintaxis de Pseudocódigo EDA:{RESET} Correcta")
    if report.signature_warnings:
        for w in report.signature_warnings:
            print(f"{YELLOW}[!] Aviso en cabecera:{RESET} {w}")
    else:
        print(f"{GREEN}[✓] Cabecera y modos de parámetros (ent / sal / e/s):{RESET} Correctos")

    if ex.forbids_new_nodes:
        print(f"{CYAN}[i] Restricción activa:{RESET} Ejercicio {BOLD}in-place{RESET} (prohibido retener nodos nuevos con nuevoDato)")

    print(f"\n{BOLD}Ejecutando batería de pruebas ({len(report.test_results)} casos):{RESET}")

    passed_count = 0
    for idx, tres in enumerate(report.test_results, 1):
        if tres.fully_passed:
            passed_count += 1
            print(
                f"  {GREEN}[✓] {tres.test_spec.name}{RESET} {DIM}({tres.test_spec.description}) "
                f"[{tres.student_steps} pasos, {tres.student_derefs} accesos ↑]{RESET}"
            )
        else:
            print(f"  {RED}[✗] {tres.test_spec.name}{RESET} ({tres.test_spec.description})")
            if tres.runtime_error:
                for ln in tres.runtime_error.splitlines():
                    print(f"      {ln}")
            if tres.structural_error:
                for ln in tres.structural_error.splitlines():
                    print(f"      {ln}")
            if tres.uninitialized_sal:
                print(
                    f"      {RED}❌ Parámetro(s) 'sal' sin inicializar:{RESET} {', '.join(tres.uninitialized_sal)} "
                    "(¿olvidaste darles valor en el caso base 'nil'?)"
                )
            for param, exp_v, got_v, hint in tres.mismatches:
                print(f"      ├── Parámetro/Salida {BOLD}'{param}'{RESET}:")
                print(f"      │     Esperado (Oráculo): {GREEN}{format_structure_human(exp_v)}{RESET}")
                print(f"      │     Obtenido (Tuyo):    {RED}{format_structure_human(got_v)}{RESET}")
                print(f"      └── {YELLOW}💡 Diagnóstico:{RESET} {hint}")
            if not tres.passed_memory and tres.leaked_summary:
                print(f"      └── {YELLOW}⚠️ Memoria (Heap): {tres.leaked_summary}{RESET}")
            if not tres.passed_inplace and tres.inplace_violation_summary:
                print(f"      └── {YELLOW}⚠️ In-Place: {tres.inplace_violation_summary}{RESET}")

    print(f"\n{BOLD}{BLUE}----------------------------------------------------------------------------{RESET}")
    color_score = GREEN if report.score_10 >= 9.0 else (YELLOW if report.score_10 >= 5.0 else RED)
    score_5 = round(report.score_10 / 2.0, 2)
    print(
        f" {BOLD}RESULTADO FINAL:{RESET} {passed_count}/{len(report.test_results)} tests perfectos  |  "
        f"{BOLD}Nota estimada:{RESET} {color_score}{BOLD}{report.score_10:.2f} / 10.0{RESET} "
        f"({score_5:.2f} / 5.0 ptos en examen)"
    )

    if report.deductions:
        print(f"\n {BOLD}{YELLOW}Penalizaciones de examen detectadas:{RESET}")
        for pts, reason in report.deductions:
            print(f"   - {RED}[-{pts:.2f} ptos]{RESET} {reason}")
    elif passed_count == len(report.test_results) and len(report.test_results) > 0:
        print(f"\n {GREEN}{BOLD}🌟 ¡Implementación perfecta! Cero fugas de memoria y todos los casos límite superados.{RESET}")

    if passed_count < len(report.test_results):
        print(
            f"\n 💡 Para depurar paso a paso un test fallido, ejecuta:\n"
            f"    {CYAN}./eda_judge.py trace {args.file} --test <num_test>{RESET}"
        )
    print(f"{BOLD}{BLUE}============================================================================{RESET}")
    return 0 if passed_count == len(report.test_results) else 1


def _format_frame_state(frame: Frame, heap: VirtualHeap) -> str:
    parts = []
    for k, cell in frame.cells.items():
        val = cell.getter()
        if val is UNINITIALIZED:
            parts.append(f"{k}=?")
        elif isinstance(val, Pointer):
            if val.is_nil:
                parts.append(f"{k}=nil")
            else:
                node = heap.nodes.get(val.node_id)
                if node and not node.freed and isinstance(node.value, RecordValue):
                    # Mostrar primer campo de dato del nodo apuntado
                    first_data = next(
                        (
                            fv
                            for fn, fv in node.value.fields.items()
                            if not isinstance(fv, Pointer) and fv is not UNINITIALIZED
                        ),
                        None,
                    )
                    parts.append(f"{k}=↑#{val.node_id}({first_data!r})")
                elif node and node.freed:
                    parts.append(f"{k}=↑#{val.node_id}(LIBERADO)")
                else:
                    parts.append(f"{k}=↑#{val.node_id}")
        else:
            parts.append(f"{k}={val!r}")
    return ", ".join(parts)


def cmd_trace(args: argparse.Namespace) -> int:
    if not os.path.exists(args.file):
        print(f"{RED}❌ No se encontró el archivo '{args.file}'.{RESET}")
        return 1

    with open(args.file, "r", encoding="utf-8") as f:
        source = f.read()
    source_lines = source.splitlines()

    catalog = load_catalog()
    ex = detect_exercise_from_source(source, args.file, catalog, args.ej)
    if ex is None:
        print(f"{RED}❌ No se pudo detectar el ejercicio. Usa --ej <numero>.{RESET}")
        return 1

    suite = get_test_suite(ex)
    test_idx = max(1, min(len(suite), args.test)) - 1
    tspec = suite[test_idx]

    print(f"{BOLD}{CYAN}============================================================================{RESET}")
    print(f"{BOLD} TRAZA PASO A PASO — Ej. {ex.number} ({ex.main_subprogram_name}) | {tspec.name}{RESET}")
    print(f" Entrada: {tspec.description}")
    print(f"{BOLD}{CYAN}============================================================================{RESET}")

    step_counter = [0]

    def _tracer(event: str, line: int, frame: Frame, heap: VirtualHeap) -> None:
        step_counter[0] += 1
        if step_counter[0] > args.max_lines:
            return
        code_ln = source_lines[line - 1].strip() if 1 <= line <= len(source_lines) else ""
        state_str = _format_frame_state(frame, heap)
        print(
            f" {DIM}#{step_counter[0]:03d}{RESET} [L{line:3d}] {BOLD}{code_ln:<42}{RESET} "
            f"{CYAN}| {state_str}{RESET}"
        )

    try:
        _execute_on_test(
            source,
            ex.main_subprogram_name,
            tspec,
            signature_code=ex.signature_code,
            max_steps=args.max_lines * 10,
            trace_callback=_tracer,
        )
        if step_counter[0] > args.max_lines:
            print(f"\n{YELLOW}... (Traza truncada a las primeras {args.max_lines} instrucciones; usa --max-lines N para ver más){RESET}")
        print(f"\n{GREEN}✓ Ejecución del test finalizada sin errores en tiempo de ejecución ({step_counter[0]} instrucciones).{RESET}")
    except EDARuntimeError as err:
        print(f"\n{RED}{err.format_diagnostic(source_lines)}{RESET}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compilador, Intérprete de Punteros y Juez Corrector de Pseudocódigo EDA (Unizar)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_list = subparsers.add_parser("list", help="Lista los 100 ejercicios disponibles en el juez")
    p_list.add_argument("--bloque", type=int, choices=[1, 2, 3, 4, 5], help="Filtrar por número de bloque (1..5)")

    p_init = subparsers.add_parser("init", help="Genera una plantilla .eda para resolver un ejercicio")
    p_init.add_argument("ejercicio", type=int, help="Número del ejercicio (1..100)")
    p_init.add_argument("-o", "--output", type=str, help="Nombre del archivo .eda de salida")
    p_init.add_argument("--force", action="store_true", help="Sobrescribir si el archivo ya existe")

    p_check = subparsers.add_parser("check", help="Compila y corrige tu archivo .eda con casos de prueba y auditoría de memoria")
    p_check.add_argument("file", type=str, help="Ruta a tu archivo .eda o .txt")
    p_check.add_argument("--ej", type=int, help="Número de ejercicio (1..100) si no se detecta automáticamente")

    p_trace = subparsers.add_parser("trace", help="Ejecuta un test mostrando paso a paso el estado de los punteros")
    p_trace.add_argument("file", type=str, help="Ruta a tu archivo .eda o .txt")
    p_trace.add_argument("--ej", type=int, help="Número de ejercicio (1..100)")
    p_trace.add_argument("--test", type=int, default=1, help="Número de test a trazar (por defecto: 1)")
    p_trace.add_argument("--max-lines", type=int, default=80, help="Máximo de pasos de traza a mostrar (por defecto: 80)")

    args = parser.parse_args()
    if args.command == "list":
        return cmd_list(args)
    if args.command == "init":
        return cmd_init(args)
    if args.command == "check":
        return cmd_check(args)
    if args.command == "trace":
        return cmd_trace(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
