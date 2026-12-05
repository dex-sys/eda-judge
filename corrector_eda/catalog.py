"""Catálogo automático de los 100 ejercicios y sus soluciones oficiales (Oráculo)."""

from dataclasses import dataclass
import glob
import os
import re
from typing import Dict, List, Optional
from .parser import Program, SubprogramDecl, parse_source


COLECCION_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "coleccion_100_ejercicios",
)


@dataclass
class ExerciseInfo:
    number: int
    name: str
    block_num: int
    level_title: str
    description_text: str
    signature_code: str
    example_text: str
    efficiency_text: str
    oracle_code: str
    main_subprogram_name: str
    forbids_new_nodes: bool


def _clean_latex_to_plain(tex: str) -> str:
    """Limpia comandos LaTeX sencillos para mostrar el enunciado en comentarios de texto plano."""
    s = tex
    # Eliminar bloques lstlisting (ya van por separado)
    s = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", s, flags=re.S)
    s = re.sub(r"\\begin\{itemize\}(\[.*?\])?", "", s)
    s = re.sub(r"\\end\{itemize\}", "", s)
    s = re.sub(r"\\begin\{enumerate\}(\[.*?\])?", "", s)
    s = re.sub(r"\\end\{enumerate\}", "", s)
    s = re.sub(r"\\item\s*", "  - ", s)
    s = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\texttt\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\_", "_").replace("---", "—").replace("--", "–")
    s = s.replace(r"\le", "<=").replace(r"\ge", ">=").replace(r"\neq", "!=")
    s = s.replace(r"\cdot", "*").replace(r"\times", "x").replace(r"\log", "log")
    s = s.replace(r"\min", "min").replace(r"\max", "max")
    s = s.replace("$", "")
    lines = [ln.strip() for ln in s.splitlines()]
    cleaned = []
    for ln in lines:
        if ln or (cleaned and cleaned[-1] != ""):
            cleaned.append(ln)
    return "\n".join(cleaned).strip()


def load_catalog() -> Dict[int, ExerciseInfo]:
    """Carga los 100 ejercicios y sus soluciones de referencia desde coleccion_100_ejercicios/."""
    enun_files = sorted(glob.glob(os.path.join(COLECCION_DIR, "Bloque_*_Enunciados.tex")))
    sol_files = sorted(glob.glob(os.path.join(COLECCION_DIR, "Bloque_*_Solucionario.tex")))

    sol_by_num: Dict[int, str] = {}
    for sf in sol_files:
        with open(sf, "r", encoding="utf-8") as f:
            txt = f.read()
        boxes = re.findall(
            r"\\begin\{cajaEjercicio\}\{(.*?)\}\{(.*?)\}(.*?)\\end\{cajaEjercicio\}",
            txt,
            flags=re.S,
        )
        for title, _lvl, body in boxes:
            m = re.search(r"(\d+)", title)
            if not m:
                continue
            num = int(m.group(1))
            code_blocks = re.findall(r"\\begin\{lstlisting\}(.*?)\\end\{lstlisting\}", body, flags=re.S)
            if code_blocks:
                sol_by_num[num] = code_blocks[0].strip()

    catalog: Dict[int, ExerciseInfo] = {}
    for b_idx, ef in enumerate(enun_files, 1):
        with open(ef, "r", encoding="utf-8") as f:
            txt = f.read()
        boxes = re.findall(
            r"\\begin\{cajaEjercicio\}\{(.*?)\}\{(.*?)\}(.*?)\\end\{cajaEjercicio\}",
            txt,
            flags=re.S,
        )
        for title, lvl, body in boxes:
            m = re.search(r"Ejercicio\s+(\d+)\s*:\s*(.*)", title)
            if not m:
                continue
            num = int(m.group(1))
            raw_name = re.sub(r"\\texttt\{([^{}]*)\}", r"\1", m.group(2)).replace(r"\_", "_").strip()

            code_blocks = re.findall(r"\\begin\{lstlisting\}(.*?)\\end\{lstlisting\}", body, flags=re.S)
            sig_code = code_blocks[0].strip() if code_blocks else ""

            # Extraer descripción, ejemplo y requisitos
            parts = re.split(r"\\textbf\{Ejemplo:?\}|\\textbf\{Requisitos de eficiencia:?\}", body)
            desc_plain = _clean_latex_to_plain(parts[0]) if parts else ""
            ex_plain = _clean_latex_to_plain(parts[1]) if len(parts) > 1 else ""
            eff_plain = _clean_latex_to_plain(parts[2]) if len(parts) > 2 else ""

            oracle = sol_by_num.get(num, "")

            # Identificar el nombre real del subprograma principal en la firma
            main_sub = raw_name
            try:
                prog = parse_source(sig_code)
                if prog.subprograms:
                    main_sub = prog.subprograms[-1].name
            except Exception:
                pass

            # Detectar si el ejercicio prohíbe crear nodos de datos nuevos (in-place)
            combined_text = (desc_plain + " " + eff_plain).lower()
            forbids_new = any(
                phrase in combined_text
                for phrase in (
                    "prohibido usar nuevodato",
                    "prohibido crear nuevos nodos",
                    "sin usar nuevodato",
                    "sin crear nuevos nodos",
                    "sin reservar nuevos nodos",
                    "reutilizando los nodos",
                )
            )

            catalog[num] = ExerciseInfo(
                number=num,
                name=raw_name,
                block_num=b_idx,
                level_title=_clean_latex_to_plain(lvl),
                description_text=desc_plain,
                signature_code=sig_code,
                example_text=ex_plain,
                efficiency_text=eff_plain,
                oracle_code=oracle,
                main_subprogram_name=main_sub,
                forbids_new_nodes=forbids_new,
            )

    return catalog


def generate_template(ex: ExerciseInfo) -> str:
    """Genera una plantilla `.eda` lista para que el alumno implemente el ejercicio."""
    lines = [
        "{ ==========================================================================",
        f"  EJERCICIO {ex.number}: {ex.name} ({ex.level_title})",
        "  ==========================================================================",
        "  ENUNCIADO:",
    ]
    for ln in ex.description_text.splitlines():
        lines.append(f"  {ln}".rstrip())
    if ex.example_text:
        lines.append("")
        lines.append("  EJEMPLO:")
        for ln in ex.example_text.splitlines():
            lines.append(f"  {ln}".rstrip())
    if ex.efficiency_text:
        lines.append("")
        lines.append("  REQUISITOS DE EFICIENCIA:")
        for ln in ex.efficiency_text.splitlines():
            lines.append(f"  {ln}".rstrip())
    lines.extend(
        [
            "",
            "  ATAJOS DE TECLADO ACEPTADOS:",
            "  Puedes usar '^' en lugar de '↑', '!=' en lugar de '≠', '<=' y '>='.",
            "  ========================================================================== }",
            "",
            ex.signature_code,
            "variables",
            "    { Declara aquí tus variables locales }",
            "principio",
            "    { Escribe aquí tu implementación }",
            "fin",
            "",
        ]
    )
    return "\n".join(lines)
