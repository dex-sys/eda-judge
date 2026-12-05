"""Generador de baterías de pruebas (Casos del enunciado + Casos límite + Estrés) para los 100 ejercicios."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from .catalog import ExerciseInfo
from .interpreter import Interpreter
from .parser import ParamGroup, SubprogramDecl, TypeSpec, parse_source
from .structures import get_pointer_target_record


@dataclass
class TestCaseSpec:
    name: str
    description: str
    inputs: Dict[str, Any]
    is_circular: bool = False


# =====================================================================
# Casos específicos de alta precisión para ejercicios clave
# =====================================================================

CUSTOM_TESTS: Dict[int, List[TestCaseSpec]] = {
    1: [
        TestCaseSpec("Test 1 (Ejemplo del enunciado)", "L=[4, -2, 7, -5, -1, 3, 8, -4, 0, 6]", {"L": [4, -2, 7, -5, -1, 3, 8, -4, 0, 6]}),
        TestCaseSpec("Test 2 (Lista vacía)", "L=nil", {"L": []}),
        TestCaseSpec("Test 3 (Todos negativos -> borrado total)", "L=[-1, -5, -9]", {"L": [-1, -5, -9]}),
        TestCaseSpec("Test 4 (Ningún negativo)", "L=[1, 2, 3]", {"L": [1, 2, 3]}),
        TestCaseSpec("Test 5 (Un solo nodo negativo)", "L=[-10]", {"L": [-10]}),
        TestCaseSpec("Test 6 (Negativos al principio y al final)", "L=[-3, -2, 5, 10, -8]", {"L": [-3, -2, 5, 10, -8]}),
    ],
    2: [
        TestCaseSpec("Test 1 (Ejemplo del enunciado)", "L=[1,2,3,4,5,6,7,8], k=3", {"L": [1, 2, 3, 4, 5, 6, 7, 8], "k": 3}),
        TestCaseSpec("Test 2 (Lista vacía)", "L=nil, k=3", {"L": [], "k": 3}),
        TestCaseSpec("Test 3 (k=1: no cambia)", "L=[1,2,3,4], k=1", {"L": [1, 2, 3, 4], "k": 1}),
        TestCaseSpec("Test 4 (Longitud menor que k)", "L=[10, 20], k=4", {"L": [10, 20], "k": 4}),
        TestCaseSpec("Test 5 (Múltiplo exacto de k)", "L=[1,2,3,4,5,6], k=3", {"L": [1, 2, 3, 4, 5, 6], "k": 3}),
        TestCaseSpec("Test 6 (k igual a la longitud)", "L=[1,2,3,4,5], k=5", {"L": [1, 2, 3, 4, 5], "k": 5}),
    ],
    5: [
        TestCaseSpec("Test 1 (Ejemplo del enunciado)", "L=[10, 4, -2, 7, 8, 12]", {"L": [10, 4, -2, 7, 8, 12]}),
        TestCaseSpec("Test 2 (Lista vacía)", "L=nil", {"L": []}),
        TestCaseSpec("Test 3 (Un solo nodo par)", "L=[8]", {"L": [8]}),
        TestCaseSpec("Test 4 (Solo impares)", "L=[1, 3, 5, 7]", {"L": [1, 3, 5, 7]}),
        TestCaseSpec("Test 5 (Dos pares iguales)", "L=[6, 6]", {"L": [6, 6]}),
    ],
    6: [
        TestCaseSpec(
            "Test 1 (Ejemplo del enunciado)",
            "L=[2, 2, 5, 5, 5, 7, 8, 8, 8, 8, 10]",
            {"L": [2, 2, 5, 5, 5, 7, 8, 8, 8, 8, 10]},
        ),
        TestCaseSpec(
            "Test 2 (Lista vacía L=nil)",
            "L=nil -> L=nil, Lmesetas=nil",
            {"L": []},
        ),
        TestCaseSpec(
            "Test 3 (Sin mesetas: grupos de 1 y 2 elementos)",
            "L=[1, 1, 3, 5, 5, 9]",
            {"L": [1, 1, 3, 5, 5, 9]},
        ),
        TestCaseSpec(
            "Test 4 (Meseta al principio de la lista)",
            "L=[1, 1, 1, 4, 5, 5]",
            {"L": [1, 1, 1, 4, 5, 5]},
        ),
        TestCaseSpec(
            "Test 5 (Meseta al final de la lista)",
            "L=[1, 2, 9, 9, 9]",
            {"L": [1, 2, 9, 9, 9]},
        ),
        TestCaseSpec(
            "Test 6 (Toda la lista es una única meseta -> L queda nil)",
            "L=[7, 7, 7, 7, 7]",
            {"L": [7, 7, 7, 7, 7]},
        ),
        TestCaseSpec(
            "Test 7 (Varias mesetas seguidas sin elementos intermedios)",
            "L=[-3, -3, -3, 0, 0, 0, 0, 4, 4, 4]",
            {"L": [-3, -3, -3, 0, 0, 0, 0, 4, 4, 4]},
        ),
    ],
    7: [
        TestCaseSpec(
            "Test 1 (Ejemplo del enunciado)",
            "L1=[1, 3, 5, 7, 9], L2=[2, 3, 5, 8, 9, 10]",
            {"L1": [1, 3, 5, 7, 9], "L2": [2, 3, 5, 8, 9, 10]},
        ),
        TestCaseSpec("Test 2 (Ambas vacías)", "L1=nil, L2=nil", {"L1": [], "L2": []}),
        TestCaseSpec("Test 3 (L1 vacía, L2 con datos)", "L1=nil, L2=[1, 2, 3]", {"L1": [], "L2": [1, 2, 3]}),
        TestCaseSpec("Test 4 (L1 con datos, L2 vacía)", "L1=[1, 2, 3], L2=nil", {"L1": [1, 2, 3], "L2": []}),
        TestCaseSpec("Test 5 (Listas idénticas -> resultado nil)", "L1=[4, 8, 12], L2=[4, 8, 12]", {"L1": [4, 8, 12], "L2": [4, 8, 12]}),
        TestCaseSpec("Test 6 (Disjuntas intercaladas)", "L1=[1, 5, 9], L2=[2, 6, 10]", {"L1": [1, 5, 9], "L2": [2, 6, 10]}),
    ],
    8: [
        TestCaseSpec(
            "Test 1 (Ejemplo del enunciado)",
            "L=[8, 3, 5, 2, 5, 9, 1, 5], pivote=5",
            {"L": [8, 3, 5, 2, 5, 9, 1, 5], "pivote": 5},
        ),
        TestCaseSpec("Test 2 (Lista vacía)", "L=nil, pivote=5", {"L": [], "pivote": 5}),
        TestCaseSpec(
            "Test 3 (Sin elementos iguales al pivote: solo menores y mayores)",
            "L=[9, 2, 8, 1, 7, 3], pivote=5",
            {"L": [9, 2, 8, 1, 7, 3], "pivote": 5},
        ),
        TestCaseSpec(
            "Test 4 (Sin menores: solo iguales y mayores)",
            "L=[8, 5, 9, 5, 6], pivote=5",
            {"L": [8, 5, 9, 5, 6], "pivote": 5},
        ),
        TestCaseSpec(
            "Test 5 (Sin mayores: solo menores e iguales)",
            "L=[5, 3, 5, 1, 2], pivote=5",
            {"L": [5, 3, 5, 1, 2], "pivote": 5},
        ),
        TestCaseSpec("Test 6 (Todos menores que pivote)", "L=[1, 2, 3], pivote=10", {"L": [1, 2, 3], "pivote": 10}),
        TestCaseSpec("Test 7 (Todos mayores que pivote)", "L=[10, 20, 30], pivote=5", {"L": [10, 20, 30], "pivote": 5}),
    ],
    9: [
        TestCaseSpec(
            "Test 1 (Ejemplo del enunciado)",
            "L=[1, 2, 4, 5, 6, 8, 9], S=10",
            {"L": [1, 2, 4, 5, 6, 8, 9], "S": 10},
        ),
        TestCaseSpec("Test 2 (Lista vacía)", "L=nil, S=10", {"L": [], "S": 10}),
        TestCaseSpec("Test 3 (Un solo nodo con mitad de S)", "L=[5], S=10", {"L": [5], "S": 10}),
        TestCaseSpec("Test 4 (Pareja de nodos contiguos -> L queda nil)", "L=[4, 6], S=10", {"L": [4, 6], "S": 10}),
        TestCaseSpec(
            "Test 5 (Elementos sueltos intercalados a ambos lados)",
            "L=[1, 2, 3, 4, 6, 8, 9, 15], S=10",
            {"L": [1, 2, 3, 4, 6, 8, 9, 15], "S": 10},
        ),
        TestCaseSpec("Test 6 (Ninguna pareja suma S)", "L=[1, 2, 3, 4], S=20", {"L": [1, 2, 3, 4], "S": 20}),
    ],
    11: [
        TestCaseSpec("Test 1 (Longitud par)", "L=[1, 2, 3, 4, 5, 6]", {"L": [1, 2, 3, 4, 5, 6]}),
        TestCaseSpec("Test 2 (Longitud impar)", "L=[1, 2, 3, 4, 5]", {"L": [1, 2, 3, 4, 5]}),
        TestCaseSpec("Test 3 (Lista vacía)", "L=nil", {"L": []}),
        TestCaseSpec("Test 4 (Un solo nodo)", "L=[10]", {"L": [10]}),
        TestCaseSpec("Test 5 (Dos nodos)", "L=[10, 20]", {"L": [10, 20]}),
    ],
    12: [
        TestCaseSpec(
            "Test 1 (Ejemplo del enunciado)",
            "L=[(1,3), (2,5), (6,8), (9,12), (10,11)]",
            {"L": [(1, 3), (2, 5), (6, 8), (9, 12), (10, 11)]},
        ),
        TestCaseSpec("Test 2 (Lista vacía)", "L=nil", {"L": []}),
        TestCaseSpec("Test 3 (Un solo intervalo)", "L=[(1, 5)]", {"L": [(1, 5)]}),
        TestCaseSpec("Test 4 (Todos se funden en uno)", "L=[(1,2), (3,4), (5,10)]", {"L": [(1, 2), (3, 4), (5, 10)]}),
        TestCaseSpec("Test 5 (Disjuntos no adyacentes)", "L=[(1,2), (5,6), (10,12)]", {"L": [(1, 2), (5, 6), (10, 12)]}),
    ],
    14: [
        TestCaseSpec("Test 1 (Ejemplo del enunciado)", "L=[3, 8, 6, 4, 2, 9, 12, 10, 7, 15]", {"L": [3, 8, 6, 4, 2, 9, 12, 10, 7, 15]}),
        TestCaseSpec("Test 2 (Lista vacía)", "L=nil", {"L": []}),
        TestCaseSpec("Test 3 (Estrictamente creciente)", "L=[1, 2, 3, 4, 5]", {"L": [1, 2, 3, 4, 5]}),
        TestCaseSpec("Test 4 (Estrictamente decreciente)", "L=[9, 7, 5, 3, 1]", {"L": [9, 7, 5, 3, 1]}),
        TestCaseSpec("Test 5 (Un solo nodo)", "L=[42]", {"L": [42]}),
    ],
}


def get_test_suite(ex: ExerciseInfo) -> List[TestCaseSpec]:
    """Devuelve la batería de casos de prueba para el ejercicio `ex`."""
    if ex.number in CUSTOM_TESTS:
        return CUSTOM_TESTS[ex.number]
    return _synthesize_tests_from_signature(ex)


def _synthesize_tests_from_signature(ex: ExerciseInfo) -> List[TestCaseSpec]:
    """Sintetiza automáticamente 6 casos de prueba variados analizando los tipos de los parámetros."""
    prog = parse_source((ex.signature_code or "") + "\n" + (ex.oracle_code or ""))
    interp = Interpreter(prog)

    # Buscar el subprograma principal
    sub: Optional[SubprogramDecl] = None
    for s in prog.subprograms:
        if s.name == ex.main_subprogram_name:
            sub = s
            break
    if sub is None and prog.subprograms:
        sub = prog.subprograms[-1]
    if sub is None:
        return []

    input_params: List[Tuple[str, TypeSpec]] = []
    for pg in sub.params:
        if pg.mode in ("ent", "e/s"):
            for pname in pg.names:
                input_params.append((pname, pg.type_spec))

    is_circular = "anillo" in ex.name.lower() or "circular" in ex.name.lower()
    is_bst = ex.block_num == 3 or "abb" in ex.signature_code.lower() or "avl" in ex.signature_code.lower()
    is_sorted_list = "ordenada" in ex.description_text.lower() or "creciente" in ex.description_text.lower()

    # Generamos 6 perfiles de prueba:
    # 0: Caso vacío (estructuras en nil)
    # 1: Caso unitario (1 elemento)
    # 2: Caso pequeño A (3-4 elementos)
    # 3: Caso mediano B (con duplicados / ramas asimétricas)
    # 4: Caso frontera (valores negativos / extremos)
    # 5: Caso amplio (7-9 elementos)
    profiles = [
        ("Test 1 (Caso vacío / base)", "Estructuras de entrada vacías (nil)"),
        ("Test 2 (Caso unitario)", "Estructura con 1 solo elemento"),
        ("Test 3 (Caso pequeño estándar)", "Estructura de tamaño reducido"),
        ("Test 4 (Caso intermedio / asimétrico)", "Estructura con múltiples ramas o tramos"),
        ("Test 5 (Caso frontera)", "Valores en los extremos del dominio"),
        ("Test 6 (Caso completo de estrés)", "Estructura de mayor tamaño"),
    ]

    suite: List[TestCaseSpec] = []
    for p_idx, (tname, tdesc) in enumerate(profiles):
        inputs: Dict[str, Any] = {}
        for param_idx, (pname, ptspec) in enumerate(input_params):
            inputs[pname] = _sample_value_for_param(
                pname,
                ptspec,
                p_idx,
                param_idx,
                interp,
                is_bst=is_bst,
                is_sorted_list=is_sorted_list,
            )
        suite.append(TestCaseSpec(name=tname, description=tdesc, inputs=inputs, is_circular=is_circular))
    return suite


def _sample_value_for_param(
    pname: str,
    tspec: TypeSpec,
    profile_idx: int,
    param_idx: int,
    interp: Interpreter,
    is_bst: bool = False,
    is_sorted_list: bool = False,
) -> Any:
    resolved = interp.resolve_type(tspec)
    pname_low = pname.lower()

    # Parámetros escalares (entero, natural, caracter, cadena, booleano)
    if resolved and resolved.kind == "named":
        tn = (resolved.name or "").lower()
        if tn in ("entero", "natural", "real"):
            if "min" in pname_low or "inf" in pname_low or "a" == pname_low or "x1" in pname_low:
                return [2, 5, 3, 2, -5, 4][profile_idx]
            if "max" in pname_low or "sup" in pname_low or "b" == pname_low or "x2" in pname_low:
                return [10, 5, 9, 12, 15, 18][profile_idx]
            if "k" in pname_low or "nivel" in pname_low or "prof" in pname_low or "long" in pname_low or "m" == pname_low:
                return [1, 1, 2, 3, 2, 4][profile_idx]
            return [5, 10, 4, 8, 0, 7][profile_idx]
        if tn == "caracter":
            return ["a", "s", "l", "o", "z", "m"][profile_idx]
        if tn == "cadena":
            if "patron" in pname_low or "comodin" in pname_low:
                return ["s?l", "a", "s?la", "???", "sol", "c?s?"][profile_idx]
            return ["sol", "a", "sala", "solar", "mar", "casa"][profile_idx]
        if tn == "booleano":
            return (profile_idx % 2) == 0
        if tn in ("pila", "cola"):
            samples = [
                [],
                [10],
                [10, 20, 30, 40],
                [5, 5, 12, 8, 20, 3],
                [-4, 0, 7, -2],
                [1, 2, 3, 4, 5, 6, 7, 8],
            ]
            return samples[profile_idx]

    ptr_info = get_pointer_target_record(tspec, interp)
    if ptr_info is not None:
        _, rec_spec, shape = ptr_info
        if shape in ("linked_list", "doubly_linked_list", "multilevel_list", "nested_list"):
            if is_sorted_list:
                if param_idx == 0:
                    lists = [
                        [],
                        [5],
                        [2, 4, 6, 8],
                        [1, 3, 3, 3, 7, 10, 10],
                        [-5, -2, 0, 4, 9],
                        [1, 2, 4, 5, 8, 10, 12, 15],
                    ]
                else:
                    lists = [
                        [],
                        [5],
                        [1, 4, 7, 9],
                        [2, 3, 8, 10, 14],
                        [-5, 1, 4, 12],
                        [2, 3, 5, 6, 9, 12, 18],
                    ]
            else:
                lists = [
                    [],
                    [10],
                    [4, 2, 7, 1, 9],
                    [10, 4, -2, 7, 8, 12],
                    [-3, -6, 2, 8, -1],
                    [5, 2, 8, 2, 9, 1, 4, 6, 3],
                ]
            return lists[profile_idx]

        if shape == "binary_tree":
            if is_bst:
                bsts = [
                    None,
                    (10, None, None),
                    (8, (4, (2, None, None), (6, None, None)), (12, (10, None, None), (15, None, None))),
                    (10, (5, (2, None, None), (7, None, (8, None, None))), (18, (14, None, None), None)),
                    (0, (-10, (-15, None, None), (-5, None, None)), (10, (5, None, None), (20, None, None))),
                    (
                        12,
                        (6, (3, (1, None, None), (4, None, None)), (9, (8, None, None), (11, None, None))),
                        (18, (15, (14, None, None), None), (22, (20, None, None), (25, None, None))),
                    ),
                ]
                return bsts[profile_idx]
            else:
                btrees = [
                    None,
                    (10, None, None),
                    (10, (4, (2, None, None), None), (6, (3, None, None), (3, None, None))),
                    (5, (8, (3, None, None), (5, None, None)), (2, None, (7, (1, None, None), None))),
                    (-2, (4, (-1, None, None), (6, None, None)), (3, (0, None, None), (-5, None, None))),
                    (
                        12,
                        (7, (3, (1, None, None), (2, None, None)), (4, None, None)),
                        (5, (2, None, None), (3, (1, None, None), (2, None, None))),
                    ),
                ]
                return btrees[profile_idx]

        if shape == "nary_tree":
            # Si es un Trie (tiene campo 'car: caracter')
            field_names = [fn for fns, _ in rec_spec.fields for fn in fns]
            if "car" in field_names:
                trie_sets = [
                    [],
                    ["a"],
                    ["sol", "sala", "sal"],
                    ["sol", "solar", "soldado", "sala", "mar"],
                    ["la", "lapa", "lapiz", "lo"],
                    ["casa", "caso", "caseta", "cama", "sol", "sor"],
                ]
                return trie_sets[profile_idx]
            # Bosque / árbol n-ario general
            forests = [
                [],
                [(10, [])],
                [(10, [(4, []), (6, [(2, []), (3, [])]), (8, [])])],
                [(5, [(2, [(1, []), (4, [])]), (9, []), (3, [(7, [])])])],
                [(1, [(2, [(3, [(4, [])])])])],
                [(12, [(5, [(2, []), (3, [])]), (8, [(4, [(1, [])]), (6, [])]), (15, [(10, [])])])],
            ]
            return forests[profile_idx]

    return None
