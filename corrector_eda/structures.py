"""Construcción, serialización, visualización e inspección de estructuras dinámicas en el VirtualHeap."""

from typing import Any, Dict, List, Optional, Set, Tuple
from .heap import (
    NIL_PTR,
    Pointer,
    RecordValue,
    UNINITIALIZED,
    VectorValue,
    VirtualHeap,
)
from .interpreter import BuiltinQueue, BuiltinStack, Interpreter
from .parser import TypeSpec


class StructuralAnomaly(Exception):
    """Anomalía estructural detectada en la salida (ciclo infinito, puntero ant incoherente, etc.)."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.message = message
        self.hint = hint


def classify_record_shape(rec_tspec: TypeSpec, ptr_type_name: str, interp: Interpreter) -> str:
    """Clasifica automáticamente qué tipo de estructura dinámica representa un registro."""
    field_names: List[str] = []
    for fnames, _ in rec_tspec.fields:
        field_names.extend(fnames)
    fset = set(field_names)

    if ("izq" in fset and "der" in fset) or ("hi" in fset and "hd" in fset):
        return "binary_tree"
    if ("pri" in fset or "primogenito" in fset or "primerHijo" in fset) and (
        "sigHermano" in fset or "hermano" in fset or "sig" in fset
    ):
        return "nary_tree"
    if "ant" in fset and "sig" in fset:
        return "doubly_linked_list"
    if "abajo" in fset and "sig" in fset:
        return "multilevel_list"
    if "sublista" in fset and "sig" in fset:
        return "nested_list"
    if "sig" in fset or "prox" in fset:
        return "linked_list"
    return "generic_record"


def get_pointer_target_record(tspec: TypeSpec, interp: Interpreter) -> Optional[Tuple[str, TypeSpec, str]]:
    """Si `tspec` es un puntero a registro, devuelve (nombre_registro, TypeSpec_registro, shape)."""
    res = interp.resolve_type(tspec)
    if res and res.kind == "pointer" and res.target:
        target_name = res.target.name if res.target.kind == "named" and res.target.name else "nodo"
        rec_spec = interp.resolve_type(res.target)
        if rec_spec and rec_spec.kind == "record":
            shape = classify_record_shape(rec_spec, tspec.name or "", interp)
            return target_name, rec_spec, shape
    return None


def _data_fields_of_record(rec_spec: TypeSpec, interp: Interpreter) -> List[Tuple[str, TypeSpec]]:
    """Devuelve la lista de campos de datos (que no son punteros recursivos al propio nodo)."""
    out: List[Tuple[str, TypeSpec]] = []
    structural_links = {
        "sig",
        "ant",
        "izq",
        "der",
        "hi",
        "hd",
        "pri",
        "primogenito",
        "primerHijo",
        "sigHermano",
        "hermano",
        "prox",
    }
    for fnames, ft in rec_spec.fields:
        for fn in fnames:
            if fn not in structural_links:
                out.append((fn, ft))
    return out


# =====================================================================
# Constructores desde datos Python hacia el VirtualHeap del Intérprete
# =====================================================================

def build_value_for_param(
    spec_data: Any,
    tspec: TypeSpec,
    interp: Interpreter,
    is_circular: bool = False,
) -> Any:
    """Construye en el VirtualHeap de `interp` el valor correspondiente a `spec_data`."""
    if spec_data is None:
        return NIL_PTR

    resolved = interp.resolve_type(tspec)
    if resolved is None:
        return spec_data

    # TADs predefinidos pila y cola
    if resolved.kind == "named":
        nm = (resolved.name or "").lower()
        if nm == "pila":
            # En los enunciados: [cima, ..., fondo> -> invertimos para que el último sea la cima
            items = list(reversed(spec_data)) if isinstance(spec_data, (list, tuple)) else []
            return BuiltinStack(items)
        if nm == "cola":
            items = list(spec_data) if isinstance(spec_data, (list, tuple)) else []
            return BuiltinQueue(items)
        return spec_data

    # Punteros a estructuras dinámicas
    ptr_info = get_pointer_target_record(tspec, interp)
    if ptr_info is not None:
        rec_name, rec_spec, shape = ptr_info
        if shape in ("linked_list", "doubly_linked_list"):
            return _build_linked_list(
                spec_data,
                rec_name,
                rec_spec,
                interp,
                is_doubly=(shape == "doubly_linked_list"),
                is_circular=is_circular,
            )
        if shape == "binary_tree":
            return _build_binary_tree(spec_data, rec_name, rec_spec, interp)
        if shape == "nary_tree":
            return _build_nary_tree(spec_data, rec_name, rec_spec, interp)
        if shape in ("multilevel_list", "nested_list"):
            return _build_nested_list(spec_data, rec_name, rec_spec, interp)

    # Registros por valor (p.ej. cola con pri/ult, listaConCabecera con numElem, montículo estático, etc.)
    if resolved.kind == "record":
        rec_val = interp.default_value_for_type(tspec)
        if isinstance(spec_data, list) and isinstance(rec_val, RecordValue):
            # Si nos pasan una lista Python para un registro envoltorio (cola pri/ult, lista con numElem, montículo)
            field_specs = {fn: ft for fns, ft in resolved.fields for fn in fns}
            if "pri" in rec_val.fields and "ult" in rec_val.fields:
                p_info = get_pointer_target_record(field_specs["pri"], interp)
                if p_info:
                    head_ptr, tail_ptr = _build_linked_list_with_tail(spec_data, p_info[0], p_info[1], interp)
                    rec_val.fields["pri"] = head_ptr
                    rec_val.fields["ult"] = tail_ptr
            else:
                for fn, ft in field_specs.items():
                    if isinstance(rec_val.fields.get(fn), Pointer):
                        rec_val.fields[fn] = build_value_for_param(spec_data, ft, interp)
                    elif isinstance(rec_val.fields.get(fn), VectorValue):
                        rec_val.fields[fn] = build_value_for_param(spec_data, ft, interp)
            for count_fn in ("numElem", "num", "n", "longitud", "tam"):
                if count_fn in rec_val.fields:
                    rec_val.fields[count_fn] = len(spec_data)
            return rec_val
        if isinstance(spec_data, dict) and isinstance(rec_val, RecordValue):
            # Caso especial: registro con punteros `pri` y `ult` a una misma lista (TAD cola dinámica)
            if "pri" in rec_val.fields and "ult" in rec_val.fields and "_list" in spec_data:
                f_tspec = dict((fn, ft) for fns, ft in resolved.fields for fn in fns)["pri"]
                p_info = get_pointer_target_record(f_tspec, interp)
                if p_info:
                    head_ptr, tail_ptr = _build_linked_list_with_tail(
                        spec_data["_list"], p_info[0], p_info[1], interp
                    )
                    rec_val.fields["pri"] = head_ptr
                    rec_val.fields["ult"] = tail_ptr
                    for k, v in spec_data.items():
                        if k != "_list" and k in rec_val.fields:
                            rec_val.fields[k] = v
                    return rec_val

            for fnames, ftype in resolved.fields:
                for fn in fnames:
                    if fn in spec_data:
                        fval = spec_data[fn]
                        if isinstance(rec_val.fields.get(fn), VectorValue) and isinstance(fval, (list, dict)):
                            vec: VectorValue = rec_val.fields[fn]
                            if isinstance(fval, list):
                                for idx_offset, elem in enumerate(fval):
                                    k = int(vec.low) + idx_offset
                                    f_elem_spec = interp.resolve_type(ftype).elem_type
                                    vec.data[k] = build_value_for_param(elem, f_elem_spec, interp)
                            elif isinstance(fval, dict):
                                for k, elem in fval.items():
                                    f_elem_spec = interp.resolve_type(ftype).elem_type
                                    vec.data[k] = build_value_for_param(elem, f_elem_spec, interp)
                        else:
                            rec_val.fields[fn] = build_value_for_param(fval, ftype, interp)
        return rec_val

    # Vectores por valor
    if resolved.kind == "vector":
        vec = interp.default_value_for_type(tspec)
        if isinstance(vec, VectorValue):
            if isinstance(spec_data, list):
                for i, elem in enumerate(spec_data):
                    k = int(vec.low) + i
                    vec.data[k] = build_value_for_param(elem, resolved.elem_type, interp)
            elif isinstance(spec_data, dict):
                for k, elem in spec_data.items():
                    vec.data[k] = build_value_for_param(elem, resolved.elem_type, interp)
        return vec

    return spec_data


def _populate_record_data_fields(
    rec_val: RecordValue,
    rec_spec: TypeSpec,
    item: Any,
    interp: Interpreter,
) -> None:
    data_fields = _data_fields_of_record(rec_spec, interp)
    if isinstance(item, dict):
        for fn, ftype in data_fields:
            if fn in item:
                rec_val.fields[fn] = build_value_for_param(item[fn], ftype, interp)
    elif isinstance(item, tuple):
        for (fn, ftype), val in zip(data_fields, item):
            rec_val.fields[fn] = build_value_for_param(val, ftype, interp)
    else:
        if data_fields:
            fn, ftype = data_fields[0]
            rec_val.fields[fn] = build_value_for_param(item, ftype, interp)
            # Inicializar cualquier otro campo no puntero a un valor por defecto razonable (0 / False / "")
            for extra_fn, extra_ft in data_fields[1:]:
                if rec_val.fields.get(extra_fn) is UNINITIALIZED:
                    r_ft = interp.resolve_type(extra_ft)
                    nm = (r_ft.name if r_ft and r_ft.kind == "named" else "").lower()
                    if nm == "booleano":
                        rec_val.fields[extra_fn] = False
                    elif nm == "cadena":
                        rec_val.fields[extra_fn] = ""
                    elif nm in ("entero", "natural", "real"):
                        rec_val.fields[extra_fn] = 0


def _build_linked_list_with_tail(
    items: List[Any],
    rec_name: str,
    rec_spec: TypeSpec,
    interp: Interpreter,
    is_doubly: bool = False,
    is_circular: bool = False,
) -> Tuple[Pointer, Pointer]:
    if not items:
        return NIL_PTR, NIL_PTR

    ptrs: List[Pointer] = []
    nodes_rec: List[RecordValue] = []
    for item in items:
        rec_val = interp.default_value_for_type(TypeSpec(kind="named", name=rec_name))
        if not isinstance(rec_val, RecordValue):
            rec_val = interp.default_value_for_type(rec_spec)
        _populate_record_data_fields(rec_val, rec_spec, item, interp)
        ptr = interp.heap.allocate(rec_name, rec_val, line=0, is_initial=True)
        ptrs.append(ptr)
        nodes_rec.append(rec_val)

    next_field = "sig" if "sig" in nodes_rec[0].fields else "prox"
    for i in range(len(ptrs)):
        if i + 1 < len(ptrs):
            nodes_rec[i].fields[next_field] = ptrs[i + 1]
        else:
            nodes_rec[i].fields[next_field] = ptrs[0] if is_circular else NIL_PTR
        if is_doubly and "ant" in nodes_rec[i].fields:
            if i > 0:
                nodes_rec[i].fields["ant"] = ptrs[i - 1]
            else:
                nodes_rec[i].fields["ant"] = ptrs[-1] if is_circular else NIL_PTR

    return ptrs[0], ptrs[-1]


def _build_linked_list(
    items: Any,
    rec_name: str,
    rec_spec: TypeSpec,
    interp: Interpreter,
    is_doubly: bool = False,
    is_circular: bool = False,
) -> Pointer:
    if not items:
        return NIL_PTR
    head_ptr, _ = _build_linked_list_with_tail(
        list(items), rec_name, rec_spec, interp, is_doubly=is_doubly, is_circular=is_circular
    )
    return head_ptr


def _build_nested_list(
    items: Any,
    rec_name: str,
    rec_spec: TypeSpec,
    interp: Interpreter,
) -> Pointer:
    if not items:
        return NIL_PTR
    return _build_linked_list(items, rec_name, rec_spec, interp)


def _build_binary_tree(
    tree_spec: Any,
    rec_name: str,
    rec_spec: TypeSpec,
    interp: Interpreter,
) -> Pointer:
    """Construye un árbol binario desde una tupla `(raiz, izq, der)` o diccionario."""
    if tree_spec is None:
        return NIL_PTR

    rec_val = interp.default_value_for_type(TypeSpec(kind="named", name=rec_name))
    if not isinstance(rec_val, RecordValue):
        rec_val = interp.default_value_for_type(rec_spec)

    left_field = "izq" if "izq" in rec_val.fields else "hi"
    right_field = "der" if "der" in rec_val.fields else "hd"

    if isinstance(tree_spec, tuple) and len(tree_spec) == 3:
        root_data, left_spec, right_spec = tree_spec
        _populate_record_data_fields(rec_val, rec_spec, root_data, interp)
        ptr = interp.heap.allocate(rec_name, rec_val, line=0, is_initial=True)
        rec_val.fields[left_field] = _build_binary_tree(left_spec, rec_name, rec_spec, interp)
        rec_val.fields[right_field] = _build_binary_tree(right_spec, rec_name, rec_spec, interp)
        return ptr

    if isinstance(tree_spec, dict):
        left_spec = tree_spec.get(left_field, tree_spec.get("izq"))
        right_spec = tree_spec.get(right_field, tree_spec.get("der"))
        data_only = {k: v for k, v in tree_spec.items() if k not in (left_field, right_field, "izq", "der")}
        _populate_record_data_fields(rec_val, rec_spec, data_only, interp)
        ptr = interp.heap.allocate(rec_name, rec_val, line=0, is_initial=True)
        rec_val.fields[left_field] = _build_binary_tree(left_spec, rec_name, rec_spec, interp)
        rec_val.fields[right_field] = _build_binary_tree(right_spec, rec_name, rec_spec, interp)
        return ptr

    # Nodo hoja simple
    _populate_record_data_fields(rec_val, rec_spec, tree_spec, interp)
    return interp.heap.allocate(rec_name, rec_val, line=0, is_initial=True)


def _build_nary_tree(
    forest_spec: Any,
    rec_name: str,
    rec_spec: TypeSpec,
    interp: Interpreter,
) -> Pointer:
    """Construye un árbol n-ario o bosque `primogénito–sigHermano`.

    Acepta:
    - Una tupla `(raiz, [hijo1, hijo2, ...])` para un árbol único.
    - Una lista de árboles `[(r1, [...]), (r2, [...])]` para un bosque de hermanos.
    - Una lista de cadenas `["sol", "sala"]` si el registro es un Trie con campo `car: caracter`.
    """
    if not forest_spec:
        return NIL_PTR

    sample_rec = interp.default_value_for_type(TypeSpec(kind="named", name=rec_name))
    if not isinstance(sample_rec, RecordValue):
        sample_rec = interp.default_value_for_type(rec_spec)

    pri_field = "pri"
    for cand in ("pri", "primogenito", "primerHijo"):
        if cand in sample_rec.fields:
            pri_field = cand
            break
    sib_field = "sigHermano"
    for cand in ("sigHermano", "hermano", "sig"):
        if cand in sample_rec.fields:
            sib_field = cand
            break

    # Si nos pasan una lista de palabras (strings) para un Trie con marca '$'
    if (
        isinstance(forest_spec, list)
        and forest_spec
        and all(isinstance(w, str) for w in forest_spec)
        and "car" in sample_rec.fields
    ):
        trie_forest = _words_to_trie_forest_tuples(forest_spec)
        return _build_nary_tree(trie_forest, rec_name, rec_spec, interp)

    # Si es un único árbol `(dato, [hijos...])`, lo convertimos en bosque de 1 árbol
    if isinstance(forest_spec, tuple) and len(forest_spec) == 2 and isinstance(forest_spec[1], list):
        forest_list = [forest_spec]
    elif isinstance(forest_spec, list):
        forest_list = forest_spec
    else:
        forest_list = [(forest_spec, [])]

    prev_rec: Optional[RecordValue] = None
    first_ptr: Pointer = NIL_PTR

    for item in forest_list:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], list):
            root_val, children = item
        else:
            root_val, children = item, []

        rec_val = interp.default_value_for_type(TypeSpec(kind="named", name=rec_name))
        if not isinstance(rec_val, RecordValue):
            rec_val = interp.default_value_for_type(rec_spec)
        _populate_record_data_fields(rec_val, rec_spec, root_val, interp)
        ptr = interp.heap.allocate(rec_name, rec_val, line=0, is_initial=True)
        if first_ptr.is_nil:
            first_ptr = ptr
        if prev_rec is not None:
            prev_rec.fields[sib_field] = ptr
        rec_val.fields[pri_field] = _build_nary_tree(children, rec_name, rec_spec, interp)
        rec_val.fields[sib_field] = NIL_PTR
        prev_rec = rec_val

    return first_ptr


def _words_to_trie_forest_tuples(words: List[str]) -> List[Tuple[str, List[Any]]]:
    """Convierte una lista de palabras en un bosque ordenado de tuplas `(car, hijos)` con marca `'$'`."""
    tree: Dict[str, List[str]] = {}
    order: List[str] = []
    for w in sorted(set(words)):
        w_marked = w if w.endswith("$") else w + "$"
        ch = w_marked[0]
        rest = w_marked[1:]
        if ch not in tree:
            tree[ch] = []
            order.append(ch)
        if rest:
            tree[ch].append(rest)

    result = []
    for ch in sorted(order):
        subwords = tree[ch]
        children = _words_to_trie_forest_tuples_raw(subwords) if subwords else []
        result.append((ch, children))
    return result


def _words_to_trie_forest_tuples_raw(subwords: List[str]) -> List[Tuple[str, List[Any]]]:
    tree: Dict[str, List[str]] = {}
    for w in subwords:
        if not w:
            continue
        ch = w[0]
        rest = w[1:]
        tree.setdefault(ch, [])
        if rest:
            tree[ch].append(rest)
    # En los Tries de EDA, '$' suele ir al principio o en orden ASCII ('$' < 'a')
    result = []
    for ch in sorted(tree.keys()):
        children = _words_to_trie_forest_tuples_raw(tree[ch]) if tree[ch] else []
        result.append((ch, children))
    return result


# =====================================================================
# Serialización y Verificación de Invariantes desde el VirtualHeap
# =====================================================================

def serialize_runtime_value(
    val: Any,
    tspec: Optional[TypeSpec],
    interp: Interpreter,
    expect_circular: bool = False,
) -> Any:
    """Convierte un valor vivo del intérprete en una estructura Python canónica comparable."""
    if val is UNINITIALIZED:
        return "<NO_INICIALIZADO>"
    if isinstance(val, (int, float, bool, str)):
        return val
    if isinstance(val, BuiltinStack):
        return list(reversed(val.items))
    if isinstance(val, BuiltinQueue):
        return list(val.items)

    if isinstance(val, Pointer):
        if val.is_nil:
            if tspec:
                p_info = get_pointer_target_record(tspec, interp)
                if p_info and p_info[2] in ("linked_list", "doubly_linked_list", "multilevel_list", "nested_list"):
                    return []
            return None
        if tspec:
            p_info = get_pointer_target_record(tspec, interp)
            if p_info:
                _, rec_spec, shape = p_info
                if shape in ("linked_list", "doubly_linked_list"):
                    return _serialize_linked_list(
                        val,
                        rec_spec,
                        interp,
                        is_doubly=(shape == "doubly_linked_list"),
                        expect_circular=expect_circular,
                    )
                if shape == "binary_tree":
                    return _serialize_binary_tree(val, rec_spec, interp)
                if shape == "nary_tree":
                    return _serialize_nary_tree(val, rec_spec, interp)
                if shape in ("multilevel_list", "nested_list"):
                    return _serialize_linked_list(val, rec_spec, interp)
        # Fallback genérico para puntero sin tspec conocido
        node = interp.heap.deref(val, 0)
        return str(node.value)

    if isinstance(val, RecordValue):
        res_spec = interp.resolve_type(tspec) if tspec else None
        if "pri" in val.fields and "ult" in val.fields and isinstance(val.fields["pri"], Pointer):
            # Es un registro con cabecera pri y ult (ej. TAD cola o listaCab)
            pri_tspec = None
            if res_spec and res_spec.kind == "record":
                for fns, ft in res_spec.fields:
                    if "pri" in fns:
                        pri_tspec = ft
                        break
            items = serialize_runtime_value(val.fields["pri"], pri_tspec, interp)
            ult_ptr = val.fields["ult"]
            ult_val = None
            if isinstance(ult_ptr, Pointer) and not ult_ptr.is_nil:
                ult_node = interp.heap.deref(ult_ptr, 0)
                if isinstance(ult_node.value, RecordValue):
                    ult_val = ult_node.value.fields.get("dato")
            return {"lista": items, "ult": ult_val}
        out = {}
        for k, fv in val.fields.items():
            f_tspec = None
            if res_spec and res_spec.kind == "record":
                for fns, ft in res_spec.fields:
                    if k in fns:
                        f_tspec = ft
                        break
            out[k] = serialize_runtime_value(fv, f_tspec, interp)
        return out

    if isinstance(val, VectorValue):
        res_spec = interp.resolve_type(tspec) if tspec else None
        elem_spec = res_spec.elem_type if res_spec and res_spec.kind == "vector" else None
        return [
            serialize_runtime_value(v, elem_spec, interp)
            for _, v in sorted(val.data.items(), key=lambda x: x[0])
            if v is not UNINITIALIZED
        ]

    return val


def _extract_record_payload(rec_val: RecordValue, rec_spec: TypeSpec, interp: Interpreter) -> Any:
    data_fields = _data_fields_of_record(rec_spec, interp)
    if len(data_fields) == 1:
        fn, ft = data_fields[0]
        return serialize_runtime_value(rec_val.fields.get(fn), ft, interp)
    return tuple(serialize_runtime_value(rec_val.fields.get(fn), ft, interp) for fn, ft in data_fields)


def _serialize_linked_list(
    head: Pointer,
    rec_spec: TypeSpec,
    interp: Interpreter,
    is_doubly: bool = False,
    expect_circular: bool = False,
) -> List[Any]:
    if head.is_nil:
        return []
    result: List[Any] = []
    seen_ids: List[int] = []
    seen_set: Set[int] = set()
    cur = head
    prev_ptr = NIL_PTR

    while not cur.is_nil and cur.node_id is not None:
        if cur.node_id in seen_set:
            if expect_circular and cur.node_id == head.node_id:
                break
            # ¡Ciclo accidental detectado en una lista lineal!
            cycle_Preview = " -> ".join(str(x) for x in result[:10])
            raise StructuralAnomaly(
                f"Se detectó un ciclo circular en una lista lineal al volver al nodo #{cur.node_id} "
                f"(recorrido hasta el ciclo: [{cycle_Preview} -> ...]).",
                hint="Probablemente olvidaste poner 'ult↑.sig := nil' (o 'act↑.sig := nil') en el último nodo "
                "al reenganchar punteros.",
            )
        seen_set.add(cur.node_id)
        seen_ids.append(cur.node_id)
        node = interp.heap.deref(cur, 0)
        rec_val: RecordValue = node.value
        if is_doubly and "ant" in rec_val.fields and not expect_circular:
            ant_ptr = rec_val.fields["ant"]
            if isinstance(ant_ptr, Pointer) and ant_ptr.node_id != prev_ptr.node_id:
                raise StructuralAnomaly(
                    f"Enlace doble roto en el {node.summary()}: su puntero 'ant' apunta a {ant_ptr!r}, "
                    f"pero el nodo anterior era {prev_ptr!r}.",
                    hint="En listas doblemente enlazadas debes actualizar tanto 'sig' como 'ant' (y 'pri↑.ant := nil').",
                )
        result.append(_extract_record_payload(rec_val, rec_spec, interp))
        next_field = "sig" if "sig" in rec_val.fields else "prox"
        prev_ptr = cur
        cur = rec_val.fields.get(next_field, NIL_PTR)

    return result


def _serialize_binary_tree(
    root: Pointer,
    rec_spec: TypeSpec,
    interp: Interpreter,
    visited: Optional[Set[int]] = None,
) -> Any:
    if root.is_nil or root.node_id is None:
        return None
    if visited is None:
        visited = set()
    if root.node_id in visited:
        # Algunos ejercicios (como Ej. 38: enhebrar hojas en lista circular o Ej. 47: ABB a lista doble)
        # reutilizan punteros izq/der como lista. Para evitar falsos positivos, cortamos la recursión en el ciclo.
        return f"<enlace #{root.node_id}>"
    visited.add(root.node_id)

    node = interp.heap.deref(root, 0)
    rec_val: RecordValue = node.value
    left_field = "izq" if "izq" in rec_val.fields else "hi"
    right_field = "der" if "der" in rec_val.fields else "hd"
    payload = _extract_record_payload(rec_val, rec_spec, interp)
    left_ser = _serialize_binary_tree(rec_val.fields[left_field], rec_spec, interp, set(visited))
    right_ser = _serialize_binary_tree(rec_val.fields[right_field], rec_spec, interp, set(visited))
    return (payload, left_ser, right_ser)


def _serialize_nary_tree(
    first: Pointer,
    rec_spec: TypeSpec,
    interp: Interpreter,
    visited: Optional[Set[int]] = None,
) -> List[Any]:
    if first.is_nil or first.node_id is None:
        return []
    if visited is None:
        visited = set()

    forest: List[Any] = []
    cur = first
    while not cur.is_nil and cur.node_id is not None:
        if cur.node_id in visited:
            raise StructuralAnomaly(
                f"Ciclo detectado en el bosque n-ario sobre el nodo #{cur.node_id}.",
                hint="Revisa las asignaciones de 'pri' y 'sigHermano' para no enlazar un nodo consigo mismo o con un ancestro.",
            )
        visited.add(cur.node_id)
        node = interp.heap.deref(cur, 0)
        rec_val: RecordValue = node.value

        pri_field = "pri"
        for cand in ("pri", "primogenito", "primerHijo"):
            if cand in rec_val.fields:
                pri_field = cand
                break
        sib_field = "sigHermano"
        for cand in ("sigHermano", "hermano", "sig"):
            if cand in rec_val.fields:
                sib_field = cand
                break

        payload = _extract_record_payload(rec_val, rec_spec, interp)
        children = _serialize_nary_tree(rec_val.fields[pri_field], rec_spec, interp, visited)
        forest.append((payload, children))
        cur = rec_val.fields[sib_field]

    return forest


def format_structure_human(val: Any) -> str:
    """Formatea cualquier estructura serializada para mostrarla de forma legible en terminal."""
    if val is None:
        return "nil"
    if isinstance(val, bool):
        return "verdad" if val else "falso"
    if isinstance(val, tuple) and len(val) == 3:
        # Árbol binario (raiz, izq, der)
        r, izq, der = val
        if izq is None and der is None:
            return f"Hoja({r})"
        return f"Arbol({r}, izq={format_structure_human(izq)}, der={format_structure_human(der)})"
    if isinstance(val, list):
        # Si es bosque n-ario de tuplas (dato, [hijos])
        if val and all(isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], list) for x in val):
            parts = []
            for r, ch in val:
                if not ch:
                    parts.append(f"{r!r}")
                else:
                    parts.append(f"{r!r}[{format_structure_human(ch)}]")
            return ", ".join(parts)
        return "[" + ", ".join(format_structure_human(x) for x in val) + "]"
    return repr(val)
