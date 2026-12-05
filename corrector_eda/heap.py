"""Simulador de Memoria Dinámica (VirtualHeap), Punteros, Registros y Auditoría de Examen."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import copy


class _UninitializedSentinel:
    def __repr__(self) -> str:
        return "<NO_INICIALIZADO>"


UNINITIALIZED = _UninitializedSentinel()


class EDARuntimeError(Exception):
    """Error de ejecución o de reglas semánticas de examen en EDA."""

    def __init__(
        self,
        category: str,
        message: str,
        line: int = 1,
        hint: str = "",
    ):
        super().__init__(message)
        self.category = category
        self.message = message
        self.line = line
        self.hint = hint

    def format_diagnostic(self, source_lines: Optional[List[str]] = None) -> str:
        out = [f"❌ ERROR DE EJECUCIÓN [{self.category}] (Línea {self.line}): {self.message}"]
        if source_lines and 1 <= self.line <= len(source_lines):
            out.append(f"    {self.line:4d} | {source_lines[self.line - 1]}")
        if self.hint:
            out.append(f"    💡 Pista de examen: {self.hint}")
        return "\n".join(out)


@dataclass(frozen=True)
class Pointer:
    """Representa un valor puntero en EDA (`nil` si `node_id is None`)."""

    node_id: Optional[int] = None
    target_type: Optional[str] = None

    @property
    def is_nil(self) -> bool:
        return self.node_id is None

    def __repr__(self) -> str:
        if self.node_id is None:
            return "nil"
        return f"↑#{self.node_id}"


NIL_PTR = Pointer(None, None)


class RecordValue:
    """Instancia en memoria de un `registro ... freg`."""

    def __init__(self, type_name: str, fields: Dict[str, Any]):
        self.type_name = type_name
        self.fields: Dict[str, Any] = dict(fields)

    def clone(self) -> "RecordValue":
        cloned_fields = {}
        for k, v in self.fields.items():
            if isinstance(v, RecordValue):
                cloned_fields[k] = v.clone()
            elif isinstance(v, VectorValue):
                cloned_fields[k] = v.clone()
            else:
                cloned_fields[k] = v
        return RecordValue(self.type_name, cloned_fields)

    def get_field(self, name: str, line: int) -> Any:
        if name not in self.fields:
            avail = ", ".join(self.fields.keys())
            raise EDARuntimeError(
                "CAMPO_INEXISTENTE",
                f"El registro '{self.type_name}' no tiene ningún campo llamado '{name}' (campos disponibles: {avail}).",
                line=line,
            )
        val = self.fields[name]
        if val is UNINITIALIZED:
            raise EDARuntimeError(
                "LECTURA_NO_INICIALIZADA",
                f"Se intentó leer el campo '.{name}' antes de asignarle un valor.",
                line=line,
                hint="Asegúrate de inicializar todos los campos de un nodo creado con nuevoDato() antes de leerlos.",
            )
        return val

    def set_field(self, name: str, value: Any, line: int) -> None:
        if name not in self.fields:
            avail = ", ".join(self.fields.keys())
            raise EDARuntimeError(
                "CAMPO_INEXISTENTE",
                f"El registro '{self.type_name}' no tiene ningún campo llamado '{name}' (campos disponibles: {avail}).",
                line=line,
            )
        self.fields[name] = clone_value_if_composite(value)

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in self.fields.items())
        return f"Reg({items})"


class VectorValue:
    """Instancia de `vector[low..high] de T` (soporta índices enteros o caracteres)."""

    def __init__(self, low: Any, high: Any, elem_factory: Callable[[], Any]):
        self.low = low
        self.high = high
        self.elem_factory = elem_factory
        self.data: Dict[Any, Any] = {}
        for k in self._iter_keys(low, high):
            self.data[k] = elem_factory()

    @staticmethod
    def _iter_keys(low: Any, high: Any) -> List[Any]:
        if isinstance(low, str) and isinstance(high, str) and len(low) == 1 and len(high) == 1:
            return [chr(c) for c in range(ord(low), ord(high) + 1)]
        return list(range(int(low), int(high) + 1))

    def _check_index(self, idx: Any, line: int) -> None:
        if idx not in self.data:
            raise EDARuntimeError(
                "INDICE_FUERA_DE_RANGO",
                f"Índice {idx!r} fuera del rango del vector [{self.low!r}..{self.high!r}].",
                line=line,
                hint="Recuerda que en EDA los vectores e índices de cadenas suelen empezar en 1, no en 0.",
            )

    def get_item(self, idx: Any, line: int) -> Any:
        self._check_index(idx, line)
        val = self.data[idx]
        if val is UNINITIALIZED:
            raise EDARuntimeError(
                "LECTURA_NO_INICIALIZADA",
                f"Se intentó leer la casilla del vector en [{idx!r}] antes de inicializarla.",
                line=line,
            )
        return val

    def set_item(self, idx: Any, value: Any, line: int) -> None:
        self._check_index(idx, line)
        self.data[idx] = clone_value_if_composite(value)

    def clone(self) -> "VectorValue":
        nv = VectorValue(self.low, self.high, self.elem_factory)
        for k, v in self.data.items():
            nv.data[k] = clone_value_if_composite(v)
        return nv


def clone_value_if_composite(val: Any) -> Any:
    if isinstance(val, RecordValue):
        return val.clone()
    if isinstance(val, VectorValue):
        return val.clone()
    if isinstance(val, list):
        return list(val)
    return val


@dataclass
class HeapNode:
    node_id: int
    type_name: str
    value: Any  # Normalmente RecordValue
    allocated_at_line: int = 0
    is_initial: bool = False
    freed: bool = False
    freed_at_line: Optional[int] = None

    def summary(self) -> str:
        if isinstance(self.value, RecordValue):
            # Mostrar campos no puntero para identificar el nodo fácilmente
            interesting = {
                k: v
                for k, v in self.value.fields.items()
                if not isinstance(v, Pointer) and v is not UNINITIALIZED
            }
            if interesting:
                fields_str = ", ".join(f"{k}={v!r}" for k, v in interesting.items())
                return f"nodo #{self.node_id} ({fields_str})"
        return f"nodo #{self.node_id}"


@dataclass
class HeapAuditReport:
    leaked_nodes: List[HeapNode] = field(default_factory=list)
    new_nodes_retained: List[HeapNode] = field(default_factory=list)
    total_initial_nodes: int = 0
    total_allocated_by_user: int = 0
    total_freed_by_user: int = 0
    deref_count: int = 0


class VirtualHeap:
    """Heap simulado para auditar nuevoDato, disponer, fugas y reutilización in-place."""

    def __init__(self) -> None:
        self.nodes: Dict[int, HeapNode] = {}
        self.next_id: int = 1
        self.deref_count: int = 0
        self.user_alloc_count: int = 0
        self.user_free_count: int = 0
        # Contexto para detectar si un fallo de nil ocurrió en el lado derecho de un `and`/`or`
        self.non_short_circuit_context: Optional[str] = None

    def allocate(
        self,
        type_name: str,
        initial_value: Any,
        line: int = 0,
        is_initial: bool = False,
    ) -> Pointer:
        nid = self.next_id
        self.next_id += 1
        node = HeapNode(
            node_id=nid,
            type_name=type_name,
            value=initial_value,
            allocated_at_line=line,
            is_initial=is_initial,
            freed=False,
        )
        self.nodes[nid] = node
        if not is_initial:
            self.user_alloc_count += 1
        return Pointer(node_id=nid, target_type=type_name)

    def free(self, ptr: Any, line: int) -> None:
        if not isinstance(ptr, Pointer):
            raise EDARuntimeError(
                "DISPONER_NO_PUNTERO",
                f"disponer() requiere una variable puntero, pero recibió {ptr!r}.",
                line=line,
            )
        if ptr.is_nil or ptr.node_id is None:
            raise EDARuntimeError(
                "DISPONER_NIL",
                "Se llamó a disponer(p) con un puntero que vale 'nil'.",
                line=line,
                hint="Nunca puedes liberar un puntero nulo. Comprueba 'p ≠ nil' antes de hacer disponer(p).",
            )
        node = self.nodes.get(ptr.node_id)
        if node is None:
            raise EDARuntimeError(
                "PUNTERO_INVALIDO",
                f"Puntero inválido #{ptr.node_id} en disponer().",
                line=line,
            )
        if node.freed:
            raise EDARuntimeError(
                "DOBLE_DISPONER",
                f"Doble liberación (double-free): el {node.summary()} ya había sido liberado en la línea {node.freed_at_line}.",
                line=line,
                hint="Cuidado con tener dos punteros apuntando al mismo nodo y hacer disponer() de ambos.",
            )
        node.freed = True
        node.freed_at_line = line
        self.user_free_count += 1

    def deref(self, ptr: Any, line: int) -> HeapNode:
        if ptr is UNINITIALIZED:
            raise EDARuntimeError(
                "PUNTERO_NO_INICIALIZADO",
                "Se intentó desreferenciar ('↑' / '^') un puntero al que aún no se le ha asignado valor.",
                line=line,
            )
        if not isinstance(ptr, Pointer):
            raise EDARuntimeError(
                "DESREFERENCIA_NO_PUNTERO",
                f"El operador '↑' ('^') solo puede aplicarse a punteros, no a {ptr!r}.",
                line=line,
            )
        if ptr.is_nil or ptr.node_id is None:
            if self.non_short_circuit_context:
                op_used = self.non_short_circuit_context
                better = "andthen" if op_used == "and" else "orelse"
                raise EDARuntimeError(
                    "CORTOCIRCUITO_EXAMEN",
                    f"Desreferencia de puntero 'nil' al evaluar el lado derecho de '{op_used}'.",
                    line=line,
                    hint=f"¡Trampa clásica de examen! Has usado '{op_used}' en lugar de '{better}'. "
                    f"En EDA, '{op_used}' evalúa AMBOS lados aunque el primero ya decida la condición. "
                    f"Usa siempre '{better}' cuando el segundo operando desreferencie un puntero (ej. p↑.dato).",
                )
            raise EDARuntimeError(
                "DESREFERENCIA_NIL",
                "Desreferencia de puntero nulo ('nil↑'): se intentó acceder a un nodo a través de un puntero que vale 'nil'.",
                line=line,
                hint="Revisa tu condición de parada o el caso base para asegurarte de que el puntero no sea 'nil' antes de hacer '↑'.",
            )
        node = self.nodes.get(ptr.node_id)
        if node is None:
            raise EDARuntimeError(
                "PUNTERO_INVALIDO",
                f"El puntero apunta a una dirección inexistente (#{ptr.node_id}).",
                line=line,
            )
        if node.freed:
            raise EDARuntimeError(
                "USO_TRAS_DISPONER",
                f"Acceso a memoria ya liberada (use-after-free): intentaste usar el {node.summary()}, "
                f"que ya fue destruido con disponer() en la línea {node.freed_at_line}.",
                line=line,
                hint="Recuerda la regla 'Salvar antes de Romper': guarda 'sig := act↑.sig' ANTES de llamar a 'disponer(act)'.",
            )
        self.deref_count += 1
        return node

    def collect_reachable_ids(self, root_values: List[Any]) -> Set[int]:
        """Calcula el conjunto de node_ids alcanzables desde las raíces vivas al acabar el algoritmo."""
        visited: Set[int] = set()
        stack: List[Any] = list(root_values)
        while stack:
            cur = stack.pop()
            if isinstance(cur, Pointer):
                if not cur.is_nil and cur.node_id is not None and cur.node_id not in visited:
                    node = self.nodes.get(cur.node_id)
                    if node and not node.freed:
                        visited.add(cur.node_id)
                        stack.append(node.value)
            elif isinstance(cur, RecordValue):
                for fv in cur.fields.values():
                    stack.append(fv)
            elif isinstance(cur, VectorValue):
                for vv in cur.data.values():
                    stack.append(vv)
            elif isinstance(cur, (list, tuple)):
                stack.extend(cur)
        return visited

    def audit(self, root_values: List[Any]) -> HeapAuditReport:
        reachable = self.collect_reachable_ids(root_values)
        leaked: List[HeapNode] = []
        new_retained: List[HeapNode] = []
        initial_count = 0

        for nid, node in sorted(self.nodes.items()):
            if node.is_initial:
                initial_count += 1
            if not node.freed and nid not in reachable:
                leaked.append(node)
            if not node.freed and nid in reachable and not node.is_initial:
                new_retained.append(node)

        return HeapAuditReport(
            leaked_nodes=leaked,
            new_nodes_retained=new_retained,
            total_initial_nodes=initial_count,
            total_allocated_by_user=self.user_alloc_count,
            total_freed_by_user=self.user_free_count,
            deref_count=self.deref_count,
        )
