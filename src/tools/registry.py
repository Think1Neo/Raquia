"""
registry.py - Registro unico de tools de Raquia.

El agente local y el servidor MCP consumen este modulo. Cada tool tiene:
nombre canonico, descripcion para el planner/MCP, callable Python y aliases
compatibles con nombres previos.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any, Callable

from config import DEFAULT_USER_ID, MEMORY_TOP_K, TOP_FINAL


ToolFn = Callable[..., Any]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    fn: ToolFn
    aliases: tuple[str, ...] = field(default_factory=tuple)


def _safe_tool(name: str, fn: ToolFn) -> ToolFn:
    """Devuelve errores estructurados para que el flujo agentico pueda replanear."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            return {
                "ok": False,
                "tool": name,
                "error": f"{type(exc).__name__}: {exc}",
            }

    return wrapper


def _buscar_documentacion(query: str, categoria: str | None = None, top_k: int = TOP_FINAL) -> dict:
    from tools.tool import query as rag_query

    return rag_query.buscar_documentacion(query, categoria=categoria, top_final=top_k)


def _buscar_codigo(
    query: str,
    project_name: str | None = None,
    language: str | None = None,
    top_k: int = TOP_FINAL,
) -> dict:
    from tools.tool import query as rag_query

    return rag_query.buscar_codigo(
        query,
        project_name=project_name,
        language=language,
        top_final=top_k,
    )


def _recordar(query: str, user_id: str = DEFAULT_USER_ID, top_k: int = MEMORY_TOP_K) -> dict:
    from tools.tool import memory

    return memory.recordar(query, user_id=user_id, top_k=top_k)


def _guardar_memoria(hecho: str, importancia: int = 5, user_id: str = DEFAULT_USER_ID) -> dict:
    from tools.tool import memory

    new_id = memory.guardar_memoria_semantica(
        hecho,
        user_id=user_id,
        importancia=importancia,
    )
    return {"ok": True, "id": new_id, "status": "guardado"}


def _guardar_recuerdo(contenido: str, user_id: str = DEFAULT_USER_ID) -> dict:
    from tools.tool import memory

    new_id = memory.guardar_recuerdo(contenido, user_id=user_id)
    return {"ok": True, "id": new_id, "status": "guardado"}


def _listar_tareas(user_id: str = DEFAULT_USER_ID, estado: str | None = None) -> dict:
    from tools.tool import tasks

    return {"ok": True, "tareas": tasks.listar_tareas(user_id=user_id, estado=estado)}


def _crear_tarea(
    titulo: str,
    descripcion: str = "",
    prioridad: int = 3,
    user_id: str = DEFAULT_USER_ID,
) -> dict:
    from tools.tool import tasks

    new_id = tasks.crear_tarea(
        titulo,
        descripcion=descripcion,
        prioridad=prioridad,
        user_id=user_id,
    )
    return {"ok": True, "id": new_id, "status": "creada"}


def _actualizar_tarea(
    tarea_id: int,
    estado: str | None = None,
    titulo: str | None = None,
    descripcion: str | None = None,
    prioridad: int | None = None,
) -> dict:
    from tools.tool import tasks

    updated = tasks.actualizar_tarea(
        tarea_id,
        estado=estado,
        titulo=titulo,
        descripcion=descripcion,
        prioridad=prioridad,
    )
    return {"ok": updated, "status": "actualizada" if updated else "no_encontrada"}


def _ingest_code(path: str, project_name: str = "default") -> dict:
    from tools.tool.ingest_code import ingest_code_path

    return ingest_code_path(path, project_name=project_name)


def _ingest_document(path: str) -> dict:
    from rag.ingest import ingest_document_path

    return ingest_document_path(path)


def build_specs(user_id: str = DEFAULT_USER_ID) -> list[ToolSpec]:
    def with_user(fn: ToolFn) -> ToolFn:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            kwargs.setdefault("user_id", user_id)
            return fn(*args, **kwargs)

        return wrapper

    specs = [
        ToolSpec(
            name="rag_search",
            aliases=("buscar_documentacion",),
            fn=_buscar_documentacion,
            description="Tool de consulta RAG para documentacion/notas propias. Invocala solo cuando haga falta contexto externo.",
        ),
        ToolSpec(
            name="code_search",
            aliases=("buscar_codigo",),
            fn=_buscar_codigo,
            description="Tool de consulta sobre codigo indexado. Invocala solo si la respuesta depende del estado real del proyecto.",
        ),
        ToolSpec(
            name="memory_search",
            aliases=("recordar",),
            fn=with_user(_recordar),
            description="Recupera memoria semantica y recuerdos del usuario.",
        ),
        ToolSpec(
            name="save_memory",
            aliases=("guardar_memoria",),
            fn=with_user(_guardar_memoria),
            description="Guarda un hecho estable e importante sobre el usuario o sus proyectos.",
        ),
        ToolSpec(
            name="save_recuerdo",
            aliases=("guardar_recuerdo",),
            fn=with_user(_guardar_recuerdo),
            description="Guarda una nota o recuerdo recuperable mas adelante.",
        ),
        ToolSpec(
            name="list_tasks",
            aliases=("listar_tareas",),
            fn=with_user(_listar_tareas),
            description="Lista tareas del backlog personal, opcionalmente por estado.",
        ),
        ToolSpec(
            name="create_task",
            aliases=("crear_tarea",),
            fn=with_user(_crear_tarea),
            description="Crea una tarea en el backlog personal.",
        ),
        ToolSpec(
            name="update_task",
            aliases=("actualizar_tarea",),
            fn=_actualizar_tarea,
            description="Actualiza estado, titulo, descripcion o prioridad de una tarea.",
        ),
        ToolSpec(
            name="ingest_code",
            aliases=("index_code",),
            fn=_ingest_code,
            description="Indexa un repositorio o carpeta de codigo en code_chunks para code_search.",
        ),
        ToolSpec(
            name="ingest_document",
            aliases=("index_document",),
            fn=_ingest_document,
            description="Indexa un archivo o carpeta de documentos en knowledge_chunks para rag_search.",
        ),
    ]
    return [
        ToolSpec(
            name=spec.name,
            aliases=spec.aliases,
            description=spec.description,
            fn=_safe_tool(spec.name, spec.fn),
        )
        for spec in specs
    ]


def build_registry(user_id: str = DEFAULT_USER_ID, include_aliases: bool = True) -> dict[str, ToolFn]:
    registry: dict[str, ToolFn] = {}
    for spec in build_specs(user_id=user_id):
        registry[spec.name] = spec.fn
        if include_aliases:
            for alias in spec.aliases:
                registry[alias] = spec.fn
    return registry


def tools_description(user_id: str = DEFAULT_USER_ID) -> str:
    lines = ["Tools disponibles:"]
    for spec in build_specs(user_id=user_id):
        aliases = f" aliases={', '.join(spec.aliases)}" if spec.aliases else ""
        lines.append(f"  {spec.name}(...) -> {spec.description}{aliases}")
    return "\n".join(lines)


TOOLS_DESCRIPTION = tools_description()
