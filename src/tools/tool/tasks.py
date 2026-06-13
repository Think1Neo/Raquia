"""
tasks.py — Gestión de tareas (tabla `tareas`)

Pequeño CRUD para que el agente pueda llevar un backlog de tareas de
programación: crear, listar, marcar progreso/completadas, etc.
"""

import datetime
import json

import logs as L
from config import DEFAULT_USER_ID
from rag import get_conn

ESTADOS_VALIDOS = {"pendiente", "en_progreso", "bloqueada", "completada", "cancelada"}


def _serializar(item: dict) -> dict:
    for k, v in item.items():
        if isinstance(v, (datetime.datetime, datetime.date)):
            item[k] = v.isoformat()
    return item


def listar_tareas(user_id: str = DEFAULT_USER_ID, estado: str | None = None) -> list[dict]:
    L.seccion("Tareas · listar", "paso")
    sql = "SELECT id, titulo, descripcion, estado, prioridad, metadata, created_at, updated_at, completed_at FROM tareas WHERE user_id = %s"
    params = [user_id]
    if estado:
        sql += " AND estado = %s"
        params.append(estado)
    sql += " ORDER BY prioridad ASC, created_at DESC"

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()

    tareas = [_serializar(dict(zip(cols, r))) for r in rows]
    L.ok(f"{len(tareas)} tarea(s) encontradas")
    return tareas


def crear_tarea(titulo: str, descripcion: str = "", prioridad: int = 3,
                 user_id: str = DEFAULT_USER_ID) -> int:
    L.seccion("Tareas · crear", "paso")
    prioridad = max(1, min(5, int(prioridad)))

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO perfil_usuario (user_id)
            VALUES (%s)
            ON CONFLICT (user_id) DO NOTHING
        """, (user_id,))
        cur.execute("""
            INSERT INTO tareas (user_id, titulo, descripcion, prioridad)
            VALUES (%s, %s, %s, %s)
            RETURNING id
        """, (user_id, titulo, descripcion, prioridad))
        new_id = cur.fetchone()[0]
        conn.commit()

    L.ok(f"tarea creada con id={new_id}: {titulo}")
    return new_id


def actualizar_tarea(tarea_id: int, estado: str | None = None,
                      titulo: str | None = None, descripcion: str | None = None,
                      prioridad: int | None = None) -> bool:
    L.seccion("Tareas · actualizar", "paso")

    sets, params = [], []
    if estado is not None:
        if estado not in ESTADOS_VALIDOS:
            raise ValueError(f"estado inválido: {estado}. Válidos: {ESTADOS_VALIDOS}")
        sets.append("estado = %s")
        params.append(estado)
        if estado == "completada":
            sets.append("completed_at = NOW()")
    if titulo is not None:
        sets.append("titulo = %s")
        params.append(titulo)
    if descripcion is not None:
        sets.append("descripcion = %s")
        params.append(descripcion)
    if prioridad is not None:
        sets.append("prioridad = %s")
        params.append(max(1, min(5, int(prioridad))))

    if not sets:
        L.warn("nada que actualizar")
        return False

    params.append(tarea_id)
    sql = f"UPDATE tareas SET {', '.join(sets)} WHERE id = %s"

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        updated = cur.rowcount > 0
        conn.commit()

    if updated:
        L.ok(f"tarea {tarea_id} actualizada")
    else:
        L.warn(f"tarea {tarea_id} no encontrada")
    return updated
