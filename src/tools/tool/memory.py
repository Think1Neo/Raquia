"""
memory.py — Memoria a largo plazo del agente

Usa el mismo pipeline híbrido (vectorial + FTS + RRF) de rag.py, aplicado a:

  - memoria_semantica : hechos/preferencias persistentes del usuario
                         ("trabaja en Python", "prefiere FastAPI", etc.)
  - recuerdos         : memoria de propósito general con refuerzo
                         (score + access_count se incrementan al recuperarse)
"""

import datetime
import logs as L
import rag
from config import DEFAULT_USER_ID, MEMORY_TOP_K, TOP_K
from tools.tool.query import _buscar_fts, _buscar_vectorial, _fusionar_rrf, _top_n, reescribir_query


# ── Memoria semántica (hechos) ───────────────────────────────────────────────

def buscar_memoria_semantica(query: str, user_id: str = DEFAULT_USER_ID,
                              top_k: int = MEMORY_TOP_K) -> list[dict]:
    L.seccion("Memoria · semántica", "memoria")

    keywords = reescribir_query(query, filtrar_stopwords=True)
    vec = rag.embed(keywords)

    select_cols = ["id AS id", "importancia AS importancia", "metadata AS metadata", "created_at AS created_at"]
    where_sql, where_params = "user_id = %s", (user_id,)

    lista_vector = _buscar_vectorial("memoria_semantica", "hecho", select_cols, vec, TOP_K, where_sql, where_params)
    lista_fts = _buscar_fts("memoria_semantica", "hecho", "spanish", "", select_cols, keywords, TOP_K, where_sql, where_params)

    merged = _fusionar_rrf(lista_vector, lista_fts, key_fn=lambda x: x["id"]) if lista_fts else lista_vector

    for c in merged:
        c["titulo"] = f"hecho#{c['id']}"
        c["contenido"] = c["contenido"]

    chunks = _top_n(merged, top_k, titulo_key="titulo")
    for c in chunks:
        c["hecho"] = c.pop("contenido")
        c.pop("titulo", None)
    return chunks


def guardar_memoria_semantica(hecho: str, user_id: str = DEFAULT_USER_ID, importancia: int = 5) -> int:
    L.seccion("Memoria · guardando hecho", "memoria")
    L.dato("user_id", user_id)
    L.dato("hecho", hecho)
    L.dato("importancia", importancia)

    importancia = max(1, min(10, int(importancia)))
    vec = rag.embed(hecho)
    vec_str = rag.vector_literal(vec)

    with rag.get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO perfil_usuario (user_id)
            VALUES (%s)
            ON CONFLICT (user_id) DO NOTHING
        """, (user_id,))
        cur.execute("""
            INSERT INTO memoria_semantica (user_id, hecho, embedding, importancia)
            VALUES (%s, %s, %s::vector, %s)
            RETURNING id
        """, (user_id, hecho, vec_str, importancia))
        new_id = cur.fetchone()[0]
        conn.commit()

    L.ok(f"hecho guardado con id={new_id}")
    L.separador()
    return new_id


# ── Recuerdos (memoria general con refuerzo) ─────────────────────────────────

def buscar_recuerdos(query: str, user_id: str = DEFAULT_USER_ID,
                      top_k: int = MEMORY_TOP_K, reforzar: bool = True) -> list[dict]:
    """Busca en `recuerdos` y, si `reforzar`, incrementa score/access_count
    de los recuerdos recuperados (refuerzo tipo memoria humana)."""
    L.seccion("Memoria · recuerdos", "memoria")

    keywords = reescribir_query(query, filtrar_stopwords=True)
    vec = rag.embed(keywords)

    select_cols = ["id AS id", "score AS score", "access_count AS access_count", "metadata AS metadata", "created_at AS created_at"]
    where_sql, where_params = "user_id = %s", (user_id,)

    lista_vector = _buscar_vectorial("recuerdos", "contenido", select_cols, vec, TOP_K, where_sql, where_params)
    lista_fts = _buscar_fts("recuerdos", "contenido", "spanish", "", select_cols, keywords, TOP_K, where_sql, where_params)

    merged = _fusionar_rrf(lista_vector, lista_fts, key_fn=lambda x: x["id"]) if lista_fts else lista_vector

    for c in merged:
        c["titulo"] = f"recuerdo#{c['id']}"

    chunks = _top_n(merged, top_k, titulo_key="titulo")

    if reforzar and chunks:
        ids = [c["id"] for c in chunks]
        with rag.get_conn() as conn, conn.cursor() as cur:
            cur.execute("""
                UPDATE recuerdos
                SET access_count = access_count + 1,
                    score = score + 0.1,
                    last_access = NOW()
                WHERE id = ANY(%s)
            """, (ids,))
            conn.commit()
        L.ok(f"refuerzo aplicado a {len(ids)} recuerdo(s)")

    for c in chunks:
        c.pop("titulo", None)
    return chunks


def guardar_recuerdo(contenido: str, user_id: str = DEFAULT_USER_ID,
                      metadata: dict | None = None) -> int:
    L.seccion("Memoria · guardando recuerdo", "memoria")
    L.dato("user_id", user_id)
    L.dato("contenido", contenido[:80] + ("…" if len(contenido) > 80 else ""))

    vec = rag.embed(contenido)
    vec_str = rag.vector_literal(vec)
    metadata = metadata or {}

    import json
    with rag.get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO perfil_usuario (user_id)
            VALUES (%s)
            ON CONFLICT (user_id) DO NOTHING
        """, (user_id,))
        cur.execute("""
            INSERT INTO recuerdos (user_id, contenido, embedding, metadata)
            VALUES (%s, %s, %s::vector, %s::jsonb)
            RETURNING id
        """, (user_id, contenido, vec_str, json.dumps(metadata)))
        new_id = cur.fetchone()[0]
        conn.commit()

    L.ok(f"recuerdo guardado con id={new_id}")
    L.separador()
    return new_id


# ── Búsqueda combinada (lo que expone la tool MCP "recordar") ───────────────

def recordar(query: str, user_id: str = DEFAULT_USER_ID, top_k: int = MEMORY_TOP_K) -> dict:
    """Combina hechos persistentes (memoria_semantica) y recuerdos generales
    en una sola respuesta, ordenados por relevancia/score."""
    hechos = buscar_memoria_semantica(query, user_id=user_id, top_k=top_k)
    recuerdos = buscar_recuerdos(query, user_id=user_id, top_k=top_k)

    for h in hechos:
        h["tipo"] = "hecho"
    for r in recuerdos:
        r["tipo"] = "recuerdo"
        r["hecho"] = r.pop("contenido")

    combinados = sorted(
        hechos + recuerdos,
        key=lambda x: x.get("rerank_score", x.get("similitud", 0.0)),
        reverse=True,
    )[:top_k]

    return {"resultados": combinados}
