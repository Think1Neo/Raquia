"""
query.py — Núcleo de RAG híbrido (vectorial + full-text search + RRF + CRAG)

Pipeline (igual para `knowledge_chunks` y `code_chunks`, sólo cambian
la tabla, el idioma del FTS y las columnas seleccionadas):

  1. reescribir_query   → extrae keywords relevantes de la pregunta
  2. _buscar_vectorial   → top_k por similitud coseno (pgvector / HNSW)
  3. _buscar_fts         → top_k por ts_rank (GIN)
  4. _fusionar_rrf       → combina ambas listas con Reciprocal Rank Fusion
  5. _top_n              → recorta a top_final respetando presupuesto de chars
  6. evaluar_contexto    → CRAG: ¿el mejor score supera el umbral?
"""

import datetime
import re
import rag

import logs as L
from config import (
    CONTEXT_BUDGET_CHARS,
    CRAG_SCORE_THRESHOLD,
    RRF_K,
    TOP_FINAL,
    TOP_K,
)

# ── Stopwords en español (para queries sobre documentación) ────────────────
_STOPWORDS = {
    "qué", "cuál", "cuáles", "cuánto", "cuánta", "cuántos", "cuántas",
    "cómo", "dónde", "cuándo", "por", "para", "es", "son", "fue", "era",
    "ser", "estar", "hay", "tiene", "tienen", "tengo", "puedo", "debo",
    "quiero", "necesito", "me", "mi", "mis", "tu", "sus", "se", "lo", "la",
    "los", "las", "le", "les", "un", "una", "unos", "unas", "el", "del", "al",
    "con", "sin", "sobre", "entre", "que", "más", "muy", "poco", "mucho",
    "bien", "mal", "sí", "no", "también", "pero", "aunque", "porque", "como",
    "cuando", "donde", "tanto", "todo", "toda", "todos", "todas", "este",
    "esta", "estos", "estas", "ese", "esa", "esos", "esas", "aquel", "aquella",
    "and", "the", "for", "with", "from", "this", "that", "code", "function",
}


# ── Utilidades ───────────────────────────────────────────────────────────

def _serializar(item: dict) -> dict:
    """Convierte tipos no-JSON-serializables (datetime, etc.) a str."""
    for k, v in item.items():
        if isinstance(v, (datetime.datetime, datetime.date)):
            item[k] = v.isoformat()
    return item


def reescribir_query(pregunta: str, filtrar_stopwords: bool = True) -> str:
    """Extrae las palabras clave relevantes de una pregunta en lenguaje natural."""
    tokens = re.findall(r"\b\w{2,}\b", pregunta.lower())
    if filtrar_stopwords:
        keywords = [t for t in tokens if t not in _STOPWORDS and len(t) >= 3]
    else:
        keywords = [t for t in tokens if len(t) >= 2]
    resultado = " ".join(keywords) if keywords else pregunta
    L.dato("keywords extraídas", resultado)
    if filtrar_stopwords:
        L.dato("tokens descartados (stopwords)", len(tokens) - len(keywords))
    return resultado


# ── Paso 2a: búsqueda vectorial ─────────────────────────────────────────────

def _buscar_vectorial(
    from_sql: str,
    content_field: str,
    select_cols: list[str],
    embedding: list[float],
    top_k: int = TOP_K,
    where_sql: str = "",
    where_params: tuple = (),
) -> list[dict]:
    L.info(f"búsqueda vectorial  {L._DIM}top_k={top_k}  tabla={from_sql.split()[0]}{L._R}")
    vec_str = rag.vector_literal(embedding)
    cols = ", ".join(select_cols)
    where_clause = f"WHERE {where_sql}" if where_sql else ""
    sql = f"""
        SELECT {cols}, {content_field} AS contenido,
               1 - (embedding <=> %s::vector) AS similitud
        FROM {from_sql}
        {where_clause}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    params = [vec_str, *where_params, vec_str, top_k]

    with rag.get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        col_names = [d[0] for d in cur.description]
        rows = cur.fetchall()

    results = []
    for row in rows:
        item = _serializar(dict(zip(col_names, row)))
        item["similitud"] = round(float(item["similitud"]), 4)
        item["fuente"] = "vector"
        results.append(item)

    L.ok(f"{len(results)} chunks vectoriales recuperados")
    return results


# ── Paso 2b: full-text search ───────────────────────────────────────────────

def _buscar_fts(
    from_sql: str,
    content_field: str,
    fts_lang: str,
    fts_prefix: str,
    select_cols: list[str],
    keywords: str,
    top_k: int = TOP_K,
    where_sql: str = "",
    where_params: tuple = (),
) -> list[dict]:
    tokens = [w.strip() for w in keywords.split() if len(w.strip()) >= 2]
    if not tokens:
        L.warn("FTS saltado — sin tokens válidos")
        return []

    query_fts = " | ".join(tokens)
    L.info(f'búsqueda FTS  {L._DIM}lang={fts_lang} query="{query_fts}" top_k={top_k}{L._R}')

    cols = ", ".join(select_cols)
    where_clause = f"WHERE {fts_prefix}fts_tokens @@ to_tsquery('{fts_lang}', %s)"
    if where_sql:
        where_clause += f" AND {where_sql}"

    sql = f"""
        SELECT {cols}, {content_field} AS contenido,
               ts_rank({fts_prefix}fts_tokens, to_tsquery('{fts_lang}', %s)) AS rank
        FROM {from_sql}
        {where_clause}
        ORDER BY rank DESC
        LIMIT %s
    """
    params = [query_fts, query_fts, *where_params, top_k]

    try:
        with rag.get_conn() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            col_names = [d[0] for d in cur.description]
            rows = cur.fetchall()
    except Exception as e:
        L.warn(f"FTS falló: {e}")
        return []

    results = []
    for row in rows:
        item = _serializar(dict(zip(col_names, row)))
        item["similitud"] = round(float(item.pop("rank")), 4)
        item["fuente"] = "fts"
        results.append(item)

    L.ok(f"{len(results)} chunks FTS recuperados")
    return results


# ── Paso 2c: Reciprocal Rank Fusion ─────────────────────────────────────────

def _fusionar_rrf(lista_vector: list[dict], lista_fts: list[dict], key_fn, k: int = RRF_K) -> list[dict]:
    L.info(f"fusión RRF  {L._DIM}k={k}  vectorial={len(lista_vector)}  fts={len(lista_fts)}{L._R}")

    scores: dict = {}
    for rank, item in enumerate(lista_vector, start=1):
        key = key_fn(item)
        scores.setdefault(key, {**item, "rrf_score": 0.0, "_vec_rank": None, "_fts_rank": None})
        scores[key]["rrf_score"] += 1.0 / (k + rank)
        scores[key]["_vec_rank"] = rank

    for rank, item in enumerate(lista_fts, start=1):
        key = key_fn(item)
        scores.setdefault(key, {**item, "rrf_score": 0.0, "_vec_rank": None, "_fts_rank": None})
        scores[key]["rrf_score"] += 1.0 / (k + rank)
        scores[key]["_fts_rank"] = rank

    merged = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)
    ambas = sum(1 for c in merged if c.get("_vec_rank") and c.get("_fts_rank"))
    L.ok(f"{len(merged)} chunks tras RRF  {L._DIM}({ambas} aparecen en ambas ramas){L._R}")
    return merged


# ── Paso 2d: top-N respetando presupuesto de contexto ───────────────────────

def _top_n(chunks: list[dict], top_n: int = TOP_FINAL, titulo_key: str = "titulo") -> list[dict]:
    seleccionados = []
    chars_usados = 0
    L.info(f"seleccionando top-{top_n}  {L._DIM}presupuesto={CONTEXT_BUDGET_CHARS} chars{L._R}")

    for i, c in enumerate(chunks[:top_n]):
        chunk_chars = len(c["contenido"])
        score = round(c.get("rrf_score", c.get("similitud", 0.0)), 4)
        titulo = str(c.get(titulo_key, "?"))

        if chars_usados + chunk_chars > CONTEXT_BUDGET_CHARS:
            disponible = CONTEXT_BUDGET_CHARS - chars_usados
            if disponible > 200:
                c = {**c, "contenido": c["contenido"][:disponible]}
                seleccionados.append({**c, "rerank_score": score})
                L.chunk_item(i + 1, titulo, score, c["fuente"], disponible)
                L.warn(f"chunk truncado a {disponible} chars (presupuesto agotado)")
            break

        seleccionados.append({**c, "rerank_score": score})
        L.chunk_item(i + 1, titulo, score, c["fuente"], chunk_chars)
        chars_usados += chunk_chars

    L.dato("total chars en contexto", f"{chars_usados} / {CONTEXT_BUDGET_CHARS}")
    return seleccionados


# ── Paso 3: CRAG ─────────────────────────────────────────────────────────────

def evaluar_contexto(chunks: list[dict]) -> bool:
    if not chunks:
        L.warn("CRAG: sin chunks → sin contexto relevante")
        return False

    top = chunks[0]
    score = top.get("rerank_score", top.get("rrf_score", top.get("similitud", 0.0)))
    L.dato("CRAG top score", f"{score:.4f}")
    L.dato("CRAG umbral", CRAG_SCORE_THRESHOLD)

    resultado = score >= CRAG_SCORE_THRESHOLD
    if resultado:
        L.ok(f"CRAG: contexto relevante — {len(chunks)} chunks útiles")
    else:
        L.warn(f"CRAG: score bajo ({score:.4f} < {CRAG_SCORE_THRESHOLD}) → contexto descartado")
    return resultado


# ── Pipelines de alto nivel ──────────────────────────────────────────────────

def buscar_documentacion(query: str, categoria: str | None = None,
                          top_k: int = TOP_K, top_final: int = TOP_FINAL) -> dict:
    """RAG híbrido sobre `knowledge_chunks` (documentación / notas / manuales)."""
    L.seccion("RAG · base de conocimiento", "knowledge")

    keywords = reescribir_query(query, filtrar_stopwords=True)
    vec = rag.embed(keywords)

    from_sql = "knowledge_chunks kc JOIN documentos d ON kc.document_id = d.id"
    select_cols = [
        "kc.id AS id",
        "kc.chunk_number AS chunk_number",
        "d.titulo AS titulo",
        "d.categoria AS categoria",
        "d.fuente AS fuente_doc",
        "kc.metadata AS metadata",
    ]

    where_sql, where_params = "", ()
    if categoria:
        where_sql, where_params = "d.categoria = %s", (categoria,)

    lista_vector = _buscar_vectorial(from_sql, "kc.contenido", select_cols, vec, top_k, where_sql, where_params)
    lista_fts = _buscar_fts(from_sql, "kc.contenido", "spanish", "kc.", select_cols, keywords, top_k, where_sql, where_params)

    merged = _fusionar_rrf(lista_vector, lista_fts, key_fn=lambda x: x["id"]) if lista_fts else lista_vector
    chunks = _top_n(merged, top_final, titulo_key="titulo")
    relevante = evaluar_contexto(chunks)

    return {"relevante": relevante, "chunks": chunks}


def buscar_codigo(query: str, project_name: str | None = None,
                  language: str | None = None,
                  top_k: int = TOP_K, top_final: int = TOP_FINAL) -> dict:
    """RAG híbrido sobre `code_chunks` (código fuente indexado del proyecto)."""
    L.seccion("RAG · código", "code")

    # Para código no filtramos stopwords en español: nombres de funciones,
    # variables, etc. son relevantes aunque coincidan con palabras comunes.
    keywords = reescribir_query(query, filtrar_stopwords=False)
    vec = rag.embed(query)

    from_sql = "code_chunks"
    select_cols = [
        "id AS id",
        "project_name AS project_name",
        "file_path AS file_path",
        "symbol_name AS symbol_name",
        "language AS language",
        "metadata AS metadata",
    ]

    conds, params = [], []
    if project_name:
        conds.append("project_name = %s")
        params.append(project_name)
    if language:
        conds.append("language = %s")
        params.append(language)
    where_sql = " AND ".join(conds)
    where_params = tuple(params)

    lista_vector = _buscar_vectorial(from_sql, "content", select_cols, vec, top_k, where_sql, where_params)
    lista_fts = _buscar_fts(from_sql, "content", "simple", "", select_cols, keywords, top_k, where_sql, where_params)

    merged = _fusionar_rrf(lista_vector, lista_fts, key_fn=lambda x: x["id"]) if lista_fts else lista_vector

    # título legible para los logs: ruta + símbolo
    for c in merged:
        simbolo = f"::{c['symbol_name']}" if c.get("symbol_name") else ""
        c["titulo"] = f"{c['file_path']}{simbolo}"

    chunks = _top_n(merged, top_final, titulo_key="titulo")
    relevante = evaluar_contexto(chunks)

    return {"relevante": relevante, "chunks": chunks}
