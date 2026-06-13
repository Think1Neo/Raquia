# ingesta de documentos hacia la base de conocimiento.

import os
import re
import hashlib
import json
import uuid
import time

import psycopg2
import requests
import pypdf
from config import DB_URL, EMBEDDING_BACKEND, EMBED_MODEL, OLLAMA_URL

DOCS_DIR      = os.getenv("RAG_DOCS_DIR", "documents")
CHUNK_SIZE    = 600
CHUNK_OVERLAP = 80

# -- Colores ANSI
_R       = "\033[0m"
_B       = "\033[1m"
_DIM     = "\033[2m"
_CYAN    = "\033[36m"
_GREEN   = "\033[32m"
_YELLOW  = "\033[33m"
_BLUE    = "\033[34m"
_MAGENTA = "\033[35m"
_RED     = "\033[31m"
_WHITE   = "\033[37m"
_GRAY    = "\033[90m"

ICON = {
    "ingest":  "⤓",
    "doc":     "◫",
    "chunk":   "◧",
    "embed":   "⌬",
    "db":      "⛁",
    "ollama":  "◉",
    "ok":      "✓",
    "skip":    "»",
    "warn":    "⚠",
    "error":   "✕",
    "tiempo":  "◷",
    "paso":    "→",
}

_t_global: float = 0.0


# -- Primitivas de log

def inicio_pipeline(n_archivos: int):
    global _t_global
    _t_global = time.time()
    w = 60
    print(f"\n{_CYAN}{_B}{'─'*w}{_R}")
    print(f"{_CYAN}{_B}  {ICON['ingest']}  Ingesta RAG{_R}")
    print(f"{_CYAN}  {_DIM}{n_archivos} archivo(s) encontrado(s){_R}")
    print(f"{_CYAN}{_B}{'─'*w}{_R}")


def fin_pipeline(total_docs: int, total_chunks: int):
    elapsed = time.time() - _t_global
    w = 60
    print(f"\n{_GREEN}{_B}{'─'*w}{_R}")
    print(f"{_GREEN}{_B}  {ICON['ok']} Ingesta completa — {elapsed:.1f}s total{_R}")
    print(f"{_GREEN}  {_DIM}{total_docs} doc(s)  ·  {total_chunks} chunk(s) insertados{_R}")
    print(f"{_GREEN}{_B}{'─'*w}{_R}\n")


def seccion(nombre: str, icono_key: str = "paso"):
    icono = ICON.get(icono_key, "·")
    print(f"\n{_BLUE}{_B}  {icono}  {nombre}{_R}")


def info(msg: str, indent: int = 4):
    pad = " " * indent
    print(f"{_GRAY}{pad}│{_R} {msg}")


def dato(clave: str, valor, indent: int = 4):
    pad = " " * indent
    print(f"{_GRAY}{pad}│{_R}  {_DIM}{clave}:{_R}  {_WHITE}{valor}{_R}")


def ok(msg: str, indent: int = 4):
    pad = " " * indent
    print(f"{_GRAY}{pad}│{_R}  {_GREEN}{ICON['ok']}{_R}  {msg}")


def skip(msg: str, indent: int = 4):
    pad = " " * indent
    print(f"{_GRAY}{pad}│{_R}  {_YELLOW}{ICON['skip']}{_R}  {_DIM}{msg}{_R}")


def warn(msg: str, indent: int = 4):
    pad = " " * indent
    print(f"{_GRAY}{pad}│{_R}  {_YELLOW}{ICON['warn']}{_R}  {msg}")


def error(msg: str, indent: int = 4):
    pad = " " * indent
    print(f"{_GRAY}{pad}│{_R}  {_RED}{ICON['error']}{_R}  {msg}")


def progreso_chunk(i: int, total: int, indent: int = 4):
    pad = " " * indent
    pct = (i + 1) / total
    bar_len = 30
    filled = int(pct * bar_len)
    bar = f"{_GREEN}{'█' * filled}{_GRAY}{'░' * (bar_len - filled)}{_R}"
    print(f"{_GRAY}{pad}│{_R}  {ICON['embed']}  [{bar}]  {_WHITE}{i+1}/{total}{_R}", end="\r")


def tiempo(etapa: str, t0: float, indent: int = 4) -> float:
    elapsed = time.time() - t0
    pad = " " * indent
    color = _GREEN if elapsed < 3 else (_YELLOW if elapsed < 10 else _RED)
    print(f"{_GRAY}{pad}│{_R}  {ICON['tiempo']}  {etapa}  {color}{elapsed:.1f}s{_R}")
    return time.time()


def separador(indent: int = 4):
    pad = " " * indent
    print(f"{_GRAY}{pad}└{'─'*54}{_R}")


# -- Embeddings

def embed(text: str) -> list[float]:
    if EMBEDDING_BACKEND in {"disabled", "none"}:
        raise RuntimeError("Ingesta requiere embeddings activos. Configura EMBEDDING_BACKEND=ollama.")
    for attempt in range(3):
        try:
            r = requests.post(
                f"{OLLAMA_URL}/api/embed",
                json={"model": EMBED_MODEL, "input": text},
                timeout=60,
            )
            if r.status_code == 404 and not _is_missing_model(r.text):
                r = requests.post(
                    f"{OLLAMA_URL}/api/embeddings",
                    json={"model": EMBED_MODEL, "prompt": text},
                    timeout=60,
                )
            if r.status_code == 404 and _is_missing_model(r.text):
                raise RuntimeError(
                    f"Modelo de embeddings no encontrado: {EMBED_MODEL}. "
                    f"Ejecuta: ollama pull {EMBED_MODEL}"
                )
            r.raise_for_status()
            data = r.json()
            return data["embeddings"][0] if "embeddings" in data else data["embedding"]
        except Exception as e:
            if attempt == 2:
                raise
            warn(f"Reintento embed ({attempt+1}/3): {e}")
            time.sleep(2)


def _is_missing_model(response_text: str) -> bool:
    text = response_text.lower()
    return "model " in text and "not found" in text


# -- Extracción de texto

def extract_text(path: str) -> str:
    if path.endswith(".pdf"):
        reader = pypdf.PdfReader(path)
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    if path.endswith((".txt", ".md")):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    raise ValueError(f"Formato no soportado: {path}")


# -- Chunking

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end >= len(text):
            chunk = text[start:].strip()
            if len(chunk) > 40:
                chunks.append(chunk)
            break
        cut = text.rfind("\n\n", start, end)
        if cut == -1:
            cut = text.rfind(". ", start, end)
        if cut == -1:
            cut = end
        chunk = text[start:cut].strip()
        if len(chunk) > 40:
            chunks.append(chunk)
        nuevo_start = max(cut - overlap, cut)
        if nuevo_start <= start:
            nuevo_start = start + 1
        start = nuevo_start
    return chunks


def content_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


# -- Ingesta de un archivo

def ingest_file(conn, file_path: str) -> int:
    """Retorna el número de chunks insertados (0 si fue saltado)."""
    doc_name = os.path.basename(file_path)
    ext      = os.path.splitext(doc_name)[1].lstrip(".")

    seccion(doc_name, "doc")
    t0 = time.time()

    # Extracción
    raw = extract_text(file_path)
    chars = len(raw)
    dato("tamaño", f"{chars:,} caracteres")
    dato("tipo",   ext)

    doc_hash = content_hash(raw)
    cur = conn.cursor()

    # Sin cambios
    cur.execute("SELECT id FROM documentos WHERE content_hash = %s", (doc_hash,))
    if cur.fetchone():
        skip("Sin cambios desde la última ingesta, omitiendo")
        separador()
        cur.close()
        return 0

    # Re-indexado
    cur.execute("SELECT id FROM documentos WHERE titulo = %s", (doc_name,))
    old = cur.fetchone()
    if old:
        cur.execute("DELETE FROM documentos WHERE id = %s", (old[0],))
        warn("Versión anterior eliminada — re-indexando")

    # Insertar documento padre
    doc_id = str(uuid.uuid4())
    cur.execute("""
        INSERT INTO documentos (id, titulo, fuente, categoria, content_hash, metadata)
        VALUES (%s, %s, %s, %s, %s, %s::jsonb)
    """, (
        doc_id, doc_name, file_path, ext,
        doc_hash, json.dumps({"filename": doc_name, "extension": ext}),
    ))
    dato("doc_id", doc_id)

    # Chunking
    chunks = chunk_text(raw)
    dato("chunks", len(chunks))
    dato("chunk_size / overlap", f"{CHUNK_SIZE} / {CHUNK_OVERLAP}")
    tiempo("extracción + chunking", t0)

    # Embeddings + inserción
    t1 = time.time()
    inserted = 0
    for i, chunk in enumerate(chunks):
        progreso_chunk(i, len(chunks))

        vec = embed(chunk)
        vec_str = "[" + ",".join(str(x) for x in vec) + "]"

        cur.execute("""
            INSERT INTO knowledge_chunks
                (document_id, chunk_number, contenido, embedding, metadata)
            VALUES (%s, %s, %s, %s::vector, %s::jsonb)
        """, (
            doc_id, i, chunk, vec_str,
            json.dumps({"doc_name": doc_name, "chunk_index": i}),
        ))
        inserted += 1

    print()  # limpia línea de progreso
    tiempo("embeddings + inserción", t1)

    conn.commit()
    cur.close()

    ok(f"{inserted} chunks insertados en PostgreSQL")
    separador()
    return inserted


def ingest_document_path(path: str) -> dict:
    """Indexa un archivo o carpeta de documentos en knowledge_chunks."""
    target = os.path.abspath(path)
    if not os.path.exists(target):
        raise FileNotFoundError(target)

    try:
        pull_model_if_needed(EMBED_MODEL)
    except Exception as e:
        raise RuntimeError(f"No se puede conectar a Ollama: {e}") from e

    conn = psycopg2.connect(DB_URL)
    supported = (".pdf", ".txt", ".md")
    if os.path.isfile(target):
        files = [target]
    else:
        files = [
            os.path.join(target, name)
            for name in sorted(os.listdir(target))
            if name.endswith(supported)
        ]

    total_docs = 0
    total_chunks = 0
    try:
        for file_path in files:
            try:
                n = ingest_file(conn, file_path)
                if n > 0:
                    total_docs += 1
                    total_chunks += n
            except Exception:
                conn.rollback()
                raise
    finally:
        conn.close()

    return {
        "ok": True,
        "path": target,
        "documents_indexed": total_docs,
        "chunks_indexed": total_chunks,
    }


# -- Utilidades Ollama

def pull_model_if_needed(model: str):
    seccion("Verificando modelo Ollama", "ollama")
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
    names = [m["name"] for m in r.json().get("models", [])]
    if any(model in n for n in names):
        ok(f"Modelo '{model}' disponible")
    else:
        warn(f"Modelo '{model}' no encontrado — descargando...")
        t0 = time.time()
        requests.post(f"{OLLAMA_URL}/api/pull", json={"name": model}, timeout=600)
        tiempo("descarga modelo", t0)
        ok("Modelo listo")
    separador()


# -- Main

def main():
    if EMBEDDING_BACKEND in {"disabled", "none"}:
        seccion("Ingesta RAG", "ingest")
        warn("Embeddings desactivados en .env — activa EMBEDDING_BACKEND=ollama para ingerir")
        return

    try:
        pull_model_if_needed(EMBED_MODEL)
    except Exception as e:
        error(f"No se puede conectar a Ollama: {e}")
        return

    try:
        conn = psycopg2.connect(DB_URL)
    except Exception as e:
        error(f"No se puede conectar a PostgreSQL: {e}")
        return

    seccion("Escaneando directorio", "paso")
    supported = (".pdf", ".txt", ".md")
    files = sorted(f for f in os.listdir(DOCS_DIR) if f.endswith(supported))

    if not files:
        warn(f"No hay archivos {supported} en {DOCS_DIR}")
        conn.close()
        return

    inicio_pipeline(len(files))

    total_docs   = 0
    total_chunks = 0

    for file_name in files:
        try:
            n = ingest_file(conn, os.path.join(DOCS_DIR, file_name))
            if n > 0:
                total_docs   += 1
                total_chunks += n
        except Exception as e:
            error(f"{file_name}: {e}")
            conn.rollback()

    conn.close()
    fin_pipeline(total_docs, total_chunks)


if __name__ == "__main__":
    main()
