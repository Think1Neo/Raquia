"""
ingest_code.py — Indexa un repositorio de código fuente en `code_chunks`
para que `buscar_codigo` (tool MCP) pueda recuperarlo con RAG híbrido.

Uso:
    python ingest_code.py /ruta/al/proyecto --project mi_proyecto

Estrategia:
  - Recorre el directorio (ignorando carpetas típicas de build/deps).
  - Por cada archivo soportado, calcula un hash de contenido.
  - Si el archivo no cambió desde la última ingesta → se omite.
  - Si cambió/es nuevo → se elimina lo anterior de ese archivo y se
    re-chunkea (por bloques de líneas) e indexa de nuevo.
"""

import argparse
import hashlib
import os
import time

import rag
import logs as L

EXT_LANG = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".jsx": "javascript", ".go": "go",
    ".rs": "rust", ".java": "java", ".c": "c", ".h": "c",
    ".cpp": "cpp", ".hpp": "cpp", ".sql": "sql", ".sh": "bash",
    ".md": "markdown", ".yaml": "yaml", ".yml": "yaml",
    ".json": "json", ".rb": "ruby", ".php": "php",
}

IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", "venv", ".venv",
    "dist", "build", "target", ".next", "vendor",
}

LINES_PER_CHUNK = 60
LINES_OVERLAP = 10


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def chunk_lines(text: str, size: int = LINES_PER_CHUNK, overlap: int = LINES_OVERLAP) -> list[str]:
    lines = text.splitlines()
    chunks = []
    start = 0
    while start < len(lines):
        end = min(start + size, len(lines))
        chunk = "\n".join(lines[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(lines):
            break
        start = end - overlap
    return chunks


def needs_reindex(conn, project_name: str, file_path: str, new_hash: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT file_hash FROM code_chunks
            WHERE project_name = %s AND file_path = %s
            LIMIT 1
        """, (project_name, file_path))
        row = cur.fetchone()
    return row is None or row[0] != new_hash


def index_file(conn, project_name: str, abs_path: str, rel_path: str) -> int:
    ext = os.path.splitext(rel_path)[1].lower()
    language = EXT_LANG.get(ext, "text")

    try:
        with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception as e:
        L.warn(f"no se pudo leer {rel_path}: {e}")
        return 0

    if not content.strip():
        return 0

    new_hash = file_hash(abs_path)
    if not needs_reindex(conn, project_name, rel_path, new_hash):
        L.skip(f"{rel_path} sin cambios")
        return 0

    chunks = chunk_lines(content)

    with conn.cursor() as cur:
        cur.execute("""
            DELETE FROM code_chunks WHERE project_name = %s AND file_path = %s
        """, (project_name, rel_path))

        for i, chunk in enumerate(chunks):
            vec = rag.embed(chunk)
            vec_str = rag.vector_literal(vec)
            symbol_name = f"chunk_{i}"
            cur.execute("""
                INSERT INTO code_chunks
                    (project_name, file_path, file_hash, language, symbol_name, content, embedding, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)
            """, (
                project_name, rel_path, new_hash, language, symbol_name, chunk, vec_str,
                f'{{"chunk_index": {i}, "total_chunks": {len(chunks)}}}',
            ))

    conn.commit()
    L.ok(f"{rel_path}  {L._DIM}({language}, {len(chunks)} chunk(s)){L._R}")
    return len(chunks)


def ingest_code_path(path: str, project_name: str = "default") -> dict:
    """Indexa una carpeta o archivo de codigo y devuelve un resumen estructurado."""
    root = os.path.abspath(path)
    if not os.path.exists(root):
        raise FileNotFoundError(root)

    L.seccion(f"Indexando codigo: {project_name}", "code")
    L.dato("ruta", root)

    total_files = 0
    total_chunks = 0

    with rag.get_conn() as conn:
        if os.path.isfile(root):
            rel_path = os.path.basename(root)
            total_chunks = index_file(conn, project_name, root, rel_path)
            total_files = 1 if total_chunks else 0
        else:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS and not d.startswith(".")]
                for fname in filenames:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in EXT_LANG:
                        continue
                    abs_path = os.path.join(dirpath, fname)
                    rel_path = os.path.relpath(abs_path, root)
                    n = index_file(conn, project_name, abs_path, rel_path)
                    if n:
                        total_files += 1
                        total_chunks += n

    return {
        "ok": True,
        "project_name": project_name,
        "path": root,
        "files_indexed": total_files,
        "chunks_indexed": total_chunks,
    }


def main():
    parser = argparse.ArgumentParser(description="Indexa código fuente en code_chunks")
    parser.add_argument("ruta", help="Directorio raíz del proyecto a indexar")
    parser.add_argument("--project", required=True, help="Nombre del proyecto (project_name)")
    args = parser.parse_args()

    t0 = time.time()
    result = ingest_code_path(args.ruta, project_name=args.project)

    L.tiempo("indexación total", t0)
    L.ok(
        f"{result['files_indexed']} archivo(s) indexados, "
        f"{result['chunks_indexed']} chunk(s) totales"
    )
    L.separador()


if __name__ == "__main__":
    main()
