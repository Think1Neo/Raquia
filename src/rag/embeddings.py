"""
embeddings.py — Generación de embeddings vía Ollama, con caché en memoria.
"""

import hashlib

import requests

import logs as L
from config import EMBED_MODEL, OLLAMA_URL

_embed_cache: dict[str, list[float]] = {}


def embed(text: str) -> list[float]:
    """Devuelve el embedding de `text`, usando caché por hash MD5."""
    key = hashlib.md5(text.encode("utf-8")).hexdigest()

    if key in _embed_cache:
        L.info(f"embedding desde caché  {L._DIM}(md5:{key[:8]}…){L._R}")
        return _embed_cache[key]

    L.info(f'generando embedding  {L._DIM}modelo={EMBED_MODEL} texto="{text[:60]}"{L._R}')
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
            timeout=120,
        )
        if r.status_code == 404 and not _is_missing_model(r.text):
            r = requests.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=120,
            )
        if r.status_code == 404 and _is_missing_model(r.text):
            raise RuntimeError(
                f"Modelo de embeddings no encontrado: {EMBED_MODEL}. "
                f"Ejecuta: ollama pull {EMBED_MODEL}"
            )
        r.raise_for_status()
    except Exception as e:
        L.error(f"fallo generando embedding: {e}")
        raise

    data = r.json()
    vec = data["embeddings"][0] if "embeddings" in data else data["embedding"]
    _embed_cache[key] = vec
    L.ok(f"vector de {len(vec)} dims generado")
    return vec


def vector_literal(vec: list[float]) -> str:
    """Convierte una lista de floats al formato literal de pgvector: '[a,b,c]'."""
    return "[" + ",".join(str(x) for x in vec) + "]"


def _is_missing_model(response_text: str) -> bool:
    text = response_text.lower()
    return "model " in text and "not found" in text
