"""
config.py — Configuración central del Agente de Programación (MCP)

Todas las variables se pueden sobreescribir con variables de entorno,
o definiendo un archivo .env (si tienes python-dotenv instalado).
"""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ── Conexión a servicios ───────────────────────────────────────────────────
DB_URL = os.getenv("DB_URL", "postgresql://raguser:ragpass@localhost:5432/rag_agent")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "ollama")

# Identidad por defecto (si el cliente MCP no manda user_id explícito)
DEFAULT_USER_ID = os.getenv("AGENT_USER_ID", "default")

# ── Parámetros de recuperación (RAG híbrido) ────────────────────────────────
TOP_K     = int(os.getenv("RAG_TOP_K", "15"))      # candidatos por rama (vector / fts)
TOP_FINAL = int(os.getenv("RAG_TOP_FINAL", "8"))   # chunks finales tras RRF + budget
RRF_K     = int(os.getenv("RAG_RRF_K", "60"))      # constante de Reciprocal Rank Fusion

CONTEXT_BUDGET_CHARS = int(os.getenv("RAG_CONTEXT_BUDGET", "8000"))

# Umbral CRAG: si el mejor score queda por debajo, se considera que no
# hay contexto relevante y se le indica explícitamente al modelo.
CRAG_SCORE_THRESHOLD = float(os.getenv("RAG_CRAG_THRESHOLD", "0.15"))

# ── Memoria ──────────────────────────────────────────────────────────────
MEMORY_TOP_K = int(os.getenv("MEMORY_TOP_K", "5"))

# Nivel de detalle de logs: "full" (todo el detalle visual) o "quiet"
LOG_LEVEL = os.getenv("AGENT_LOG_LEVEL", "full")


# ── Orquestador (planner / executor / evaluator) ────────────────────────────
# Modelo de chat usado por el orquestador (vía Ollama). Recomendado uno
# orientado a código, p.ej. "qwen2.5-coder:7b" o "qwen2.5-coder:14b".
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:8b")

MAX_PASOS_PLAN = int(os.getenv("AGENT_MAX_PASOS", "5"))          # pasos máximos por plan
MAX_REINTENTOS = int(os.getenv("AGENT_MAX_REINTENTOS", "2"))     # replanificaciones máx.

NUM_CTX_MIN = int(os.getenv("AGENT_NUM_CTX_MIN", "2048"))
NUM_CTX_MAX = int(os.getenv("AGENT_NUM_CTX_MAX", "8192"))

# Cuántos chars del resultado de cada tool se incluyen al sintetizar
TOOL_RESULT_CHARS = int(os.getenv("AGENT_TOOL_RESULT_CHARS", "2500"))

# Personalidad por defecto si perfil_usuario.personalidad_agente está vacío
DEFAULT_PERSONA = os.getenv("AGENT_DEFAULT_PERSONA", "default")
