"""
logs.py — Sistema de logging visual para el Agente de Programación (MCP)

Imprime feedback en tiempo real en stderr (stdout está reservado para el
protocolo MCP) con colores ANSI, separadores y formato consistente.

Si AGENT_LOG_LEVEL=quiet, todas las funciones se vuelven no-ops salvo
errores, útil para producción.
"""

import sys
import time

from config import LOG_LEVEL

_QUIET = LOG_LEVEL.lower() == "quiet"

# ── Colores ANSI ─────────────────────────────────────────────────────────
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
    # --- originales ---
    "memoria":    "🧠",
    "knowledge":  "📚",
    "code":       "💻",
    "rag":        "🔍",
    "embed":      "📐",
    "vectorial":  "🗄️ ",
    "fts":        "📝",
    "rrf":        "⚖️ ",
    "crag":       "🎯",
    "mcp":        "🔧",
    "tool":       "🛠️ ",
    "ok":         "✓",
    "warn":       "⚠️ ",
    "error":      "✗",
    "tiempo":     "⏱️ ",
    "chunk":      "📄",
    "paso":       "→",
    "db":         "⛁",
    # --- orquestador ---
    "plan":       "🗺️ ",
    "ejecutor":   "⚙️ ",
    "evaluador":  "🔬",
    "reintento":  "🔁",
    "replanner":  "♻️ ",
    "llm_call":   "🤖",
    "tool_result":"📦",
    "satisfecho": "🎉",
    "insatisfecho":"😤",
}

_t_global: float = 0.0


def _print(msg: str):
    print(msg, file=sys.stderr, flush=True)


# ── Primitivas originales ────────────────────────────────────────────────

def inicio_tool(nombre: str, args: dict):
    global _t_global
    if _QUIET:
        return
    _t_global = time.time()
    w = 64
    _print(f"\n{_CYAN}{_B}{'─'*w}{_R}")
    _print(f"{_CYAN}{_B}  {ICON['mcp']}  Tool MCP invocada: {nombre}{_R}")
    _print(f"{_CYAN}  {_DIM}args={args}{_R}")
    _print(f"{_CYAN}{_B}{'─'*w}{_R}")


def fin_tool(nombre: str, resumen: str = ""):
    if _QUIET:
        return
    elapsed = time.time() - _t_global
    w = 64
    _print(f"\n{_GREEN}{_B}{'─'*w}{_R}")
    _print(f"{_GREEN}{_B}  {ICON['ok']} {nombre} completada — {elapsed:.1f}s{_R}")
    if resumen:
        _print(f"{_GREEN}  {_DIM}{resumen}{_R}")
    _print(f"{_GREEN}{_B}{'─'*w}{_R}\n")


def seccion(nombre: str, icono_key: str = "paso"):
    if _QUIET:
        return
    icono = ICON.get(icono_key, "·")
    _print(f"\n{_BLUE}{_B}  {icono}  {nombre}{_R}")


def info(msg: str, indent: int = 4):
    if _QUIET:
        return
    pad = " " * indent
    _print(f"{_GRAY}{pad}│{_R} {msg}")


def dato(clave: str, valor, indent: int = 4):
    if _QUIET:
        return
    pad = " " * indent
    _print(f"{_GRAY}{pad}│{_R}  {_DIM}{clave}:{_R}  {_WHITE}{valor}{_R}")


def ok(msg: str, indent: int = 4):
    if _QUIET:
        return
    pad = " " * indent
    _print(f"{_GRAY}{pad}│{_R}  {_GREEN}{ICON['ok']}{_R}  {msg}")


def skip(msg: str, indent: int = 4):
    if _QUIET:
        return
    pad = " " * indent
    _print(f"{_GRAY}{pad}│{_R}  {_YELLOW}»{_R}  {_DIM}{msg}{_R}")


def warn(msg: str, indent: int = 4):
    # warnings visibles incluso en modo quiet para depuración crítica
    pad = " " * indent
    _print(f"{_GRAY}{pad}│{_R}  {_YELLOW}{ICON['warn']}{_R}  {msg}")


def error(msg: str, indent: int = 4):
    pad = " " * indent
    _print(f"{_GRAY}{pad}│{_R}  {_RED}{ICON['error']}{_R}  {msg}")


def chunk_item(n: int, titulo: str, score: float, fuente: str, chars: int, indent: int = 4):
    if _QUIET:
        return
    pad = " " * indent
    bar_len = min(int(max(score, 0) * 20), 20)
    bar = "█" * bar_len + "░" * (20 - bar_len)
    fuente_col = _CYAN if fuente == "vector" else (_MAGENTA if fuente == "fts" else _YELLOW)
    _print(
        f"{_GRAY}{pad}│{_R}  {_DIM}#{n}{_R}  "
        f"{fuente_col}[{fuente:6}]{_R}  "
        f"{_YELLOW}{bar}{_R}  "
        f"{_DIM}{score:.3f}{_R}  "
        f"{titulo[:45]:<45}  {_GRAY}{chars}c{_R}"
    )


def tiempo(etapa: str, t0: float, indent: int = 4) -> float:
    if _QUIET:
        return time.time()
    elapsed = time.time() - t0
    pad = " " * indent
    color = _GREEN if elapsed < 1 else (_YELLOW if elapsed < 5 else _RED)
    _print(f"{_GRAY}{pad}│{_R}  {ICON['tiempo']}  {etapa}  {color}{elapsed:.2f}s{_R}")
    return time.time()


def separador(indent: int = 4):
    if _QUIET:
        return
    pad = " " * indent
    _print(f"{_GRAY}{pad}└{'─'*54}{_R}")


# ── Nuevas primitivas del orquestador ───────────────────────────────────

def plan_paso(n: int, total: int, tipo: str, paso: dict, indent: int = 4):
    """Log de un paso del plan antes de ejecutarlo."""
    if _QUIET:
        return
    pad = " " * indent
    tipo_color = _CYAN if tipo == "tool_call" else _MAGENTA
    tipo_icon  = ICON["tool"] if tipo == "tool_call" else ICON["llm_call"]
    if tipo == "tool_call":
        detalle = f"{paso.get('tool', '?')}  args={paso.get('args', {})}"
    else:
        detalle = paso.get("prompt", "")[:80]
    _print(
        f"{_GRAY}{pad}│{_R}  {tipo_icon}  "
        f"{_DIM}[{n}/{total}]{_R}  "
        f"{tipo_color}{tipo}{_R}  "
        f"{_WHITE}{detalle}{_R}"
    )


def tool_result(n: int, tool_name: str, output_preview: str, elapsed_ms: int, indent: int = 4):
    """Log del resultado de una tool o llm_step."""
    if _QUIET:
        return
    pad = " " * indent
    preview = output_preview.replace("\n", " ")[:120]
    color = _GREEN if elapsed_ms < 3000 else (_YELLOW if elapsed_ms < 10000 else _RED)
    _print(
        f"{_GRAY}{pad}│{_R}  {ICON['tool_result']}  "
        f"{_GREEN}#{n} {tool_name}{_R}  "
        f"{color}{elapsed_ms}ms{_R}  "
        f"{_DIM}{preview}…{_R}"
    )


def llm_call(etapa: str, preview: str = "", indent: int = 4):
    """Log de una llamada a Ollama."""
    if _QUIET:
        return
    pad = " " * indent
    prev = preview.replace("\n", " ")[:100]
    _print(
        f"{_GRAY}{pad}│{_R}  {ICON['llm_call']}  "
        f"{_MAGENTA}{etapa}{_R}  "
        f"{_DIM}{prev}{_R}"
    )


def replanner(intento: int, sugerencia: str, indent: int = 4):
    """Log de decisión de replanificación."""
    if _QUIET:
        return
    pad = " " * indent
    w = 60
    _print(f"\n{_YELLOW}{_B}{'─'*w}{_R}")
    _print(
        f"{_YELLOW}{_B}  {ICON['replanner']}  Replanificando "
        f"(intento {intento + 1}){_R}"
    )
    if sugerencia:
        _print(f"{_YELLOW}  {_DIM}{sugerencia[:120]}{_R}")
    _print(f"{_YELLOW}{_B}{'─'*w}{_R}\n")


def eval_resultado(satisfecho: bool, confianza: float, razon: str, indent: int = 4):
    """Log del veredicto del evaluador."""
    if _QUIET:
        return
    pad = " " * indent
    icono = ICON["satisfecho"] if satisfecho else ICON["insatisfecho"]
    color = _GREEN if satisfecho else _RED
    _print(
        f"{_GRAY}{pad}│{_R}  {icono}  "
        f"{color}{'SATISFECHO' if satisfecho else 'INSATISFECHO'}{_R}  "
        f"confianza={_WHITE}{confianza:.2f}{_R}  "
        f"{_DIM}{razon[:100]}{_R}"
    )
