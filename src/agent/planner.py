"""
planner.py — Genera un plan estructurado de pasos para responder una consulta.

El planner es el primer nodo del flujo. No recibe contexto RAG/memoria previo:
decide si conviene consultar alguna tool para ahorrar tokens, latencia y costo.

  [
    {"tipo": "tool_call",  "tool": "rag_search",   "args": {"query": "..."}},
    {"tipo": "tool_call",  "tool": "code_search",  "args": {"query": "..."}},
    {"tipo": "llm_step",   "prompt": "Sintetiza los resultados anteriores y ..."},
  ]

Tipos de paso:
  - tool_call  → ejecuta una herramienta (executor.py la despacha)
  - llm_step   → razonamiento intermedio puro, sin herramientas
"""

import json
import re
import time

import httpx

import logs as L
from config import CHAT_MODEL, MAX_PASOS_PLAN, OLLAMA_URL
from tools.registry import TOOLS_DESCRIPTION

# ── Prompt de planificación ──────────────────────────────────────────────────

_PLANNER_SYSTEM = """\
Eres el módulo PLANNER de un agente de programación.
Tu única función es producir un plan de ejecución en JSON.

{tools_block}
  llm_step(prompt)  → razonamiento puro sin herramientas (siempre disponible)

REGLAS:
1. Responde ÚNICAMENTE con un array JSON válido. Sin texto antes ni después.
2. Máximo {max_pasos} pasos.
3. Incluye herramientas solo si son necesarias para esta consulta.
4. query/RAG/memoria/codigo son tools, no contexto automatico: invocalas solo si aportan informacion necesaria.
5. Para preguntas conceptuales simples o conocimiento general: usa un solo llm_step.
6. Para preguntas sobre el estado del proyecto, documentos propios, memoria del usuario o codigo indexado: usa la tool minima necesaria.
7. Evita consultas redundantes: una tool call debe tener una razon clara.
8. El ultimo paso suele ser llm_step para sintetizar y responder al usuario.

Formato de cada paso:
  {{"tipo": "tool_call", "tool": "<nombre>", "args": {{...}}}}
  {{"tipo": "llm_step",  "prompt": "<instrucción detallada para el LLM>"}}
"""

_PLANNER_USER_TMPL = """\
Consulta del usuario: {query}

Historial reciente (últimos intercambios):
{historial}

Genera el plan JSON para responder esta consulta.
"""


# ── API pública ──────────────────────────────────────────────────────────────

def generar_plan(
    query: str,
    historial: list[dict],
    system_prompt: str,
) -> list[dict]:
    """
    Retorna lista de pasos (dicts con 'tipo' + campos según tipo).
    En caso de error devuelve plan mínimo con un llm_step.
    """
    t0 = time.time()
    L.seccion("Planificando", "plan")

    planner_sys = _PLANNER_SYSTEM.format(max_pasos=MAX_PASOS_PLAN, tools_block=TOOLS_DESCRIPTION)
    historial_txt = _fmt_historial(historial[-6:])   # últimos 3 turnos

    user_msg = _PLANNER_USER_TMPL.format(
        query=query,
        historial=historial_txt or "(ninguno)",
    )

    try:
        raw = _llamar_ollama(planner_sys, user_msg)
        plan = _parsear_plan(raw)
        L.tiempo("planner LLM", t0)
        L.dato("pasos generados", len(plan))
        for i, paso in enumerate(plan, 1):
            if paso["tipo"] == "tool_call":
                L.info(f"  {i}. tool_call → {paso['tool']}({paso.get('args', {})})")
            else:
                prompt_preview = paso.get("prompt", "")[:80]
                L.info(f"  {i}. llm_step  → {prompt_preview}…")
        return plan

    except Exception as e:
        L.warn(f"Planner falló ({e}), usando plan mínimo")
        return [{"tipo": "llm_step", "prompt": f"Responde directamente: {query}"}]


# ── Helpers internos ─────────────────────────────────────────────────────────

def _llamar_ollama(system: str, user: str) -> str:
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 4096},
    }
    resp = httpx.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _parsear_plan(raw: str) -> list[dict]:
    # Extrae el primer bloque JSON del texto
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        raise ValueError("No se encontró JSON en la respuesta del planner")
    plan = json.loads(match.group())
    if not isinstance(plan, list) or not plan:
        raise ValueError("Plan vacío o no es lista")
    # Validación mínima
    for paso in plan:
        if "tipo" not in paso:
            raise ValueError(f"Paso sin 'tipo': {paso}")
        if paso["tipo"] == "tool_call" and "tool" not in paso:
            raise ValueError(f"tool_call sin 'tool': {paso}")
        if paso["tipo"] == "llm_step" and "prompt" not in paso:
            raise ValueError(f"llm_step sin 'prompt': {paso}")
    return plan[:MAX_PASOS_PLAN]


def _fmt_historial(historial: list[dict]) -> str:
    lines = []
    for msg in historial:
        role = msg.get("role", "?")
        content = msg.get("content", "")[:200]
        lines.append(f"[{role}]: {content}")
    return "\n".join(lines)
