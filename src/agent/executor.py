"""
executor.py — Ejecuta cada paso del plan.

Para tool_call: despacha a las funciones Python de las tools directamente
(mismo proceso, sin overhead MCP). Para llm_step: llama a Ollama con el
contexto acumulado hasta ese punto.

Devuelve una lista de StepResult con output y metadatos de ejecución.
"""

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

import logs as L
from config import CHAT_MODEL, NUM_CTX_MAX, NUM_CTX_MIN, OLLAMA_URL, TOOL_RESULT_CHARS

# ── Tipo resultado ───────────────────────────────────────────────────────────

@dataclass
class StepResult:
    paso_num:   int
    tipo:       str          # "tool_call" | "llm_step"
    tool_name:  str  = ""
    output:     Any  = None
    output_str: str  = ""    # versión string truncada para contexto
    error:      str  = ""
    elapsed_ms: int  = 0
    metadata:   dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.error


# ── API pública ──────────────────────────────────────────────────────────────

def ejecutar_plan(
    plan: list[dict],
    query: str,
    system_prompt: str,
    historial: list[dict],
    tools_registry: dict,          # nombre → callable Python
) -> list[StepResult]:
    """
    Ejecuta todos los pasos del plan en orden.
    tools_registry: {"rag_search": fn, "memory_search": fn, ...}
    """
    L.seccion("Ejecutando plan", "ejecutor")
    resultados: list[StepResult] = []
    contexto_acumulado: list[str] = []   # outputs de pasos anteriores

    for i, paso in enumerate(plan, 1):
        tipo = paso.get("tipo")
        L.plan_paso(i, len(plan), tipo, paso)

        t0 = time.time()
        try:
            if tipo == "tool_call":
                result = _ejecutar_tool(i, paso, tools_registry)
            elif tipo == "llm_step":
                result = _ejecutar_llm_step(
                    i, paso, query, system_prompt, historial, contexto_acumulado
                )
            else:
                result = StepResult(
                    paso_num=i, tipo=tipo, error=f"Tipo desconocido: {tipo}"
                )
        except Exception as e:
            result = StepResult(paso_num=i, tipo=tipo or "?", error=str(e))

        result.elapsed_ms = int((time.time() - t0) * 1000)

        if result.ok:
            L.tool_result(i, result.tool_name or "llm_step", result.output_str, result.elapsed_ms)
            contexto_acumulado.append(
                f"[Paso {i} - {result.tool_name or 'llm_step'}]:\n{result.output_str}"
            )
        else:
            L.error(f"Paso {i} falló: {result.error}")

        resultados.append(result)

    return resultados


# ── Ejecutores internos ──────────────────────────────────────────────────────

def _ejecutar_tool(n: int, paso: dict, tools_registry: dict) -> StepResult:
    tool_name = paso["tool"]
    args = paso.get("args", {})

    if tool_name not in tools_registry:
        raise ValueError(f"Tool desconocida: '{tool_name}'. Disponibles: {list(tools_registry)}")

    fn = tools_registry[tool_name]
    L.llm_call(f"→ {tool_name}", str(args)[:120])

    output = fn(**args)
    output_str = _to_str(output)[:TOOL_RESULT_CHARS]

    return StepResult(
        paso_num=n,
        tipo="tool_call",
        tool_name=tool_name,
        output=output,
        output_str=output_str,
    )


def _ejecutar_llm_step(
    n: int,
    paso: dict,
    query: str,
    system_prompt: str,
    historial: list[dict],
    contexto_acumulado: list[str],
) -> StepResult:
    prompt_extra = paso.get("prompt", "")

    # Construye el mensaje de usuario con contexto acumulado
    ctx_block = ""
    if contexto_acumulado:
        ctx_joined = "\n\n".join(contexto_acumulado[-4:])   # últimos 4 resultados
        ctx_block = f"\n\n## Contexto recopilado hasta ahora\n{ctx_joined}"

    user_content = (
        f"Consulta original: {query}"
        f"{ctx_block}"
        f"\n\n## Instrucción para este paso\n{prompt_extra}"
    )

    L.llm_call(f"llm_step #{n}", prompt_extra[:100])

    messages = _build_messages(system_prompt, historial, user_content)
    num_ctx = _estimar_num_ctx(user_content)

    payload = {
        "model": CHAT_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.3, "num_ctx": num_ctx},
    }
    resp = httpx.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
    resp.raise_for_status()

    output_str = resp.json()["message"]["content"]

    return StepResult(
        paso_num=n,
        tipo="llm_step",
        tool_name="llm_step",
        output=output_str,
        output_str=output_str,
    )


# ── Utilidades ───────────────────────────────────────────────────────────────

def _to_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                # Formato legible para chunks RAG
                titulo   = item.get("titulo") or item.get("title") or item.get("symbol_name", "")
                contenido = item.get("contenido") or item.get("content", "")
                score    = item.get("score", "")
                parts.append(f"[{titulo}] (score={score:.3f})\n{contenido}" if score else f"[{titulo}]\n{contenido}")
            else:
                parts.append(str(item))
        return "\n\n---\n\n".join(parts)
    return str(value)


def _build_messages(system_prompt: str, historial: list[dict], user_content: str) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}]
    # Incluye últimos 6 mensajes del historial (3 turnos)
    for msg in historial[-6:]:
        messages.append({"role": msg["role"], "content": msg["content"][:1000]})
    messages.append({"role": "user", "content": user_content})
    return messages


def _estimar_num_ctx(user_content: str) -> int:
    chars = len(user_content)
    tokens_aprox = chars // 4
    ctx = max(NUM_CTX_MIN, min(tokens_aprox * 2, NUM_CTX_MAX))
    return ctx
